"""Official per-segment, block, and Dual-ASR cloud transcription provider."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
import re
import time
import wave
from pathlib import Path

from host.contracts import ModuleError
from modules.official.provider_asr_cloud.client import (
    CloudError,
    RequestsTransport,
    elevenlabs_stt,
    filetrans,
    flash,
    resolve_elevenlabs_api_key,
)

_ROOT = Path(__file__).resolve().parents[3]
_FATAL_CLOUD_CODES = frozenset({
    'unsafe_url',
    'secret_in_input',
    'secret_in_response',
    'artifact_exists',
    'invalid_config',
    'invalid_segments',
    'invalid_cache',
    'input_or_io_error',
    'block_too_long',
})

MODELS = {
    'flash': 'qwen-audio-3.1-asr-flash',
    'filetrans': 'qwen-audio-3.1-asr-flash-filetrans',
    'elevenlabs': 'scribe_v3',
}


def _validate_config(values, *, allow_secondary=True):
    values = dict(values or {})
    allowed = {
        'backend', 'fallback', 'protocol', 'model', 'parameters', 'context', 'keyterms',
        'secondary', 'timeout', 'retries', 'retry_delay', 'poll_limit', 'poll_interval',
        'mode', 'get_retry_limit', 'get_retry_backoff_seconds', 'post_retry_limit', 'concurrency',
    }
    if not allow_secondary:
        allowed.discard('secondary')
    if set(values) - allowed:
        raise CloudError('invalid_config')
    protocol = values.get('protocol', 'filetrans')
    if protocol not in MODELS:
        raise CloudError('invalid_config')
    if protocol == 'flash':
        default_params = {'format': 'wav', 'sample_rate': '16000'}
    elif protocol == 'elevenlabs':
        default_params = {'language_code': 'jpn', 'timestamps_granularity': 'word', 'tag_audio_events': False, 'diarize': False}
    else:
        default_params = {}
    default_mode = 'whole' if protocol == 'elevenlabs' else 'segment'
    default_timeout = 600 if protocol == 'elevenlabs' else 240
    cfg = {
        'backend': 'cloud',
        'fallback': 'local',
        'protocol': protocol,
        'model': MODELS[protocol],
        'parameters': default_params,
        'context': [],
        'timeout': default_timeout,
        'retries': 2,
        'retry_delay': 1,
        'poll_limit': 150,
        'poll_interval': 2,
        'mode': default_mode,
        'get_retry_limit': 0,
        'get_retry_backoff_seconds': [],
        'post_retry_limit': 0,
        'concurrency': 1,
    }
    cfg.update(values)
    allowed_modes = ('segment', 'block', 'whole') if protocol == 'elevenlabs' else ('segment', 'block')
    if (
        cfg['backend'] not in ('cloud', 'local')
        or cfg['fallback'] not in ('local', 'none')
        or not isinstance(cfg['model'], str)
        or not cfg['model']
        or not isinstance(cfg['parameters'], dict)
        or not isinstance(cfg['context'], list)
        or type(cfg['retries']) is not int
        or cfg['retries'] < 0
        or type(cfg['poll_limit']) is not int
        or cfg['poll_limit'] < 1
        or any(type(cfg[k]) not in (int, float) or not 0 <= cfg[k] <= 86400 for k in ('timeout', 'retry_delay', 'poll_interval'))
        or not cfg['timeout']
        or cfg['mode'] not in allowed_modes
        or type(cfg['concurrency']) is not int
        or cfg['concurrency'] != 1
        or type(cfg['get_retry_limit']) is not int
        or cfg['get_retry_limit'] < 0
        or type(cfg['post_retry_limit']) is not int
        or cfg['post_retry_limit'] != 0
        or not isinstance(cfg['get_retry_backoff_seconds'], list)
        or len(cfg['get_retry_backoff_seconds']) != cfg['get_retry_limit']
        or any(type(x) not in (int, float) or not 0 <= x <= 86400 for x in cfg['get_retry_backoff_seconds'])
    ):
        raise CloudError('invalid_config')
    if 'keyterms' in cfg and cfg['keyterms'] is not None:
        keyterms = cfg['keyterms']
        if (
            not isinstance(keyterms, list)
            or len(keyterms) > 100
            or any(not isinstance(term, str) or not term.strip() or len(term) > 50 for term in keyterms)
        ):
            raise CloudError('invalid_config')
    if 'secondary' in cfg and cfg['secondary'] is not None:
        if not isinstance(cfg['secondary'], dict):
            raise CloudError('invalid_config')
        cfg['secondary'] = _validate_config(cfg['secondary'], allow_secondary=False)
    try:
        json.dumps(cfg, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        raise CloudError('invalid_config') from None
    return cfg


def configuration(values=None):
    """Validate and freeze cloud ASR configuration, keeping post_retry_limit=0 and concurrency=1."""
    return _validate_config(values, allow_secondary=True)


def write_json(path, value):
    """Write a brand-new UTF-8 JSON file using LF endings (fails if already exists)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def _write_json_overwrite(path, value):
    """Write a UTF-8 JSON file with LF endings atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    os.replace(tmp, path)


def _check_secrets(secrets, payload_text):
    for secret in secrets:
        if secret and secret in payload_text:
            return secret
    return None


def _resolve_protocol_key(protocol, explicit_key=None):
    if protocol == 'elevenlabs':
        return resolve_elevenlabs_api_key(explicit_key)
    if explicit_key is not None:
        return str(explicit_key).strip()
    return os.environ.get('QIANWEN_API_KEY', '').strip()


def _invoke_protocol(cfg, raw_audio, *, transport, key, sleep, report, client_factory=None):
    if cfg['protocol'] == 'elevenlabs':
        return elevenlabs_stt(key, raw_audio, cfg, client_factory=client_factory, stats=report)
    if cfg['protocol'] == 'flash':
        return flash(transport, key, raw_audio, cfg, stats=report)
    return filetrans(transport, key, raw_audio, cfg, sleep=sleep, stats=report)


def _invoke_with_retries(cfg, raw_audio, *, transport, key, sleep, report, client_factory=None):
    retries = cfg['retries'] if cfg['mode'] == 'segment' else (cfg['retries'] if cfg['protocol'] == 'elevenlabs' else 0)
    for attempt in range(retries + 1):
        report['requests'] += 1
        try:
            return _invoke_protocol(
                cfg,
                raw_audio,
                transport=transport,
                key=key,
                sleep=sleep,
                report=report,
                client_factory=client_factory,
            )
        except CloudError as exc:
            report['failures'] += 1
            if exc.code in ('unsafe_url', 'secret_in_response') or attempt == retries:
                raise
            report['retries'] += 1
            sleep(cfg['retry_delay'])
    raise CloudError('transport_error')


def _validate_and_normalize_cached_words(result, code, secrets):
    if (
        not isinstance(result, dict)
        or not isinstance(result.get('text'), str)
        or not isinstance(result.get('words'), list)
        or ('imputed' in result and result['imputed'] != 'service_no_words_failure')
    ):
        raise CloudError(code)
    words = []
    for word in result['words']:
        if not isinstance(word, dict):
            raise CloudError(code)
        begin, finish = word.get('begin_time'), word.get('end_time')
        text, punctuation = word.get('text', ''), word.get('punctuation', '')
        if (
            type(begin) not in (int, float)
            or type(finish) not in (int, float)
            or not math.isfinite(begin)
            or not math.isfinite(finish)
            or begin < 0
            or finish < begin
            or not isinstance(text, str)
            or not isinstance(punctuation, str)
        ):
            raise CloudError(code)
        words.append({'begin_time': begin, 'end_time': finish, 'text': text, 'punctuation': punctuation})
    normalized = {
        'text': result['text'],
        'words': words,
        **({'imputed': result['imputed']} if 'imputed' in result else {}),
    }
    if _check_secrets(secrets, json.dumps(normalized, ensure_ascii=False)):
        raise CloudError('secret_in_response')
    return normalized


def _cached_span_transcribe(
    *,
    raw,
    span_start,
    span_end,
    cfg,
    mode_tag,
    cache_dir,
    transport,
    key,
    secrets,
    report,
    sleep,
    client_factory=None,
):
    identity = {
        'audio_sha256': hashlib.sha256(raw).hexdigest(),
        'protocol': cfg['protocol'],
        'model': cfg['model'],
        'parameters': cfg['parameters'],
        'context': cfg['context'],
        'mode': mode_tag,
    }
    if cfg.get('keyterms'):
        identity['keyterms'] = cfg['keyterms']
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()
    cache = Path(cache_dir) / (digest + '.json')
    cached = cache.exists()
    if cached:
        try:
            result = json.loads(cache.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            raise CloudError('invalid_cache') from None
        if set(result) - {'text', 'words', 'imputed'}:
            raise CloudError('invalid_cache')
    else:
        if not key:
            raise CloudError('missing_key')
        result = _invoke_with_retries(
            cfg,
            raw,
            transport=transport,
            key=key,
            sleep=sleep,
            report=report,
            client_factory=client_factory,
        )
    code = 'invalid_cache' if cached else 'invalid_response'
    normalized = _validate_and_normalize_cached_words(result, code, secrets)
    if cached:
        report['cache_hits'] += 1
    else:
        try:
            write_json(cache, normalized)
        except FileExistsError:
            pass
    words = normalized['words']
    if not words:
        report['no_words'] += 1
        report['failures'] += 1
    span_words = []
    for word in words:
        mid = span_start + (word['begin_time'] + word['end_time']) / 2000
        if span_start <= mid < span_end:
            begin_abs = span_start + word['begin_time'] / 1000
            end_abs = span_start + word['end_time'] / 1000
            span_words.append((begin_abs, end_abs, mid, word['text'], word['punctuation']))
    return span_words, (not words)



from modules.official.provider_asr_cloud.window_modes import (
    _block_rows,
    _block_rows_with_words,
    _mapped_rows,
    _preserve_whole_tail_words,
    _run_cloud_mode,
    _segment_rows_with_words,
    _slice_wav_span,
    _trim_overlap_subword_boundaries,
    _whole_rows_with_words,
    _write_secondary_words,
)

def transcribe(
    segments,
    audio_dir,
    artifact,
    cache_dir,
    config=None,
    *,
    transport=None,
    local=None,
    sleep=time.sleep,
    diagnostic=None,
    api_key=None,
    secondary_api_key=None,
    client_factory=None,
):
    """Return report; each segment has segment_id and audio_dir/<segment_id>.wav.

    local, if supplied, is a zero-argument callable returning a runner report. On
    cloud failure it runs once for the whole stage, before any transcript write.
    """
    started = time.monotonic()
    cfg = configuration(config)
    report = diagnostic if diagnostic is not None else {}
    report.update({
        'backend': cfg['backend'],
        'protocol': cfg['protocol'],
        'model': cfg['model'],
        'fallback': None,
        'requests': 0,
        'failures': 0,
        'retries': 0,
        'cache_hits': 0,
        'no_words': 0,
        'audio_seconds': 0.0,
        'wall_seconds': 0.0,
        'cost': 'unknown',
        'failed_block_index': None,
    })
    key = _resolve_protocol_key(cfg['protocol'], api_key)
    sec_cfg = cfg.get('secondary')
    sec_key = _resolve_protocol_key(sec_cfg['protocol'], secondary_api_key) if sec_cfg else ''
    secrets = tuple(s for s in dict.fromkeys((key, sec_key)) if s)

    # Never permit secrets in configuration or segment metadata destined for disk.
    if _check_secrets(secrets, json.dumps({'config': cfg, 'segments': segments}, ensure_ascii=False)):
        raise CloudError('secret_in_input')
    if cfg['backend'] == 'local':
        if local is None:
            raise CloudError('local_unavailable')
        result = local()
        report.update({'status': 'completed', 'local_report': result, 'wall_seconds': time.monotonic() - started})
        return report

    try:
        if not isinstance(segments, list) or not segments:
            raise CloudError('invalid_segments')
        ids = [s.get('segment_id') for s in segments if isinstance(s, dict)]
        if len(ids) != len(segments) or len(set(ids)) != len(ids) or any(
            not isinstance(i, str) or not i or Path(i).name != i or i in ('.', '..') or '/' in i or '\\' in i
            for i in ids
        ):
            raise CloudError('invalid_segments')
        if Path(artifact).exists():
            raise CloudError('artifact_exists')
        transport = transport or RequestsTransport()

        rows = None
        sec_report = None
        sec_result = None
        sec_exc = None
        if sec_cfg is not None and sec_key:
            sec_report = {
                'status': 'completed',
                'protocol': sec_cfg['protocol'],
                'model': sec_cfg['model'],
                'requests': 0,
                'failures': 0,
                'retries': 0,
                'cache_hits': 0,
                'no_words': 0,
                'audio_seconds': 0.0,
                'failed_block_index': None,
            }

            def _run_secondary():
                return _run_cloud_mode(
                    segments, audio_dir, cache_dir, sec_cfg, transport, sec_key, sec_report, sleep, secrets,
                    client_factory=client_factory,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                pri_fut = pool.submit(
                    _run_cloud_mode,
                    segments, audio_dir, cache_dir, cfg, transport, key, report, sleep, secrets,
                    client_factory=client_factory,
                )
                sec_fut = pool.submit(_run_secondary)
                try:
                    rows, _ = pri_fut.result()
                except Exception as exc_pri:
                    primary_exc = exc_pri
                    try:
                        sec_result = sec_fut.result()
                    except Exception as exc_sec:
                        sec_exc = exc_sec
                else:
                    primary_exc = None
                    try:
                        sec_result = sec_fut.result()
                    except Exception as exc_sec:
                        sec_exc = exc_sec

            if primary_exc is not None:
                primary_code = primary_exc.code if isinstance(primary_exc, CloudError) else 'input_or_io_error'
                if primary_code in _FATAL_CLOUD_CODES:
                    raise primary_exc
                if sec_exc is not None:
                    raise sec_exc
                rows, _ = sec_result
                for k_stat in ('requests', 'failures', 'retries', 'cache_hits', 'no_words'):
                    report[k_stat] += sec_report.get(k_stat, 0)
                report['fallback'] = {'from': cfg['protocol'], 'to': sec_cfg['protocol'], 'reason': primary_code}
                report['protocol'] = sec_cfg['protocol']
                report['model'] = sec_cfg['model']
                sec_cfg = None
        else:
            try:
                rows, _ = _run_cloud_mode(
                    segments, audio_dir, cache_dir, cfg, transport, key, report, sleep, secrets,
                    client_factory=client_factory,
                )
            except Exception as primary_exc:
                primary_code = primary_exc.code if isinstance(primary_exc, CloudError) else 'input_or_io_error'
                if primary_code in _FATAL_CLOUD_CODES or not sec_cfg or not sec_key:
                    raise
                sec_report = {'requests': 0, 'failures': 0, 'retries': 0, 'cache_hits': 0, 'no_words': 0, 'audio_seconds': 0.0, 'failed_block_index': None}
                rows, _ = _run_cloud_mode(
                    segments, audio_dir, cache_dir, sec_cfg, transport, sec_key, sec_report, sleep, secrets,
                    client_factory=client_factory,
                )
                for k_stat in ('requests', 'failures', 'retries', 'cache_hits', 'no_words'):
                    report[k_stat] += sec_report.get(k_stat, 0)
                report['fallback'] = {'from': cfg['protocol'], 'to': sec_cfg['protocol'], 'reason': primary_code}
                report['protocol'] = sec_cfg['protocol']
                report['model'] = sec_cfg['model']
                sec_cfg = None

        write_json(artifact, rows)
        report['failed_block_index'] = None

        if sec_cfg is not None and sec_report is not None:
            if sec_exc is not None:
                sec_code = sec_exc.code if isinstance(sec_exc, CloudError) else 'input_or_io_error'
                if sec_code in ('unsafe_url', 'secret_in_input', 'secret_in_response'):
                    raise CloudError(sec_code) from None
                sec_report['status'] = 'failed'
                sec_report['error_code'] = sec_code
            else:
                sec_rows, sec_words = sec_result
                sec_report['failed_block_index'] = None
                sec_path = _write_secondary_words(artifact, cfg, sec_cfg, sec_rows, sec_words, secrets)
                sec_report['word_count'] = len(sec_words)
                sec_report['artifact'] = str(sec_path)
            report['secondary_report'] = sec_report
        elif sec_cfg is not None and not sec_key:
            report['secondary_report'] = {
                'status': 'failed',
                'protocol': sec_cfg['protocol'],
                'model': sec_cfg['model'],
                'requests': 0,
                'failures': 0,
                'retries': 0,
                'cache_hits': 0,
                'no_words': 0,
                'audio_seconds': 0.0,
                'failed_block_index': None,
                'error_code': 'missing_key',
            }

        report.update({'status': 'completed', 'count': len(rows), 'artifact': str(artifact)})
    except Exception as exc:
        report['wall_seconds'] = time.monotonic() - started
        code = exc.code if isinstance(exc, CloudError) else 'input_or_io_error'
        report.update({'status': 'failed', 'error_code': code})
        if code in _FATAL_CLOUD_CODES:
            raise CloudError(code) from None
        if cfg['fallback'] != 'local' or local is None:
            raise CloudError(code) from None
        result = local()
        report.update({'backend': 'local', 'fallback': {'from': 'cloud', 'reason': code}, 'status': 'completed', 'local_report': result})
    report['wall_seconds'] = time.monotonic() - started
    return report


def _rows(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('empty or invalid manifest: ' + str(path))
    ids = [row.get('segment_id') for row in rows if isinstance(row, dict)]
    if len(ids) != len(rows) or not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('invalid or duplicate segment IDs')
    return rows


def _host_output_root(api):
    if 'snapshot' in api.declaration.get('host_capabilities', []):
        out = api.snapshot().get('environment', {}).get('output')
    else:
        out = api._host.environment.get('output') if hasattr(api, '_host') else None
    if isinstance(out, str) and out:
        return (_ROOT / out).resolve()
    return None


class Implementation:
    """Host module entrypoint for official `provider.asr.cloud`."""

    def __init__(self, settings):
        self.settings = settings

    def invoke(self, operation, arguments, api):
        if operation != 'transcribe_bound':
            raise ModuleError('UnknownOperation', operation)
        work_arg = arguments.get('work')
        if not isinstance(work_arg, str) or not work_arg:
            raise ModuleError('InvalidConfig', 'provider.asr.cloud requires work directory')
        work = Path(work_arg).resolve()
        output = _host_output_root(api)
        if output is not None and (work == output or output not in work.parents):
            raise ModuleError('InvalidWorkDirectory', 'work must be inside this Host output')
        qw_key = str(api.environment('QIANWEN_API_KEY', '') or '').strip()
        declared_env = (getattr(api, 'declaration', None) or {}).get('environment') or []
        raw_el = api.environment('ELEVENLABS_API_KEY', '') if 'ELEVENLABS_API_KEY' in declared_env else ''
        el_key = resolve_elevenlabs_api_key(raw_el)
        cloud_cfg = arguments.get('cloud_asr')
        if cloud_cfg is None:
            cloud_cfg = {}
        report_path = work / 'cloud-asr-usage.json'
        diagnostic = {'requests': 0, 'failed_block_index': None}
        try:
            settings = configuration(cloud_cfg)
        except CloudError as exc:
            failure = {
                'status': 'failed',
                'error_code': exc.code,
                'requests': 0,
                'http_requests': 0,
                'failed_block_index': None,
            }
            if not report_path.exists():
                write_json(report_path, failure)
            raise ModuleError('CloudAsrFailed', exc.code, partial=failure, legacy_identity='cloud_asr') from None
        if settings['backend'] == 'local':
            return {
                'report': {
                    'status': 'fallback_requested',
                    'backend': 'local',
                    'fallback_reason': 'explicit_local',
                    'requests': 0,
                    'failures': 0,
                    'retries': 0,
                    'cache_hits': 0,
                    'no_words': 0,
                    'audio_seconds': 0.0,
                    'wall_seconds': 0.0,
                    'cost': 'unknown',
                    'failed_block_index': None,
                }
            }, []
        primary_key = el_key if settings['protocol'] == 'elevenlabs' else qw_key
        sec_cfg = settings.get('secondary')
        secondary_key = (el_key if sec_cfg['protocol'] == 'elevenlabs' else qw_key) if sec_cfg else ''
        try:
            segments = _rows(work / 'segments.json')
            report = transcribe(
                segments,
                work / 'segments',
                work / 'transcript_segments.raw.json',
                work / 'cloud-asr-cache',
                settings,
                local=None,
                diagnostic=diagnostic,
                api_key=primary_key,
                secondary_api_key=secondary_key,
            )
            write_json(report_path, report)
            return {'report': {**report, 'usage_artifact': str(report_path)}}, []
        except Exception as exc:
            code = exc.code if isinstance(exc, CloudError) else diagnostic.get('error_code', 'input_or_io_error')
            if settings['fallback'] == 'local' and code not in _FATAL_CLOUD_CODES:
                fallback_report = dict(diagnostic)
                fallback_report['status'] = 'fallback_requested'
                fallback_report['fallback_reason'] = code
                return {'report': fallback_report}, []
            failure = {
                'status': 'failed',
                'error_code': code,
                'requests': diagnostic.get('requests', 0),
                'http_requests': diagnostic.get('http_requests', 0),
                'failed_block_index': diagnostic.get('failed_block_index'),
            }
            if not report_path.exists():
                write_json(report_path, failure)
            raise ModuleError('CloudAsrFailed', code, partial=failure, legacy_identity='cloud_asr') from None
