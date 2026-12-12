"""Official per-segment and block cloud ASR provider."""
import hashlib
import io
import json
import math
import os
import time
import wave
from pathlib import Path

from host.contracts import ModuleError
from modules.official.provider_asr_cloud.client import CloudError, RequestsTransport, filetrans, flash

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

MODELS = {'flash': 'qwen-audio-3.1-asr-flash', 'filetrans': 'qwen-audio-3.1-asr-flash-filetrans'}


def configuration(values=None):
    """Validate and freeze cloud ASR configuration, keeping post_retry_limit=0 and concurrency=1."""
    values = dict(values or {})
    allowed = {'backend', 'fallback', 'protocol', 'model', 'parameters', 'context', 'timeout', 'retries', 'retry_delay', 'poll_limit', 'poll_interval', 'mode', 'get_retry_limit', 'get_retry_backoff_seconds', 'post_retry_limit', 'concurrency'}
    if set(values) - allowed:
        raise CloudError('invalid_config')
    protocol = values.get('protocol', 'filetrans')
    if protocol not in MODELS:
        raise CloudError('invalid_config')
    cfg = {'backend': 'cloud', 'fallback': 'local', 'protocol': protocol, 'model': MODELS[protocol],
           'parameters': {'format': 'wav', 'sample_rate': '16000'} if protocol == 'flash' else {},
           'context': [], 'timeout': 240, 'retries': 2, 'retry_delay': 1, 'poll_limit': 150, 'poll_interval': 2,
           'mode': 'segment', 'get_retry_limit': 0, 'get_retry_backoff_seconds': [], 'post_retry_limit': 0, 'concurrency': 1}
    cfg.update(values)
    if (cfg['backend'] not in ('cloud', 'local') or cfg['fallback'] not in ('local', 'none') or
        not isinstance(cfg['model'], str) or not cfg['model'] or not isinstance(cfg['parameters'], dict) or
        not isinstance(cfg['context'], list) or type(cfg['retries']) is not int or cfg['retries'] < 0 or
        type(cfg['poll_limit']) is not int or cfg['poll_limit'] < 1 or
        any(type(cfg[k]) not in (int, float) or not 0 <= cfg[k] <= 86400 for k in ('timeout', 'retry_delay', 'poll_interval')) or not cfg['timeout'] or
        cfg['mode'] not in ('segment', 'block') or type(cfg['concurrency']) is not int or cfg['concurrency'] != 1 or
        type(cfg['get_retry_limit']) is not int or cfg['get_retry_limit'] < 0 or
        type(cfg['post_retry_limit']) is not int or cfg['post_retry_limit'] != 0 or
        not isinstance(cfg['get_retry_backoff_seconds'], list) or len(cfg['get_retry_backoff_seconds']) != cfg['get_retry_limit'] or
        any(type(x) not in (int, float) or not 0 <= x <= 86400 for x in cfg['get_retry_backoff_seconds'])):
        raise CloudError('invalid_config')
    try:
        json.dumps(cfg, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        raise CloudError('invalid_config') from None
    return cfg


def write_json(path, value):
    """Write a brand-new UTF-8 JSON file using LF endings (fails if already exists)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def _block_rows(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep):
    """Transcribe disjoint segment-boundary blocks, then map word midpoints."""
    ordered = []
    for segment in segments:
        audio_path = Path(segment.get('audio_path') or (Path(audio_dir) / (segment['segment_id'] + '.wav'))).resolve()
        if not audio_path.is_relative_to(Path(audio_dir).resolve()):
            raise CloudError('invalid_segments')
        start, end = segment.get('global_start_time'), segment.get('global_end_time')
        if (type(start) not in (int, float) or type(end) not in (int, float) or
                not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start):
            raise CloudError('invalid_segments')
        if end - start > 300:
            raise CloudError('block_too_long')
        logical_start = segment.get('logical_start_time', start)
        logical_end = segment.get('logical_end_time', end)
        if (type(logical_start) not in (int, float) or type(logical_end) not in (int, float) or
                not math.isfinite(logical_start) or not math.isfinite(logical_end) or
                logical_start < start or logical_end > end or logical_end <= logical_start):
            raise CloudError('invalid_segments')
        if logical_end - logical_start > 300:
            raise CloudError('block_too_long')
        ordered.append((logical_start, logical_end, segment))
    ordered.sort(key=lambda x: (x[0], x[1]))
    components = []
    for start, end, _ in ordered:
        if components and start < components[-1][1]:
            components[-1][1] = max(end, components[-1][1])
        else:
            components.append([start, end])
    blocks = []
    for start, end in components:
        if end - start > 300:
            raise CloudError('block_too_long')
        if blocks and end - blocks[-1][0] <= 300:
            blocks[-1][1] = end
        else:
            blocks.append([start, end])

    source = Path(audio_dir).parent / 'audio.wav'
    try:
        wav = wave.open(str(source), 'rb')
    except (OSError, wave.Error, EOFError):
        raise CloudError('audio_unavailable') from None
    all_words, empty_blocks = [], []
    with wav:
        rate, frames = wav.getframerate(), wav.getnframes()
        if rate <= 0 or wav.getcomptype() != 'NONE':
            raise CloudError('audio_unavailable')
        for block_index, (start, end) in enumerate(blocks):
            report['failed_block_index'] = block_index
            first, last = round(start * rate), round(end * rate)
            # Segment manifests serialize EOF to milliseconds; read only real frames.
            if last > frames and end == round(frames / rate, 3):
                last = frames
            if first < 0 or last > frames or first >= last:
                raise CloudError('audio_unavailable')
            wav.setpos(first)
            samples = wav.readframes(last - first)
            if len(samples) != (last - first) * wav.getnchannels() * wav.getsampwidth():
                raise CloudError('audio_unavailable')
            buffer = io.BytesIO()
            with wave.open(buffer, 'wb') as output:
                output.setparams((wav.getnchannels(), wav.getsampwidth(), rate, 0, 'NONE', 'not compressed'))
                output.writeframes(samples)
            raw = buffer.getvalue()
            report['audio_seconds'] += (last - first) / rate
            identity = {'audio_sha256': hashlib.sha256(raw).hexdigest(), 'protocol': cfg['protocol'],
                        'model': cfg['model'], 'parameters': cfg['parameters'], 'context': cfg['context'], 'mode': 'block'}
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            cache = Path(cache_dir) / (digest + '.json')
            cached = cache.exists()
            if cached:
                try:
                    result = json.loads(cache.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    raise CloudError('invalid_cache') from None
            else:
                if not key:
                    raise CloudError('missing_key')
                report['requests'] += 1
                try:
                    result = (flash(transport, key, raw, cfg, stats=report) if cfg['protocol'] == 'flash'
                              else filetrans(transport, key, raw, cfg, sleep=sleep, stats=report))
                except CloudError:
                    report['failures'] += 1
                    raise
            code = 'invalid_cache' if cached else 'invalid_response'
            if (not isinstance(result, dict) or not isinstance(result.get('text'), str) or
                    not isinstance(result.get('words'), list) or
                    (cached and set(result) - {'text', 'words', 'imputed'}) or
                    ('imputed' in result and result['imputed'] != 'service_no_words_failure')):
                raise CloudError(code)
            words = []
            for word in result['words']:
                if not isinstance(word, dict):
                    raise CloudError(code)
                begin, finish = word.get('begin_time'), word.get('end_time')
                text, punctuation = word.get('text', ''), word.get('punctuation', '')
                if (type(begin) not in (int, float) or type(finish) not in (int, float) or
                        not math.isfinite(begin) or not math.isfinite(finish) or begin < 0 or finish < begin or
                        not isinstance(text, str) or not isinstance(punctuation, str)):
                    raise CloudError(code)
                words.append({'begin_time': begin, 'end_time': finish, 'text': text, 'punctuation': punctuation})
            result = {'text': result['text'], 'words': words, **({'imputed': result['imputed']} if 'imputed' in result else {})}
            if key and key in json.dumps(result, ensure_ascii=False):
                raise CloudError('secret_in_response')
            if cached:
                report['cache_hits'] += 1
            else:
                try:
                    write_json(cache, result)
                except FileExistsError:
                    pass
            if not words:
                report['no_words'] += 1
                report['failures'] += 1
                empty_blocks.append((start, end))
            for word in words:
                mid = start + (word['begin_time'] + word['end_time']) / 2000
                if start <= mid < end:
                    begin_abs = start + word['begin_time'] / 1000
                    end_abs = start + word['end_time'] / 1000
                    all_words.append((begin_abs, end_abs, mid, word['text'], word['punctuation']))
    return _mapped_rows(segments, audio_dir, all_words, empty_blocks, key)


def _trim_overlap_subword_boundaries(segments, seg_indices, all_words, max_gap_s=0.25):
    """Trim unpunctuated subword fragments cut across overlapping segment boundaries."""
    if len(segments) < 2 or not all_words:
        return
    order = sorted(range(len(segments)), key=lambda i: (segments[i]['global_start_time'], segments[i]['global_end_time']))
    for pos in range(len(order) - 1):
        i, j = order[pos], order[pos + 1]
        if segments[i]['global_end_time'] <= segments[j]['global_start_time']:
            continue
        cur_set = set(seg_indices[i])
        nxt_set = set(seg_indices[j])
        while seg_indices[i]:
            last_idx = seg_indices[i][-1]
            next_idx = last_idx + 1
            if (
                next_idx < len(all_words)
                and last_idx in nxt_set
                and next_idx in nxt_set
                and next_idx not in cur_set
                and all_words[last_idx][4] == ''
                and all_words[next_idx][0] - all_words[last_idx][1] <= max_gap_s
            ):
                cur_set.remove(seg_indices[i].pop())
            else:
                break
    for pos in range(1, len(order)):
        i, j = order[pos - 1], order[pos]
        if segments[i]['global_end_time'] <= segments[j]['global_start_time']:
            continue
        prev_set = set(seg_indices[i])
        cur_set = set(seg_indices[j])
        while seg_indices[j]:
            first_idx = seg_indices[j][0]
            prev_idx = first_idx - 1
            if (
                prev_idx >= 0
                and first_idx in prev_set
                and prev_idx in prev_set
                and prev_idx not in cur_set
                and all_words[prev_idx][4] == ''
                and all_words[first_idx][0] - all_words[prev_idx][1] <= max_gap_s
            ):
                popped_idx = seg_indices[j].pop(0)
                cur_set.remove(popped_idx)
                if all_words[popped_idx][4] != '':
                    break
            else:
                break


def _mapped_rows(segments, audio_dir, all_words, empty_blocks, key):
    """Project absolute word midpoints to all overlapping canonical intervals."""
    seg_indices = []
    for segment in segments:
        start, end = segment['global_start_time'], segment['global_end_time']
        seg_indices.append([idx for idx, (_, _, mid, _, _) in enumerate(all_words) if start <= mid < end])
    _trim_overlap_subword_boundaries(segments, seg_indices, all_words)
    rows = []
    for segment, indices in zip(segments, seg_indices):
        start, end = segment['global_start_time'], segment['global_end_time']
        audio_path = Path(segment.get('audio_path') or (Path(audio_dir) / (segment['segment_id'] + '.wav'))).resolve()
        if not audio_path.is_relative_to(Path(audio_dir).resolve()):
            raise CloudError('invalid_segments')
        row = {'segment_id': segment['segment_id'], 'audio_path': str(audio_path),
               'global_start_time': start, 'global_end_time': end, 'language': None,
               'raw_model_output': None, 'error': 'service_no_words_failure' if any(start < b and end > a for a, b in empty_blocks) else None,
               'text': ''.join(all_words[idx][3] + all_words[idx][4] for idx in indices), 'status': 'completed'}
        if key and key in json.dumps(row, ensure_ascii=False):
            raise CloudError('secret_in_response')
        rows.append(row)
    return rows


def transcribe(segments, audio_dir, artifact, cache_dir, config=None, *, transport=None, local=None, sleep=time.sleep, diagnostic=None, api_key=None):
    """Return report; each segment has segment_id and audio_dir/<segment_id>.wav.

    local, if supplied, is a zero-argument callable returning a runner report. On
    cloud failure it runs once for the whole stage, before any transcript write.
    """
    started = time.monotonic()
    cfg = configuration(config)
    report = diagnostic if diagnostic is not None else {}
    report.update({'backend': cfg['backend'], 'fallback': None, 'requests': 0, 'failures': 0,
                   'retries': 0, 'cache_hits': 0, 'no_words': 0, 'audio_seconds': 0.0, 'wall_seconds': 0.0,
                   'cost': 'unknown', 'failed_block_index': None})
    key = (os.environ.get('QIANWEN_API_KEY', '') if api_key is None else api_key).strip()
    # Never permit secrets in configuration or segment metadata destined for disk.
    if key and key in json.dumps({'config': cfg, 'segments': segments}, ensure_ascii=False):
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
        if len(ids) != len(segments) or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i or Path(i).name != i or i in ('.', '..') or '/' in i or '\\' in i for i in ids):
            raise CloudError('invalid_segments')
        if Path(artifact).exists():
            raise CloudError('artifact_exists')
        transport = transport or RequestsTransport()
        rows = []
        if cfg['mode'] == 'block':
            rows = _block_rows(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep)
        for segment_index, segment in enumerate(segments if cfg['mode'] == 'segment' else []):
            report['failed_block_index'] = segment_index
            audio_path = Path(segment.get('audio_path') or (Path(audio_dir) / (segment['segment_id'] + '.wav'))).resolve()
            if not audio_path.is_relative_to(Path(audio_dir).resolve()):
                raise CloudError('invalid_segments')
            try:
                raw = audio_path.read_bytes()
            except OSError:
                raise CloudError('audio_unavailable') from None
            with wave.open(io.BytesIO(raw), 'rb') as wav:
                report['audio_seconds'] += wav.getnframes() / wav.getframerate()
            identity = {'audio_sha256': hashlib.sha256(raw).hexdigest(), 'protocol': cfg['protocol'],
                        'model': cfg['model'], 'parameters': cfg['parameters'], 'context': cfg['context']}
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            cache = Path(cache_dir) / (digest + '.json')
            if cache.exists():
                try:
                    result = json.loads(cache.read_text(encoding='utf-8'))
                    if (not isinstance(result, dict) or set(result) - {'text', 'imputed'} or
                            not isinstance(result.get('text'), str) or
                            ('imputed' in result and result['imputed'] != 'service_no_words_failure')):
                        raise ValueError()
                except Exception:
                    raise CloudError('invalid_cache') from None
                report['cache_hits'] += 1
            else:
                if not key:
                    raise CloudError('missing_key')
                for attempt in range(cfg['retries'] + 1):
                    report['requests'] += 1
                    try:
                        result = (flash(transport, key, raw, cfg, stats=report) if cfg['protocol'] == 'flash'
                                  else filetrans(transport, key, raw, cfg, sleep=sleep, stats=report))
                        if not isinstance(result.get('text'), str):
                            raise CloudError('invalid_response')
                        # Store only normalized text and explicit no-words marker, never service metadata.
                        result = {'text': result['text'], **({'imputed': result['imputed']} if 'imputed' in result else {})}
                        if key in json.dumps(result, ensure_ascii=False):
                            raise CloudError('secret_in_response')
                        break
                    except CloudError as exc:
                        report['failures'] += 1
                        if exc.code in ('unsafe_url', 'secret_in_response') or attempt == cfg['retries']:
                            raise
                        report['retries'] += 1
                        sleep(cfg['retry_delay'])
                try:
                    write_json(cache, result)
                except FileExistsError:
                    pass
            if result.get('imputed') == 'service_no_words_failure':
                report['no_words'] += 1
            row = {'segment_id': segment['segment_id'], 'audio_path': str(audio_path),
                   'global_start_time': segment['global_start_time'], 'global_end_time': segment['global_end_time'],
                   'language': None, 'raw_model_output': None, 'error': None,
                   'text': result['text'], 'status': 'completed'}
            if key and key in json.dumps(row, ensure_ascii=False):
                raise CloudError('secret_in_response')
            rows.append(row)
        write_json(artifact, rows)
        report['failed_block_index'] = None
        report.update({'status': 'completed', 'count': len(rows), 'artifact': str(artifact)})
    except Exception as exc:
        report['wall_seconds'] = time.monotonic() - started
        code = exc.code if isinstance(exc, CloudError) else 'input_or_io_error'
        report.update({'status': 'failed', 'error_code': code})
        if code in ('unsafe_url', 'secret_in_input', 'secret_in_response', 'artifact_exists', 'invalid_config', 'invalid_segments', 'invalid_cache', 'input_or_io_error'):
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
        key = api.environment('QIANWEN_API_KEY', '')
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
                api_key=key,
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
