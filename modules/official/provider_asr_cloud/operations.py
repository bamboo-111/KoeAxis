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


def _slice_wav_span(wav, rate, frames, start, end):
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
    return buffer.getvalue(), (last - first) / rate


def _preserve_whole_tail_words(segments, audio_dir, source, duration_s, all_words):
    """Ensure trailing whole-audio ASR words past the final VAD segment are never silently dropped."""
    if not segments or not all_words or duration_s <= 0:
        return segments
    last_idx = max(range(len(segments)), key=lambda i: float(segments[i]['global_end_time']))
    last_seg = segments[last_idx]
    last_start = float(last_seg['global_start_time'])
    last_end = float(last_seg['global_end_time'])
    tail_words = [
        w for w in all_words
        if w[2] >= last_end and re.search(r'[A-Za-z0-9ぁ-んァ-ヴ一-龥]', str(w[3]) + str(w[4]))
    ]
    if not tail_words:
        return segments
    max_word_end = max(float(w[1]) for w in tail_words)
    needed_end = min(round(duration_s, 3), round(max_word_end + 0.3, 3))
    if needed_end <= last_end + 0.05:
        return segments

    updated_segments = [dict(seg) for seg in segments]
    audio_dir_path = Path(audio_dir).resolve()
    try:
        with wave.open(str(source), 'rb') as wav:
            rate, frames = wav.getframerate(), wav.getnframes()
            if needed_end - last_start <= 28.0:
                target = updated_segments[last_idx]
                target['global_end_time'] = needed_end
                if 'logical_end_time' in target:
                    target['logical_end_time'] = max(float(target['logical_end_time']), needed_end)
                if 'duration' in target:
                    target['duration'] = round(needed_end - last_start, 3)
                seg_wav = Path(target.get('audio_path') or (audio_dir_path / (target['segment_id'] + '.wav'))).resolve()
                if seg_wav.is_relative_to(audio_dir_path):
                    sliced, _ = _slice_wav_span(wav, rate, frames, last_start, needed_end)
                    tmp_wav = seg_wav.with_name(seg_wav.name + '.tmp')
                    tmp_wav.write_bytes(sliced)
                    os.replace(tmp_wav, seg_wav)
            else:
                first_tail_start = max(last_end - 0.3, min(float(w[0]) for w in tail_words) - 0.3)
                tail_start = max(0.0, round(first_tail_start, 3))
                tail_end = min(needed_end, round(tail_start + 25.0, 3))
                existing_ids = {str(s.get('segment_id') or '') for s in updated_segments}
                next_num = len(updated_segments) + 1
                while f'segment_{next_num:06d}' in existing_ids:
                    next_num += 1
                seg_id = f'segment_{next_num:06d}'
                seg_wav = (audio_dir_path / f'{seg_id}.wav').resolve()
                sliced, _ = _slice_wav_span(wav, rate, frames, tail_start, tail_end)
                tmp_wav = seg_wav.with_name(seg_wav.name + '.tmp')
                tmp_wav.write_bytes(sliced)
                os.replace(tmp_wav, seg_wav)
                new_seg = {
                    'segment_id': seg_id,
                    'audio_path': str(seg_wav),
                    'source_audio_path': str(last_seg.get('source_audio_path') or source.resolve()),
                    'global_start_time': tail_start,
                    'global_end_time': tail_end,
                    'duration': round(tail_end - tail_start, 3),
                    'logical_start_time': tail_start,
                    'logical_end_time': tail_end,
                }
                updated_segments.append(new_seg)
    except (OSError, wave.Error, EOFError):
        return segments

    seg_manifest = audio_dir_path.parent / 'segments.json'
    if seg_manifest.is_file():
        try:
            tmp_manifest = seg_manifest.with_name(seg_manifest.name + '.tmp')
            tmp_manifest.write_text(
                json.dumps(updated_segments, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
                newline='\n',
            )
            os.replace(tmp_manifest, seg_manifest)
        except OSError:
            pass
    return updated_segments


def _whole_rows_with_words(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep, secrets=(), client_factory=None):
    """Transcribe whole source audio in a single pass and map words to segments."""
    for segment in segments:
        audio_path = Path(segment.get('audio_path') or (Path(audio_dir) / (segment['segment_id'] + '.wav'))).resolve()
        if not audio_path.is_relative_to(Path(audio_dir).resolve()):
            raise CloudError('invalid_segments')
        start, end = segment.get('global_start_time'), segment.get('global_end_time')
        if (
            type(start) not in (int, float)
            or type(end) not in (int, float)
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            raise CloudError('invalid_segments')

    source = Path(audio_dir).parent / 'audio.wav'
    try:
        with wave.open(str(source), 'rb') as wav:
            rate, frames = wav.getframerate(), wav.getnframes()
            if rate <= 0 or frames <= 0 or wav.getcomptype() != 'NONE':
                raise CloudError('audio_unavailable')
            duration_s = frames / rate
        raw = source.read_bytes()
    except CloudError:
        raise
    except (OSError, wave.Error, EOFError):
        raise CloudError('audio_unavailable') from None

    report['failed_block_index'] = 0
    report['audio_seconds'] += duration_s
    all_words, empty = _cached_span_transcribe(
        raw=raw,
        span_start=0.0,
        span_end=max(duration_s, max(float(s['global_end_time']) for s in segments)),
        cfg=cfg,
        mode_tag='whole',
        cache_dir=cache_dir,
        transport=transport,
        key=key,
        secrets=secrets or ([key] if key else []),
        report=report,
        sleep=sleep,
        client_factory=client_factory,
    )
    effective_segments = _preserve_whole_tail_words(segments, audio_dir, source, duration_s, all_words)
    empty_blocks = [(0.0, max(duration_s, max(float(s['global_end_time']) for s in effective_segments)))] if empty else []
    rows = _mapped_rows(effective_segments, audio_dir, all_words, empty_blocks, secrets or ([key] if key else []))
    return rows, all_words


def _block_rows_with_words(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep, secrets=(), client_factory=None):
    """Transcribe disjoint segment-boundary blocks, returning `(rows, all_words)`."""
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
    effective_secrets = secrets or ([key] if key else [])
    with wav:
        rate, frames = wav.getframerate(), wav.getnframes()
        if rate <= 0 or wav.getcomptype() != 'NONE':
            raise CloudError('audio_unavailable')
        for block_index, (start, end) in enumerate(blocks):
            report['failed_block_index'] = block_index
            raw, span_seconds = _slice_wav_span(wav, rate, frames, start, end)
            report['audio_seconds'] += span_seconds
            span_words, is_empty = _cached_span_transcribe(
                raw=raw,
                span_start=start,
                span_end=end,
                cfg=cfg,
                mode_tag='block',
                cache_dir=cache_dir,
                transport=transport,
                key=key,
                secrets=effective_secrets,
                report=report,
                sleep=sleep,
                client_factory=client_factory,
            )
            if is_empty:
                empty_blocks.append((start, end))
            all_words.extend(span_words)
    return _mapped_rows(segments, audio_dir, all_words, empty_blocks, effective_secrets), all_words


def _block_rows(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep):
    rows, _ = _block_rows_with_words(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep)
    return rows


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


def _mapped_rows(segments, audio_dir, all_words, empty_blocks, key_or_secrets):
    """Project absolute word midpoints to all overlapping canonical intervals."""
    secrets = [key_or_secrets] if isinstance(key_or_secrets, str) else list(key_or_secrets or ())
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
        row = {
            'segment_id': segment['segment_id'],
            'audio_path': str(audio_path),
            'global_start_time': start,
            'global_end_time': end,
            'language': None,
            'raw_model_output': None,
            'error': 'service_no_words_failure' if any(start < b and end > a for a, b in empty_blocks) else None,
            'text': ''.join(all_words[idx][3] + all_words[idx][4] for idx in indices),
            'status': 'completed',
        }
        if _check_secrets(secrets, json.dumps(row, ensure_ascii=False)):
            raise CloudError('secret_in_response')
        rows.append(row)
    return rows


def _segment_rows_with_words(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep, secrets, client_factory=None):
    rows = []
    all_words = []
    for segment_index, segment in enumerate(segments):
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
        identity = {
            'audio_sha256': hashlib.sha256(raw).hexdigest(),
            'protocol': cfg['protocol'],
            'model': cfg['model'],
            'parameters': cfg['parameters'],
            'context': cfg['context'],
        }
        if cfg.get('keyterms'):
            identity['keyterms'] = cfg['keyterms']
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()
        ).hexdigest()
        cache = Path(cache_dir) / (digest + '.json')
        if cache.exists():
            try:
                result = json.loads(cache.read_text(encoding='utf-8'))
                if (
                    not isinstance(result, dict)
                    or set(result) - {'text', 'imputed', 'words'}
                    or not isinstance(result.get('text'), str)
                    or ('imputed' in result and result['imputed'] != 'service_no_words_failure')
                ):
                    raise ValueError()
            except Exception:
                raise CloudError('invalid_cache') from None
            report['cache_hits'] += 1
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
            if not isinstance(result.get('text'), str):
                raise CloudError('invalid_response')
            cleaned = {'text': result['text'], **({'imputed': result['imputed']} if 'imputed' in result else {})}
            if cfg['protocol'] == 'elevenlabs' and isinstance(result.get('words'), list):
                cleaned['words'] = result['words']
            if _check_secrets(secrets, json.dumps(cleaned, ensure_ascii=False)):
                raise CloudError('secret_in_response')
            result = cleaned
            try:
                write_json(cache, result)
            except FileExistsError:
                pass
        if result.get('imputed') == 'service_no_words_failure':
            report['no_words'] += 1
        seg_start = float(segment['global_start_time'])
        for word in result.get('words') or []:
            if isinstance(word, dict) and 'begin_time' in word and 'end_time' in word:
                ws = seg_start + float(word['begin_time']) / 1000.0
                we = seg_start + float(word['end_time']) / 1000.0
                all_words.append((ws, we, (ws + we) / 2.0, str(word.get('text', '')), str(word.get('punctuation', ''))))
        row = {
            'segment_id': segment['segment_id'],
            'audio_path': str(audio_path),
            'global_start_time': segment['global_start_time'],
            'global_end_time': segment['global_end_time'],
            'language': None,
            'raw_model_output': None,
            'error': None,
            'text': result['text'],
            'status': 'completed',
        }
        if _check_secrets(secrets, json.dumps(row, ensure_ascii=False)):
            raise CloudError('secret_in_response')
        rows.append(row)
    return rows, all_words


def _run_cloud_mode(segments, audio_dir, cache_dir, cfg, transport, key, report, sleep, secrets, client_factory=None):
    if cfg['mode'] == 'whole':
        return _whole_rows_with_words(
            segments, audio_dir, cache_dir, cfg, transport, key, report, sleep,
            secrets=secrets, client_factory=client_factory,
        )
    if cfg['mode'] == 'block':
        return _block_rows_with_words(
            segments, audio_dir, cache_dir, cfg, transport, key, report, sleep,
            secrets=secrets, client_factory=client_factory,
        )
    return _segment_rows_with_words(
        segments, audio_dir, cache_dir, cfg, transport, key, report, sleep,
        secrets=secrets, client_factory=client_factory,
    )


def _write_secondary_words(artifact_path, primary_cfg, secondary_cfg, sec_rows, sec_words, secrets):
    out_path = Path(artifact_path).parent / 'asr_secondary_words.json'
    payload = {
        'schema': 'dual-asr-secondary-v1',
        'primary': {'protocol': primary_cfg['protocol'], 'model': primary_cfg['model']},
        'secondary': {'protocol': secondary_cfg['protocol'], 'model': secondary_cfg['model']},
        'segments': [
            {
                'segment_id': r['segment_id'],
                'global_start_time': r['global_start_time'],
                'global_end_time': r['global_end_time'],
                'text': r['text'],
            }
            for r in sec_rows
        ],
        'words': [
            {
                'start_ms': round(w[0] * 1000),
                'end_ms': round(w[1] * 1000),
                'text': w[3],
                'punctuation': w[4],
            }
            for w in sec_words
        ],
    }
    if _check_secrets(secrets, json.dumps(payload, ensure_ascii=False)):
        raise CloudError('secret_in_response')
    _write_json_overwrite(out_path, payload)
    return out_path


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
