"""Audio window slicing, whole/block/segment dispatch, tail preservation, and word mapping for cloud ASR."""
from __future__ import annotations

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

from modules.official.provider_asr_cloud.client import CloudError


def _ops():
    from modules.official.provider_asr_cloud import operations as _mod
    return _mod


def _cached_span_transcribe(**kwargs):
    return _ops()._cached_span_transcribe(**kwargs)


def _check_secrets(secrets, payload_text):
    return _ops()._check_secrets(secrets, payload_text)


def _invoke_with_retries(*args, **kwargs):
    return _ops()._invoke_with_retries(*args, **kwargs)


def write_json(path, value):
    return _ops().write_json(path, value)


def _write_json_overwrite(path, value):
    return _ops()._write_json_overwrite(path, value)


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

