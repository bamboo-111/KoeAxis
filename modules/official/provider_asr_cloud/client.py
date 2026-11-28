"""Gateway protocols. Transport is injectable; no network is used on import."""
import base64
import json
import time
import uuid
from urllib.parse import quote, urlsplit

BASE = 'https://maas.qianwenaiapi.com'
OSS_HOST = 'dashscope-file-mgr.oss-cn-beijing.aliyuncs.com'
# Only the confirmed OSS result host is permitted, by exact match.
RESULT_HOSTS = frozenset({'dashscope-result-bj.oss-cn-beijing.aliyuncs.com'})


class CloudError(Exception):
    """Typed cloud ASR failure carrying a short machine-readable error code."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def allowed(url, upload=False):
    """Validate allowed gateway/OSS upload URLs before issuing HTTP requests."""
    p = urlsplit(url)
    host = OSS_HOST if upload else 'maas.qianwenaiapi.com'
    if p.scheme != 'https' or p.hostname != host or p.username or p.password or p.port not in (None, 443):
        raise CloudError('unsafe_url')
    if not upload and not p.path.startswith('/api/v1/'):
        raise CloudError('unsafe_url')


def allowed_result(url):
    """Validate allowed OSS result download URLs by exact hostname match."""
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != 'https' or parsed.hostname not in RESULT_HOSTS or
                parsed.username is not None or parsed.password is not None or
                parsed.port not in (None, 443)):
            raise ValueError()
    except (TypeError, ValueError):
        raise CloudError('unsafe_url') from None


class RequestsTransport:
    """Default requests-based HTTP transport with redirects disabled."""

    def request(self, method, url, **kwargs):
        import requests
        return requests.request(method, url, allow_redirects=False, **kwargs)


def call(transport, method, url, *, upload=False, result=False, stats=None, **kwargs):
    """Issue a validated HTTP request and map non-2xx / 429 / network responses."""
    if result:
        if method != 'GET' or upload:
            raise CloudError('unsafe_url')
        allowed_result(url)
    else:
        allowed(url, upload)
    try:
        if stats is not None:
            stats['http_requests'] = stats.get('http_requests', 0) + 1
        response = transport.request(method, url, **kwargs)
        status = response.status_code
        if status == 429:
            raise CloudError('http_429')
        if status < 200 or status >= 300:
            try:
                payload = response.json()
            except Exception:
                payload = None
                try:
                    for line in response.iter_lines(decode_unicode=True):
                        if isinstance(line, bytes):
                            line = line.decode('utf-8')
                        if line and line.startswith('data:'):
                            payload = json.loads(line[5:].strip())
                            break
                except Exception:
                    payload = None
            if isinstance(payload, dict) and (payload.get('code') == 'ASR_RESPONSE_HAVE_NO_WORDS' or
                                              payload.get('message') == 'ASR_RESPONSE_HAVE_NO_WORDS'):
                return None
            raise CloudError('http_error')
        return response
    except CloudError:
        raise
    except Exception:
        raise CloudError('transport_error') from None


def data(response):
    """Decode a JSON object response body or raise CloudError('invalid_response')."""
    try:
        value = response.json()
        if not isinstance(value, dict):
            raise ValueError()
        return value
    except Exception:
        raise CloudError('invalid_response') from None


def flash(transport, key, audio, cfg, stats=None):
    """Invoke synchronous SSE flash ASR protocol."""
    messages = list(cfg['context']) + [{'role': 'user', 'content': [{'type': 'input_audio', 'input_audio': {
        'data': 'data:audio/wav;base64,' + base64.b64encode(audio).decode('ascii')}}]}]
    response = call(transport, 'POST', BASE + '/api/v1/services/aigc/multimodal-generation/generation',
                    headers={'Authorization': 'Bearer ' + key, 'X-DashScope-SSE': 'enable'},
                    json={'model': cfg['model'], 'input': {'messages': messages}, 'parameters': cfg['parameters']},
                    stream=True, timeout=cfg['timeout'], stats=stats)
    if response is None:
        return {'text': '', 'words': [], 'imputed': 'service_no_words_failure'}
    events = []
    try:
        for line in response.iter_lines(decode_unicode=True):
            if isinstance(line, bytes):
                line = line.decode('utf-8')
            if line and line.startswith('data:') and line[5:].strip() != '[DONE]':
                events.append(json.loads(line[5:].strip()))
        if not events:
            raise ValueError()
        final = events[-1]
        if final.get('code') == 'ASR_RESPONSE_HAVE_NO_WORDS':
            return {'text': '', 'words': [], 'imputed': 'service_no_words_failure'}
        out = final.get('output', final)
        sentence = out['sentence']
        if not sentence.get('sentence_end') or not isinstance(sentence.get('words'), list) or not all(w.get('fixed') is True for w in sentence['words']):
            raise ValueError()
        text = out.get('text', sentence.get('text', ''))
        return {'text': text, 'words': sentence['words']}
    except Exception:
        raise CloudError('invalid_response') from None


def filetrans(transport, key, audio, cfg, sleep=time.sleep, stats=None):
    """Invoke async OSS-upload + filetrans polling ASR protocol with GET-only retries in block mode."""
    auth = {'Authorization': 'Bearer ' + key}

    def get(url, **kwargs):
        # Only block mode uses the frozen GET-only retry policy. Never repeat POST.
        limit = cfg.get('get_retry_limit', 0) if cfg.get('mode') == 'block' else 0
        backoff = cfg.get('get_retry_backoff_seconds', [1, 2])
        for attempt in range(limit + 1):
            if stats is not None:
                stats['get_requests'] = stats.get('get_requests', 0) + 1
            try:
                return call(transport, 'GET', url, stats=stats, **kwargs)
            except CloudError as exc:
                if stats is not None:
                    stats['get_failures'] = stats.get('get_failures', 0) + 1
                if exc.code not in ('transport_error', 'http_429') or attempt == limit:
                    raise
                if stats is not None:
                    stats['retries'] += 1
                sleep(backoff[attempt])
        raise CloudError('transport_error')

    policy = get(BASE + '/api/v1/uploads', headers=auth,
                 params={'action': 'getPolicy', 'model': cfg['model']}, timeout=cfg['timeout'])
    try:
        d = data(policy)['data']
        host = d['upload_host']
        allowed(host, upload=True)
        obj = d['upload_dir'].rstrip('/') + '/' + uuid.uuid4().hex + '.wav'
        fields = {'OSSAccessKeyId': d['oss_access_key_id'], 'Signature': d['signature'], 'policy': d['policy'],
                  'key': obj, 'x-oss-object-acl': d['x_oss_object_acl'],
                  'x-oss-forbid-overwrite': d['x_oss_forbid_overwrite'], 'success_action_status': '200'}
    except CloudError:
        raise
    except Exception:
        raise CloudError('invalid_response') from None
    call(transport, 'POST', host, upload=True, data=fields, files={'file': ('audio.wav', audio, 'audio/wav')}, timeout=cfg['timeout'], stats=stats)
    inp = {'file_url': 'oss://' + obj}
    if cfg['context']:
        inp['context'] = cfg['context']
    response = call(transport, 'POST', BASE + '/api/v1/services/audio/asr/transcription',
                    headers={**auth, 'X-DashScope-Async': 'enable', 'X-DashScope-OssResourceResolve': 'enable'},
                    json={'model': cfg['model'], 'input': inp, 'parameters': cfg['parameters']}, timeout=cfg['timeout'], stats=stats)
    try:
        task = data(response)['output']['task_id']
        if not isinstance(task, str) or not task or len(task) > 200:
            raise ValueError()
    except Exception:
        raise CloudError('invalid_response') from None
    for _ in range(cfg['poll_limit']):
        sleep(cfg['poll_interval'])
        response = get(BASE + '/api/v1/tasks/' + quote(task, safe=''), headers=auth, timeout=cfg['timeout'])
        try:
            out = data(response)['output']
            status = out['task_status']
        except Exception:
            raise CloudError('invalid_response') from None
        if status == 'SUCCEEDED':
            break
        if status == 'FAILED' and out.get('code') == 'ASR_RESPONSE_HAVE_NO_WORDS':
            return {'text': '', 'words': [], 'imputed': 'service_no_words_failure'}
        if status in ('FAILED', 'CANCELED'):
            raise CloudError('task_failed')
    else:
        raise CloudError('task_timeout')
    try:
        url = out.get('transcription_url') or out['results'][0]['transcription_url']
    except Exception:
        raise CloudError('invalid_response') from None
    # Result authorization is separate from gateway and upload authorization.
    result = data(get(url, result=True, timeout=cfg['timeout']))
    try:
        transcripts = result['transcripts']
        if not isinstance(transcripts, list):
            raise ValueError()
        text = ''.join(t.get('text', '') for t in transcripts)
        words = [w for t in transcripts for s in t.get('sentences', []) for w in s.get('words', [])]
        return {'text': text, 'words': words}
    except Exception:
        raise CloudError('invalid_response') from None
