import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from modules.official.provider_asr_cloud.operations import transcribe, configuration
from modules.official.provider_asr_cloud.client import CloudError, OSS_HOST

RESULT_HOST = 'dashscope-result-bj.oss-cn-beijing.aliyuncs.com'


class Response:
    def __init__(self, body=None, status=200, events=None):
        self.body, self.status_code, self.events = body or {}, status, events or []

    def json(self):
        return self.body

    def iter_lines(self, decode_unicode=True):
        return iter('data: ' + json.dumps(e) for e in self.events)


class Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def event(text='hello'):
    return Response(events=[{'output': {'text': text, 'sentence': {'sentence_end': True, 'words': []}}}])


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        with wave.open(str(self.root / 's.wav'), 'wb') as w:
            w.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            w.writeframes(b'\0\0' * 1600)
        self.env = patch.dict(os.environ, {'QIANWEN_API_KEY': 'FAKE_secret_123'})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.rows = [{'segment_id': 's', 'global_start_time': 0, 'global_end_time': 0.1}]

    def run_asr(self, transport, cfg=None, artifact='raw.json', local=None):
        return transcribe(self.rows, self.root, self.root / artifact, self.root / 'cache',
                          cfg or {'protocol': 'flash', 'retry_delay': 0}, transport=transport, local=local, sleep=lambda _: None)

    def test_success_retry_cache_and_secret(self):
        t = Transport([RuntimeError('FAKE_secret_123'), event()])
        report = self.run_asr(t)
        self.assertEqual((report['requests'], report['failures'], report['retries']), (2, 1, 1))
        self.assertEqual(json.loads((self.root / 'raw.json').read_text())[0]['text'], 'hello')
        again = self.run_asr(Transport([]), artifact='second.json')
        self.assertEqual((again['cache_hits'], again['requests']), (1, 0))
        for p in self.root.rglob('*.json'):
            self.assertNotIn('FAKE_secret_123', p.read_text())
        self.assertNotIn('FAKE_secret_123', str(report))
        self.assertAlmostEqual(report['audio_seconds'], 0.1)

    def test_fallback_and_missing_key(self):
        t = Transport([RuntimeError('bad')] * 3)
        report = self.run_asr(t, local=lambda: {'status': 'completed'})
        self.assertEqual(report['fallback']['reason'], 'transport_error')
        self.assertEqual(report['requests'], 3)
        self.assertFalse((self.root / 'raw.json').exists())
        with patch.dict(os.environ, {'QIANWEN_API_KEY': ''}):
            report = self.run_asr(Transport([]), local=lambda: {'status': 'completed'})
        self.assertEqual(report['fallback']['reason'], 'missing_key')

    def test_empty_and_no_words(self):
        self.run_asr(Transport([event('')]))
        self.assertEqual(json.loads((self.root / 'raw.json').read_text())[0]['text'], '')
        # Change parameters to force a cache miss.
        t = Transport([Response({'code': 'ASR_RESPONSE_HAVE_NO_WORDS'}, status=400)])
        report = self.run_asr(t, {'protocol': 'flash', 'parameters': {'language_hints': ['ja']}}, artifact='no.json')
        row = json.loads((self.root / 'no.json').read_text())[0]
        self.assertEqual(report['no_words'], 1)
        self.assertEqual(set(row), {'segment_id', 'audio_path', 'global_start_time', 'global_end_time',
                                    'text', 'language', 'raw_model_output', 'status', 'error'})
        cached = self.run_asr(Transport([]), {'protocol': 'flash', 'parameters': {'language_hints': ['ja']}}, artifact='no-cached.json')
        self.assertEqual((cached['cache_hits'], cached['no_words']), (1, 1))

    def test_filetrans_protocol(self):
        policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                  'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private', 'x_oss_forbid_overwrite': 'true'}
        t = Transport([Response({'data': policy}), Response(), Response({'output': {'task_id': 'task'}}),
                       Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': 'https://' + RESULT_HOST + '/result'}}),
                       Response({'transcripts': [{'text': 'result', 'sentences': []}]})])
        self.run_asr(t, {'protocol': 'filetrans', 'poll_interval': 0, 'context': [{'role': 'user'}]})
        self.assertEqual(json.loads((self.root / 'raw.json').read_text())[0]['text'], 'result')
        self.assertEqual(len(t.calls), 5)
        self.assertEqual(t.calls[2][2]['json']['input']['context'], [{'role': 'user'}])
        self.assertNotIn('Authorization', t.calls[4][2].get('headers', {}))

    def test_unsafe_and_secret_response_fail_closed(self):
        t = Transport([Response({'data': {'upload_host': 'https://evil.invalid'}})])
        with self.assertRaisesRegex(CloudError, 'unsafe_url'):
            self.run_asr(t, {'protocol': 'filetrans'}, local=lambda: self.fail('fallback'))
        with self.assertRaisesRegex(CloudError, 'secret_in_response'):
            self.run_asr(Transport([event('FAKE_secret_123')]))
        self.assertFalse((self.root / 'raw.json').exists())

    def test_manifest_audio_path_and_escape(self):
        audio_dir = self.root / 'audio' / 'segments'
        audio_dir.mkdir(parents=True)
        segment_audio = audio_dir / 'different-name.wav'
        segment_audio.write_bytes((self.root / 's.wav').read_bytes())
        self.rows[0]['audio_path'] = str(segment_audio)
        self.run_asr(Transport([event()]))
        row = json.loads((self.root / 'raw.json').read_text(encoding='utf-8'))[0]
        self.assertEqual(row['audio_path'], str(segment_audio.resolve()))
        self.rows[0]['audio_path'] = str(self.root.parent / 'outside.wav')
        with self.assertRaisesRegex(CloudError, 'invalid_segments'):
            self.run_asr(Transport([]), artifact='escape.json')

    def test_reject_unexpected_cache_fields(self):
        self.run_asr(Transport([event()]))
        cache = next((self.root / 'cache').glob('*.json'))
        cache.write_text(json.dumps({'text': 'hello', 'token': 'unexpected'}), encoding='utf-8')
        with self.assertRaisesRegex(CloudError, 'invalid_cache'):
            self.run_asr(Transport([]), artifact='other.json')

    def test_defaults_and_binding(self):
        self.assertEqual(configuration()['backend'], 'cloud')
        self.assertEqual(configuration()['protocol'], 'filetrans')


class ResultURLTests(unittest.TestCase):
    def setUp(self):
        from modules.official.provider_asr_cloud import client
        self.client = client
        self.policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                       'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private',
                       'x_oss_forbid_overwrite': 'true'}
        self.cfg = {'mode': 'block', 'model': 'test', 'context': [], 'parameters': {}, 'timeout': 30,
                    'get_retry_limit': 0, 'poll_limit': 1, 'poll_interval': 0}

    def transport_for(self, url):
        return Transport([Response({'data': self.policy}), Response(), Response({'output': {'task_id': 'task'}}),
                          Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': url}}),
                          Response({'transcripts': [{'text': 'result', 'sentences': []}]})])

    def test_confirmed_result_host_only(self):
        self.assertEqual(self.client.RESULT_HOSTS, frozenset({RESULT_HOST}))
        for url in ('https://' + OSS_HOST + '/result', 'http://' + RESULT_HOST,
                    'https://user@' + RESULT_HOST, 'https://' + RESULT_HOST + ':444',
                    'https://' + RESULT_HOST + '.evil.invalid', 'https://sub.' + RESULT_HOST):
            transport = self.transport_for(url)
            with self.assertRaisesRegex(CloudError, 'unsafe_url'):
                self.client.filetrans(transport, 'FAKE_secret_123', b'fake-audio', self.cfg, sleep=lambda _: None)
            self.assertEqual(len(transport.calls), 4)

    def test_result_permission_does_not_allow_post(self):
        transport = Transport([])
        with patch.object(self.client, 'RESULT_HOSTS', frozenset({'result.example.invalid'})):
            with self.assertRaisesRegex(CloudError, 'unsafe_url'):
                self.client.call(transport, 'POST', 'https://result.example.invalid/a?sig=fake', result=True)
        self.assertEqual(transport.calls, [])


    def test_signed_result_get_and_no_authorization(self):
        url = 'https://result.example.invalid/result?sig=synthetic_signature'
        transport = self.transport_for(url)
        with patch.object(self.client, 'RESULT_HOSTS', frozenset({'result.example.invalid'}), create=True):
            result = self.client.filetrans(transport, 'FAKE_secret_123', b'fake-audio', self.cfg, sleep=lambda _: None)
        self.assertEqual(result['text'], 'result')
        self.assertEqual(len(transport.calls), 5)
        method, requested_url, kwargs = transport.calls[-1]
        self.assertEqual((method, requested_url), ('GET', url))
        self.assertNotIn('Authorization', kwargs.get('headers', {}))

    def test_untrusted_result_urls_fail_before_request(self):
        urls = ['https://other.example.invalid/result?sig=fake',
                'http://result.example.invalid/result?sig=fake',
                'https://user@result.example.invalid/result?sig=fake',
                'https://result.example.invalid:444/result?sig=fake',
                'https://result.example.invalid.evil.invalid/result?sig=fake',
                'https://sub.result.example.invalid/result?sig=fake']
        with patch.object(self.client, 'RESULT_HOSTS', frozenset({'result.example.invalid'}), create=True):
            for url in urls:
                with self.subTest(url=url):
                    transport = self.transport_for(url)
                    with self.assertRaisesRegex(CloudError, 'unsafe_url'):
                        self.client.filetrans(transport, 'FAKE_secret_123', b'fake-audio', self.cfg, sleep=lambda _: None)
                    self.assertEqual(len(transport.calls), 4)
                    self.assertNotIn(url, [call[1] for call in transport.calls])

    def test_upload_host_restrictions_remain_independent(self):
        for url in ('https://result.example.invalid', 'http://' + OSS_HOST,
                    'https://user@' + OSS_HOST, 'https://' + OSS_HOST + ':444',
                    'https://' + OSS_HOST + '.evil.invalid'):
            with self.subTest(url=url):
                transport = Transport([Response({'data': {**self.policy, 'upload_host': url}})])
                with patch.object(self.client, 'RESULT_HOSTS', frozenset({'result.example.invalid'}), create=True):
                    with self.assertRaisesRegex(CloudError, 'unsafe_url'):
                        self.client.filetrans(transport, 'FAKE_secret_123', b'fake-audio', self.cfg, sleep=lambda _: None)
                self.assertEqual(len(transport.calls), 1)


class BlockTransportTests(unittest.TestCase):
    def setUp(self):
        self.policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                       'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private', 'x_oss_forbid_overwrite': 'true'}
        self.cfg = {'mode': 'block', 'model': 'test', 'context': [], 'parameters': {}, 'timeout': 30,
                    'get_retry_limit': 2, 'get_retry_backoff_seconds': [1, 2], 'poll_limit': 1, 'poll_interval': 0}

    def test_get_429_network_retry_and_post_once(self):
        from modules.official.provider_asr_cloud.client import filetrans
        responses = [Response(status=429), RuntimeError('synthetic network error'), Response({'data': self.policy}),
                     Response(), Response({'output': {'task_id': 'task'}}),
                     Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': 'https://' + RESULT_HOST + '/result'}}),
                     Response({'transcripts': []})]
        transport = Transport(responses); waits = []
        self.assertEqual(filetrans(transport, 'fake', b'audio', self.cfg, sleep=waits.append)['text'], '')
        self.assertEqual(waits, [1, 2, 0])
        self.assertEqual([x[0] for x in transport.calls], ['GET', 'GET', 'GET', 'POST', 'POST', 'GET', 'GET'])

    def test_post_is_never_retried_and_other_http_is_not_retried(self):
        from modules.official.provider_asr_cloud.client import filetrans
        transport = Transport([Response({'data': self.policy}), Response(status=429)])
        with self.assertRaisesRegex(CloudError, 'http_429'):
            filetrans(transport, 'fake', b'audio', self.cfg, sleep=lambda _: None)
        self.assertEqual([x[0] for x in transport.calls], ['GET', 'POST'])
        transport = Transport([Response(status=500)])
        with self.assertRaisesRegex(CloudError, 'http_error'):
            filetrans(transport, 'fake', b'audio', self.cfg, sleep=lambda _: None)
        self.assertEqual(len(transport.calls), 1)


class BlockMappingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.segments_dir = self.root / 'segments'; self.segments_dir.mkdir()
        with wave.open(str(self.root / 'audio.wav'), 'wb') as wav:
            wav.setparams((1, 2, 10, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\0\0' * 7110)
        self.env = patch.dict(os.environ, {'QIANWEN_API_KEY': 'FAKE_secret_123'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.config = {'mode': 'block', 'protocol': 'filetrans', 'timeout': 30,
                       'get_retry_limit': 2, 'get_retry_backoff_seconds': [1, 2],
                       'poll_interval': 0, 'poll_limit': 1}
        self.policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                       'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private', 'x_oss_forbid_overwrite': 'true'}

    def responses(self, words):
        return [Response({'data': self.policy}), Response(), Response({'output': {'task_id': 'task'}}),
                Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': 'https://' + RESULT_HOST + '/result'}}),
                Response({'transcripts': [{'text': 'text', 'sentences': [{'words': words}]}]})]

    def run_block(self, rows, responses, name='raw.json', local=None):
        transport = Transport(responses); waits = []
        report = transcribe(rows, self.segments_dir, self.root / name, self.root / 'cache', self.config,
                            transport=transport, local=local, sleep=waits.append)
        return report, transport, waits

    def test_millisecond_rounded_eof(self):
        frames, rate = 1610908, 16000
        with wave.open(str(self.root / 'audio.wav'), 'wb') as wav:
            wav.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            wav.writeframes(bytes(2 * frames))
        row = {'segment_id': 'tail', 'global_start_time': 0, 'global_end_time': 100.682}
        report, _, _ = self.run_block([row], self.responses([]))
        self.assertEqual(report['audio_seconds'], frames / rate)
        row['global_end_time'] = 100.683
        with self.assertRaisesRegex(CloudError, 'audio_unavailable'):
            self.run_block([row], [], name='invalid.json')

    def test_group_gaps_overlap_no_words_and_cache(self):
        rows = [{'segment_id': 'a', 'global_start_time': 0, 'global_end_time': 101, 'logical_start_time': 0, 'logical_end_time': 100},
                {'segment_id': 'b', 'global_start_time': 99, 'global_end_time': 200, 'logical_start_time': 100.1, 'logical_end_time': 199.9},
                {'segment_id': 'c', 'global_start_time': 200, 'global_end_time': 299},
                {'segment_id': 'd', 'global_start_time': 300, 'global_end_time': 350},
                {'segment_id': 'e', 'global_start_time': 700, 'global_end_time': 710}]
        word = {'begin_time': 99500, 'end_time': 99500, 'text': 'hello', 'punctuation': '!'}
        no_words = self.responses([])[:3] + [Response({'output': {'task_status': 'FAILED', 'code': 'ASR_RESPONSE_HAVE_NO_WORDS'}})]
        report, transport, _ = self.run_block(rows, self.responses([word]) + no_words + self.responses([{'begin_time': 0, 'end_time': 0, 'text': 'end'}]))
        result = json.loads((self.root / 'raw.json').read_text(encoding='utf-8'))
        self.assertEqual([x['text'] for x in result], ['hello!', 'hello!', '', '', 'end'])
        self.assertEqual((report['requests'], report['no_words'], report['failures']), (3, 1, 1))
        self.assertEqual(result[3]['error'], 'service_no_words_failure')
        post_audio = [x[2]['files']['file'][1] for x in transport.calls if x[0] == 'POST' and 'files' in x[2]]
        import io
        with wave.open(io.BytesIO(post_audio[0]), 'rb') as wav:
            self.assertEqual(wav.getnframes() / wav.getframerate(), 299)
        second, _, _ = self.run_block(rows, [], name='again.json')
        self.assertEqual((second['requests'], second['cache_hits']), (0, 3))
        for path in self.root.rglob('*.json'):
            self.assertNotIn('FAKE_secret_123', path.read_text(encoding='utf-8'))

    def test_oversize_and_retry_exhausted_fallback(self):
        row = [{'segment_id': 'long', 'global_start_time': 0, 'global_end_time': 301}]
        with self.assertRaisesRegex(CloudError, 'block_too_long'):
            self.run_block(row, [])
        row = [{'segment_id': 's', 'global_start_time': 0, 'global_end_time': 1}]
        report, transport, waits = self.run_block(row, [Response(status=429)] * 3, local=lambda: {'status': 'completed'})
        self.assertEqual((report['backend'], report['fallback']['reason'], waits), ('local', 'http_429', [1, 2]))
        self.assertEqual((report['retries'], report['get_requests'], report['get_failures']), (2, 3, 3))
        self.assertEqual([x[0] for x in transport.calls], ['GET', 'GET', 'GET'])
        continuous = [{'segment_id': 's1', 'global_start_time': 0, 'global_end_time': 150},
                      {'segment_id': 's2', 'global_start_time': 150, 'global_end_time': 301}]
        done, transport, _ = self.run_block(continuous, self.responses([]) + self.responses([]), name='continuous.json')
        self.assertEqual((done['backend'], done['fallback'], done['requests'], len(transport.calls)), ('cloud', None, 2, 10))

    def test_149_contiguous_segments_make_six_bounded_blocks(self):
        import io
        import struct
        frames = b''.join(struct.pack('<I', i) for i in range(16100))
        with wave.open(str(self.root / 'audio.wav'), 'wb') as wav:
            wav.setparams((1, 4, 10, 0, 'NONE', 'not compressed'))
            wav.writeframes(frames)
        rows = []
        for i in range(149):
            start, end = round(i * 16100 / 149) / 10, round((i + 1) * 16100 / 149) / 10
            rows.append({'segment_id': 's%03d' % i, 'global_start_time': max(0, start - 0.3),
                         'global_end_time': min(1610, end + 0.3),
                         'logical_start_time': start, 'logical_end_time': end})
        word = {'begin_time': 100, 'end_time': 100, 'text': 'x', 'punctuation': ''}
        report, transport, _ = self.run_block(rows, self.responses([word]) * 6)
        self.assertEqual((report['backend'], report['fallback'], report['requests'], report['count']), ('cloud', None, 6, 149))
        uploads = [call[2]['files']['file'][1] for call in transport.calls if call[0] == 'POST' and 'files' in call[2]]
        boundaries = []
        for audio in uploads:
            with wave.open(io.BytesIO(audio), 'rb') as wav:
                n = wav.getnframes(); self.assertLessEqual(n, 3000)
                data = wav.readframes(n)
                first = struct.unpack('<I', data[:4])[0]
                last = struct.unpack('<I', data[-4:])[0] + 1
                boundaries.append((first, last))
        self.assertEqual(len(boundaries), 6)
        self.assertEqual(boundaries[0][0], 0)
        self.assertEqual(boundaries[-1][1], 16100)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(boundaries, boundaries[1:])), boundaries)

    def test_block_mapping_trims_severed_subwords_at_overlap_boundaries(self):
        from modules.official.provider_asr_cloud.operations import _mapped_rows
        segments = [
            {'segment_id': 's1', 'global_start_time': 0.638, 'global_end_time': 8.158},
            {'segment_id': 's2', 'global_start_time': 7.558, 'global_end_time': 16.453},
            {'segment_id': 's5', 'global_start_time': 38.769, 'global_end_time': 48.718},
            {'segment_id': 's6', 'global_start_time': 48.118, 'global_end_time': 60.892},
            {'segment_id': 's7', 'global_start_time': 60.293, 'global_end_time': 65.889},
        ]
        all_words = [
            (6.78, 7.06, 6.918, '適', ''),
            (7.06, 7.26, 7.158, '当', ''),
            (7.26, 8.06, 7.658, 'に', '。'),
            (8.30, 8.78, 8.538, 'あ', '、'),
            (45.22, 45.50, 45.278, 'バイ', ''),
            (45.50, 46.40, 45.938, 'バイ', '。'),
            (46.46, 46.74, 46.598, 'バイ', ''),
            (46.74, 48.06, 47.398, 'バイ', '。'),
            (48.22, 48.50, 48.358, 'バイ', ''),
            (48.50, 49.42, 48.958, 'バイ', '。'),
            (49.42, 49.66, 49.538, 'バイ', ''),
            (49.66, 49.82, 49.738, 'バイ', ''),
            (49.82, 50.38, 50.098, 'してます', '。'),
            (59.05, 59.65, 59.348, 'はい', '、'),
            (59.65, 59.77, 59.708, '行', ''),
            (59.77, 60.45, 60.108, 'け', '。'),
            (60.45, 60.57, 60.508, '行', ''),
            (60.57, 61.45, 61.008, 'け', '。'),
            (61.45, 62.61, 62.028, 'ゴー', '。'),
        ]
        rows = _mapped_rows(segments, self.segments_dir, all_words, [], '')
        self.assertEqual(rows[0]['text'], '適当に。')
        self.assertEqual(rows[1]['text'], 'あ、')
        self.assertEqual(rows[2]['text'], 'バイバイ。バイバイ。')
        self.assertEqual(rows[3]['text'], 'バイバイ。バイバイしてます。はい、行け。')
        self.assertEqual(rows[4]['text'], '行け。ゴー。')


class HostCloudTests(unittest.TestCase):
    def invoke_stage(self, responses, *, key='FAKE_secret_123', config=None, copies=1, missing_audio=False, expect_failure=False):
        import importlib
        import shutil
        import sys
        import uuid
        import requests
        from host.contracts import identity, ref
        from host.runtime import Host
        from modules.official.stage_transcribe import transcribe_runner
        project = Path(__file__).resolve().parents[1]
        iso_site = str(project / 'module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages')
        if iso_site in sys.path:
            sys.path.remove(iso_site)
        sys.path.insert(0, iso_site)
        for mod_name in list(sys.modules):
            if mod_name == 'json_repair' or mod_name.startswith('json_repair.'):
                sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()
        output = 'runs/experiments/CLOUD-ASR-TEST-' + uuid.uuid4().hex
        registration = json.loads((project / 'module-registry/real_chain_runner/plan-entry-312.json').read_text(encoding='utf-8'))
        host = Host(project, output, registration)
        self.addCleanup(host.end_runs)
        self.addCleanup(shutil.rmtree, project / output, True)
        records = [r for r in host.catalog['implementations'] if r['module_id'] in ('provider.asr.cloud', 'stage.transcribe')]
        ver = host.interface_version
        target = ref('stage.transcribe', 'run_bound', ver)
        host.install_binding(
            {'binding_id': 'cloud-asr-test', 'implementations': [identity(r) for r in records], 'root_operations': [target]},
            records,
        )
        run_id = 'cloud-asr-run-' + uuid.uuid4().hex
        host.new_task(run_id, 'cloud-asr-test')
        work = project / output / 'work'
        segments_dir = work / 'segments'
        segments_dir.mkdir(parents=True)
        segments = []
        for index in range(copies):
            audio = segments_dir / ('s%d.wav' % index)
            with wave.open(str(audio), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(b'\0\0' * 1600)
            segments.append({'segment_id': 's%d' % index, 'audio_path': str(audio),
                             'global_start_time': 0.0, 'global_end_time': 0.1})
        (work / 'segments.json').write_text(json.dumps(segments), encoding='utf-8')
        shutil.copyfile(segments_dir / 's0.wav', work / 'audio.wav')
        model = work / 'model'; model.mkdir()
        if missing_audio:
            (segments_dir / 's0.wav').unlink()
        cache = work / 'model-cache'; cache.mkdir()
        def run_local(w, _m, _c, _opts):
            rows = [{**s, 'text': 'local', 'language': 'Japanese', 'raw_model_output': None,
                     'status': 'completed', 'error': None} for s in segments]
            (Path(w) / 'transcript_segments.json').write_text(json.dumps(rows), encoding='utf-8')
            return 0
        transport = Transport(responses)
        options = {'protocol': 'flash', 'retry_delay': 0, 'poll_interval': 0, **(config or {})}
        with (
            patch.dict(os.environ, {'QIANWEN_API_KEY': key, 'KOEAXIS_STAGE_ISOLATION': '0'}),
            patch.object(requests, 'request', side_effect=transport.request),
            patch.object(transcribe_runner, 'run_transcribe_command', side_effect=run_local),
        ):
            result = host.invoke(host.envelope({'run_id': run_id, 'binding_id': 'cloud-asr-test'}, target,
                {'config': {'work': str(work), 'model': str(model), 'model_cache': str(cache), 'cloud_asr': options}}))
        self.assertNotIn('FAKE_secret_123', json.dumps(result))
        self.assertNotIn('FAKE_secret_123', json.dumps(host.trace))
        for path in work.rglob('*.json'):
            self.assertNotIn('FAKE_secret_123', path.read_text(encoding='utf-8'))
        if expect_failure:
            usage_path = work / 'cloud-asr-usage.json'
            self.assertTrue(usage_path.exists(), result)
            return result, json.loads(usage_path.read_text(encoding='utf-8')), transport
        self.assertEqual(result['outcome'], 'returned', result)
        report = result['returned']['report']
        rows = json.loads((work / 'transcript_segments.raw.json').read_text(encoding='utf-8'))
        return report, rows, transport

    def test_host_untrusted_result_records_failure(self):
        policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                  'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private', 'x_oss_forbid_overwrite': 'true'}
        url = 'https://result.example.invalid/result?sig=synthetic_signature'
        responses = [Response({'data': policy}), Response(), Response({'output': {'task_id': 'task'}}),
                     Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': url}})]
        result, usage, transport = self.invoke_stage(responses, config={'mode': 'block', 'protocol': 'filetrans'},
                                                     expect_failure=True)
        self.assertNotEqual(result['outcome'], 'returned')
        self.assertEqual(result['raised']['category'], 'MediaStageFailed')
        self.assertIn('unsafe_url', result['raised']['message'])
        self.assertEqual(usage['http_requests'], 4)
        self.assertNotIn('synthetic_signature', json.dumps(usage))
        self.assertEqual((usage['status'], usage['error_code'], usage['requests'], usage['failed_block_index']),
                         ('failed', 'unsafe_url', 1, 0))
        self.assertEqual(len(transport.calls), 4)
        self.assertNotIn(url, [call[1] for call in transport.calls])


    def test_host_flash_success_retry_cache_empty_no_words(self):
        report, rows, calls = self.invoke_stage([RuntimeError('FAKE_secret_123'), event('hello')], copies=2)
        self.assertEqual((report['requests'], report['failures'], report['retries'], report['cache_hits']), (2, 1, 1, 1))
        self.assertEqual([r['text'] for r in rows], ['hello', 'hello'])
        report, rows, _ = self.invoke_stage([event('')])
        self.assertEqual(rows[0]['text'], '')
        report, rows, _ = self.invoke_stage([Response({'code': 'ASR_RESPONSE_HAVE_NO_WORDS'}, status=400)])
        self.assertEqual((report['no_words'], rows[0]['text']), (1, ''))

    def test_host_fallback_and_explicit_local(self):
        report, rows, _ = self.invoke_stage([RuntimeError('bad')] * 3)
        self.assertEqual((report['backend'], report['fallback']['reason'], rows[0]['text']), ('local', 'transport_error', 'local'))
        report, rows, _ = self.invoke_stage([], key='')
        self.assertEqual((report['fallback']['reason'], rows[0]['text']), ('missing_key', 'local'))
        report, rows, calls = self.invoke_stage([], config={'backend': 'local'})
        self.assertEqual((rows[0]['text'], len(calls.calls)), ('local', 0))
        report, rows, _ = self.invoke_stage([], missing_audio=True)
        self.assertEqual((report['fallback']['reason'], rows[0]['text']), ('audio_unavailable', 'local'))

    def test_host_filetrans(self):
        policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                  'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private', 'x_oss_forbid_overwrite': 'true'}
        responses = [Response({'data': policy}), Response(), Response({'output': {'task_id': 'task'}}),
                     Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': 'https://' + RESULT_HOST + '/result'}}),
                     Response({'transcripts': [{'text': 'file', 'sentences': []}]})]
        report, rows, calls = self.invoke_stage(responses, config={'protocol': 'filetrans'})
        self.assertEqual((report['backend'], rows[0]['text'], len(calls.calls)), ('cloud', 'file', 5))

    def test_host_actual_no_words_shapes(self):
        class EventStreamError(Response):
            def json(self):
                raise ValueError('not json')
        report, rows, _ = self.invoke_stage([EventStreamError(status=400, events=[
            {'code': 'CLIENT_ERROR', 'message': 'ASR_RESPONSE_HAVE_NO_WORDS'}])])
        self.assertEqual((report['no_words'], rows[0]['text'], report['requests']), (1, '', 1))
        policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                  'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private', 'x_oss_forbid_overwrite': 'true'}
        responses = [Response({'data': policy}), Response(), Response({'output': {'task_id': 'task'}}),
                     Response({'output': {'task_status': 'FAILED', 'code': 'ASR_RESPONSE_HAVE_NO_WORDS'}})]
        report, rows, calls = self.invoke_stage(responses, config={'protocol': 'filetrans'})
        self.assertEqual((report['no_words'], rows[0]['text'], len(calls.calls)), (1, '', 4))


    def test_host_block_filetrans(self):
        policy = {'upload_host': 'https://' + OSS_HOST, 'upload_dir': 'tmp', 'oss_access_key_id': 'id',
                  'signature': 'sig', 'policy': 'policy', 'x_oss_object_acl': 'private', 'x_oss_forbid_overwrite': 'true'}
        word = {'begin_time': 50, 'end_time': 50, 'text': 'block', 'punctuation': '!'}
        responses = [Response({'data': policy}), Response(), Response({'output': {'task_id': 'task'}}),
                     Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': 'https://' + RESULT_HOST + '/result'}}),
                     Response({'transcripts': [{'text': 'block!', 'sentences': [{'words': [word]}]}]})]
        report, rows, calls = self.invoke_stage(responses, config={'mode': 'block', 'protocol': 'filetrans'})
        self.assertEqual((report['backend'], report['requests'], rows[0]['text']), ('cloud', 1, 'block!'))
        self.assertEqual(len(calls.calls), 5)


class ElevenLabsAndDualAsrTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.segments_dir = self.root / 'segments'
        self.segments_dir.mkdir(parents=True)
        with wave.open(str(self.root / 'audio.wav'), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\0\0' * 32000)  # 2.0s
        self.rows = [
            {'segment_id': 's0', 'global_start_time': 0.0, 'global_end_time': 1.0},
            {'segment_id': 's1', 'global_start_time': 1.0, 'global_end_time': 2.0},
        ]
        self.policy = {
            'upload_host': 'https://' + OSS_HOST,
            'upload_dir': 'tmp',
            'oss_access_key_id': 'id',
            'signature': 'sig',
            'policy': 'policy',
            'x_oss_object_acl': 'private',
            'x_oss_forbid_overwrite': 'true',
        }

    def _fake_el_factory(self, words=None, text='理名と夕莉です。', error=None, calls=None):
        from types import SimpleNamespace

        def factory(api_key):
            def convert(**kwargs):
                if calls is not None:
                    calls.append((api_key, kwargs))
                if error is not None:
                    raise error
                return SimpleNamespace(text=text, words=words if words is not None else [])

            return SimpleNamespace(speech_to_text=SimpleNamespace(convert=convert))

        return factory

    def _qwen_block_responses(self, words):
        return [
            Response({'data': self.policy}),
            Response(),
            Response({'output': {'task_id': 'task'}}),
            Response({'output': {'task_status': 'SUCCEEDED', 'transcription_url': 'https://' + RESULT_HOST + '/result'}}),
            Response({'transcripts': [{'text': ''.join(w['text'] for w in words), 'sentences': [{'words': words}]}]}),
        ]

    def test_elevenlabs_whole_mode_mapping_cache_and_secret(self):
        from modules.official.provider_asr_cloud.client import resolve_elevenlabs_api_key

        env_file = self.root / '.env'
        env_file.write_text('ELEVENLABS_API_KEY="EL_ENV_FILE_SECRET"\n', encoding='utf-8')
        with patch.dict(os.environ, {'ELEVENLABS_API_KEY': ''}):
            self.assertEqual(resolve_elevenlabs_api_key(None, env_path=env_file), 'EL_ENV_FILE_SECRET')
        with patch.dict(os.environ, {'ELEVENLABS_API_KEY': 'EL_PROC_SECRET'}):
            self.assertEqual(resolve_elevenlabs_api_key(None, env_path=env_file), 'EL_PROC_SECRET')

        from types import SimpleNamespace
        el_words = [
            SimpleNamespace(text='理名', start=0.2, end=0.5, type='word'),
            SimpleNamespace(text=' ', start=0.5, end=0.6, type='spacing'),
            SimpleNamespace(text='[laughter]', start=0.6, end=0.8, type='audio_event'),
            SimpleNamespace(text='夕莉', start=1.2, end=1.6, type='word'),
            SimpleNamespace(text='。', start=1.6, end=1.6, type='word'),
        ]
        seen = []
        cfg = {'protocol': 'elevenlabs', 'mode': 'whole', 'keyterms': ['トゲラジ', '理名'], 'retry_delay': 0}
        report = transcribe(
            self.rows,
            self.segments_dir,
            self.root / 'raw.json',
            self.root / 'cache',
            cfg,
            api_key='EL_SECRET_999',
            client_factory=self._fake_el_factory(words=el_words, calls=seen),
            sleep=lambda _: None,
        )
        self.assertEqual((report['status'], report['protocol'], report['requests']), ('completed', 'elevenlabs', 1))
        self.assertEqual(seen[0][1]['keyterms'], ['トゲラジ', '理名'])
        out_rows = json.loads((self.root / 'raw.json').read_text(encoding='utf-8'))
        self.assertEqual([r['text'] for r in out_rows], ['理名', '夕莉。'])
        again = transcribe(
            self.rows,
            self.segments_dir,
            self.root / 'raw2.json',
            self.root / 'cache',
            cfg,
            api_key='EL_SECRET_999',
            client_factory=self._fake_el_factory(error=RuntimeError('should use cache')),
            sleep=lambda _: None,
        )
        self.assertEqual((again['cache_hits'], again['requests']), (1, 0))
        for p in self.root.rglob('*.json'):
            self.assertNotIn('EL_SECRET_999', p.read_text(encoding='utf-8'))
        self.assertNotIn('EL_SECRET_999', str(report))

    def test_dual_asr_secondary_artifact_and_graceful_degradation(self):
        from types import SimpleNamespace

        el_words = [
            SimpleNamespace(text='理名ちゃん', start=0.1, end=0.6, type='word'),
            SimpleNamespace(text='猫', start=1.1, end=1.5, type='word'),
        ]
        qw_words = [
            {'begin_time': 100, 'end_time': 600, 'text': 'りなちょ', 'punctuation': ''},
            {'begin_time': 1100, 'end_time': 1500, 'text': 'デコ', 'punctuation': '。'},
        ]
        cfg = {
            'protocol': 'elevenlabs',
            'mode': 'whole',
            'retries': 0,
            'secondary': {
                'protocol': 'filetrans',
                'mode': 'block',
                'fallback': 'none',
                'poll_interval': 0,
                'get_retry_limit': 0,
            },
        }
        report = transcribe(
            self.rows,
            self.segments_dir,
            self.root / 'dual_raw.json',
            self.root / 'cache',
            cfg,
            api_key='EL_KEY_1',
            secondary_api_key='QW_KEY_2',
            transport=Transport(self._qwen_block_responses(qw_words)),
            client_factory=self._fake_el_factory(words=el_words),
            sleep=lambda _: None,
        )
        self.assertEqual(report['secondary_report']['status'], 'completed')
        self.assertEqual(report['secondary_report']['word_count'], 2)
        sec_path = self.root / 'asr_secondary_words.json'
        self.assertTrue(sec_path.is_file())
        sec_data = json.loads(sec_path.read_text(encoding='utf-8'))
        self.assertEqual(sec_data['schema'], 'dual-asr-secondary-v1')
        self.assertEqual([s['text'] for s in sec_data['segments']], ['りなちょ', 'デコ。'])

        # Secondary failure should NOT fail primary transcription
        rep_sec_fail = transcribe(
            self.rows,
            self.segments_dir,
            self.root / 'dual_sec_fail.json',
            self.root / 'cache_sf',
            cfg,
            api_key='EL_KEY_1',
            secondary_api_key='',
            transport=Transport([]),
            client_factory=self._fake_el_factory(words=el_words),
            sleep=lambda _: None,
        )
        self.assertEqual(rep_sec_fail['status'], 'completed')
        self.assertEqual(rep_sec_fail['secondary_report']['status'], 'failed')
        self.assertEqual(rep_sec_fail['secondary_report']['error_code'], 'missing_key')

        # Primary failure degrades cleanly to secondary cloud ASR
        rep_pri_fail = transcribe(
            self.rows,
            self.segments_dir,
            self.root / 'dual_pri_fail.json',
            self.root / 'cache_pf',
            cfg,
            api_key='EL_KEY_1',
            secondary_api_key='QW_KEY_2',
            transport=Transport(self._qwen_block_responses(qw_words)),
            client_factory=self._fake_el_factory(error=RuntimeError('429 rate limit')),
            local=lambda: self.fail('should degrade to secondary before local'),
            sleep=lambda _: None,
        )
        self.assertEqual(rep_pri_fail['status'], 'completed')
        self.assertEqual(rep_pri_fail['fallback']['from'], 'elevenlabs')
        self.assertEqual(rep_pri_fail['fallback']['to'], 'filetrans')
        degraded_rows = json.loads((self.root / 'dual_pri_fail.json').read_text(encoding='utf-8'))
        self.assertEqual([r['text'] for r in degraded_rows], ['りなちょ', 'デコ。'])

        # Secondary success clears failed_block_index and runs concurrently with primary
        self.assertIsNone(report['secondary_report']['failed_block_index'])

    def test_dual_asr_runs_primary_and_secondary_concurrently(self):
        import threading
        from modules.official.provider_asr_cloud.operations import transcribe

        entered = threading.Barrier(2, timeout=2.0)
        el_words = [
            {'text': 'りなちょ', 'start': 0.1, 'end': 0.6, 'type': 'word'},
            {'text': '猫だよ。', 'start': 1.1, 'end': 1.5, 'type': 'word'},
        ]
        qw_words = [
            {'begin_time': 100, 'end_time': 600, 'text': 'りなちょ', 'punctuation': ''},
            {'begin_time': 1100, 'end_time': 1500, 'text': 'デコ', 'punctuation': '。'},
        ]
        base_factory = self._fake_el_factory(words=el_words)

        class _BarrierClientFactory:
            def __init__(self):
                self._inner = base_factory

            def __call__(self, *args, **kwargs):
                entered.wait()
                return self._inner(*args, **kwargs)

        class _BarrierTransport(Transport):
            def request(self, *args, **kwargs):
                if len(self.calls) == 0:
                    entered.wait()
                return super().request(*args, **kwargs)

        cfg = {
            'protocol': 'elevenlabs',
            'mode': 'whole',
            'retries': 0,
            'secondary': {
                'protocol': 'filetrans',
                'mode': 'block',
                'fallback': 'none',
                'poll_interval': 0,
                'get_retry_limit': 0,
            },
        }
        report = transcribe(
            self.rows,
            self.segments_dir,
            self.root / 'dual_conc.json',
            self.root / 'cache_conc',
            cfg,
            api_key='EL_KEY_1',
            secondary_api_key='QW_KEY_2',
            transport=_BarrierTransport(self._qwen_block_responses(qw_words)),
            client_factory=_BarrierClientFactory(),
            sleep=lambda _: None,
        )
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(report['secondary_report']['status'], 'completed')
        self.assertIsNone(report['secondary_report']['failed_block_index'])


if __name__ == '__main__':
    unittest.main()
