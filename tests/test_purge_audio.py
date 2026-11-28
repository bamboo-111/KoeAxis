import contextlib
import datetime as dt
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.server import purge_audio as purge


class CliTests(unittest.TestCase):
    def test_no_ttl_does_not_touch_root(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(purge.main(['--root', '/does/not/exist']), 0)

    def test_invalid_ttl(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(purge.main(['--root', '.', '--ttl-hours', 'nan']), 1)

    def test_unsupported_fails_closed(self):
        with patch.object(purge, 'supported', return_value=False), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(purge.main(['--root', '.', '--ttl-hours', '1']), 1)


@unittest.skipUnless(purge.supported(), 'requires POSIX descriptor-relative operations')
class PurgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / 'jobs'
        self.root.mkdir()
        self.now = dt.datetime(2026, 10, 31, tzinfo=dt.timezone.utc)

    def job(self, name, stamp='2026-10-29T00:00:00+00:00', status='completed', stage='fixed-chain'):
        job = self.root / name
        job.mkdir()
        (job / 'progress.json').write_text(json.dumps({'stage': stage, 'status': status, 'updated_at': stamp}), encoding='utf-8')
        (job / 'audio.WAV').write_bytes(b'audio')
        return job

    def run_purge(self, dry=False):
        return purge.purge(str(self.root), 24, dry, self.now, exclusive_tree=True)

    def test_terminal_ttl_and_preservation(self):
        old = self.job('old', status='failed')
        recent = self.job('recent', stamp='2026-10-30T12:00:00+00:00')
        active = self.job('active', status='running')
        naive = self.job('naive', stamp='2026-10-20T00:00:00')
        wrong = self.job('wrong', stage='align')
        (old / 'sub').mkdir()
        (old / 'sub' / 'x.mp4').write_bytes(b'123')
        for suffix in ('srt', 'ass', 'json', 'log', 'npz'):
            (old / ('keep.' + suffix)).write_bytes(b'keep')
        count, size, errors = self.run_purge()
        self.assertEqual((count, size, errors), (2, 8, []))
        self.assertTrue(all((j / 'audio.WAV').exists() for j in (recent, active, naive, wrong)))
        self.assertTrue(all((old / ('keep.' + x)).exists() for x in ('srt', 'ass', 'json', 'log', 'npz')))
        records = [json.loads(x) for x in next(self.root.glob('purge-audio-*.jsonl')).read_text().splitlines()]
        self.assertEqual({x['size'] for x in records}, {3, 5})
        self.assertEqual(self.run_purge(), (0, 0, []))

    def test_links_outside_and_root_symlink(self):
        job = self.job('job')
        outside = self.base / 'outside'
        outside.mkdir()
        (outside / 'victim.wav').write_bytes(b'outside')
        (job / 'linked').symlink_to(outside, target_is_directory=True)
        (job / 'linked.wav').symlink_to(outside / 'victim.wav')
        (self.root / 'joblink').symlink_to(outside, target_is_directory=True)
        link = self.base / 'rootlink'
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(OSError):
            purge.purge(str(link), 24, True, self.now)
        self.assertEqual(self.run_purge(), (1, 5, []))
        self.assertTrue((outside / 'victim.wav').exists())

    def test_dry_run_and_exclusive_guard(self):
        job = self.job('job')
        self.assertEqual(self.run_purge(True), (0, 0, []))
        self.assertTrue((job / 'audio.WAV').exists())
        self.assertEqual(len(list(self.root.glob('purge-audio-*.jsonl'))), 1)
        with self.assertRaises(RuntimeError):
            purge.purge(str(self.root), 24, now=self.now)
        self.assertTrue((job / 'audio.WAV').exists())

    def test_unlink_failure_continues_after_manifest(self):
        job = self.job('job')
        (job / 'other.mp3').write_bytes(b'xx')
        unlink = os.unlink
        def fail_one(name, **kw):
            self.assertTrue(list(self.root.glob('purge-audio-*.jsonl')))
            if name == 'audio.WAV':
                raise PermissionError('injected')
            return unlink(name, **kw)
        with patch.object(purge.os, 'unlink', side_effect=fail_one), patch.object(purge, 'supported', return_value=True):
            count, size, errors = self.run_purge()
        self.assertEqual((count, size, len(errors)), (1, 2, 1))
        self.assertTrue((job / 'audio.WAV').exists())
        self.assertFalse((job / 'other.mp3').exists())

    def test_manifest_failure_prevents_deletion(self):
        job = self.job('job')
        with patch.object(purge.os, 'fsync', side_effect=OSError('injected')):
            with self.assertRaises(OSError):
                self.run_purge()
        self.assertTrue((job / 'audio.WAV').exists())


if __name__ == '__main__':
    unittest.main()
