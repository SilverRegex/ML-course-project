"""Failure and restart checks using only private temporary directories."""
import fcntl
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import common
import watch


class ConsumerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=common.OUT);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.runtime=self.root/'out';self.runtime.mkdir()
        self.up=self.root/'up';self.up.mkdir()

    def test_no_arm_on_early_publication_or_mixed_receipt(self):
        with patch.object(common,'UP',self.up):
            self.assertIsNone(common.binding(1))
            f=self.up/'seed_1';f.mkdir();common.write(f/'result.json',{'partial':True})
            common.write(self.up/'watch_status.json',{'seeds':{'1':{'state':'evaluating'}}})
            self.assertIsNone(common.binding(1))
            common.write(self.up/'watch_status.json',{'seeds':{'1':{'state':'complete','result_sha256':'0'*64}}})
            with self.assertRaisesRegex(ValueError,'hash mismatch'):common.binding(1)
            common.write(self.up/'watch_status.json',{'seeds':{'1':{'state':'complete','result_sha256':common.sha(f/'result.json')}}})
            common.write(f/'result.json',{'seed':2, 'raw_keys':62758,'games':32,'callback_sha256':'wrong'})
            common.write(self.up/'watch_status.json',{'seeds':{'1':{'state':'complete','result_sha256':common.sha(f/'result.json')}}})
            with self.assertRaisesRegex(ValueError,'Unexpected corridor recipe'):common.binding(1)

    def test_interrupted_phase_rebuilds_only_unverified_files(self):
        stage=self.runtime/'.seed_1';stage.mkdir();dest=stage/'fit';dest.mkdir();(dest/'incomplete').touch()
        lock=(self.runtime/'lock').open('a');self.addCleanup(lock.close);fcntl.flock(lock,fcntl.LOCK_EX)
        def fake(cmd, **kw):
            self.assertEqual(kw['pass_fds'],(lock.fileno(),));self.assertFalse(dest.exists());dest.mkdir()
            for n in ('mean_mse.pt','player_energy.pt','fit.json'):(dest/n).write_bytes(b'example output')
        with patch.object(watch,'OUT',self.runtime),patch.object(watch,'source',return_value={'f':'test'}),patch.object(watch,'verify_code'),patch.object(watch.subprocess,'run',side_effect=fake) as child:
            watch.phase(stage,'fit',lock,{'f':'test'},1);watch.phase(stage,'fit',lock,{'f':'test'},1)
            child.assert_called_once();(dest/'mean_mse.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'artifacts changed'):watch.phase(stage,'fit',lock,{'f':'test'},1)

    def test_inherited_lock_excludes_new_owner(self):
        import subprocess
        lock=self.root/'lock'
        with lock.open('a') as owner:
            fcntl.flock(owner,fcntl.LOCK_EX)
            child=subprocess.Popen([sys.executable,'-c','import sys; print("locked",flush=True);sys.stdin.read(1)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,pass_fds=(owner.fileno(),))
            self.assertEqual(child.stdout.readline(),b'locked\n')
        try:
            with lock.open('a') as next_owner:
                with self.assertRaises(BlockingIOError):fcntl.flock(next_owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                child.communicate(input=b'x',timeout=5);fcntl.flock(next_owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        finally:
            if child.poll() is None:child.kill();child.wait()

    def test_separate_absolute_and_direction_decisions(self):
        a={'positive_against_both':True,'meets_absolute_goal':False}
        with self.assertRaises(ValueError):watch.decision({'1':a})
        r=watch.decision({'1':a,'2':dict(positive_against_both=False,meets_absolute_goal=True)})
        self.assertFalse(r['direction_replicated']);self.assertEqual(r['absolute_goal_met_by_seed'],{'1':False,'2':True})

    def test_disk_preflight_accounts_for_output_headroom(self):
        with patch.object(watch,'OUT',self.runtime),patch.object(watch,'HERE',self.up),patch.object(watch,'CAP',100):
            (self.runtime/'sample').write_bytes(b'x'*50)
            self.assertEqual(watch.disk_check(49),50)
            with self.assertRaisesRegex(ValueError,'disk budget'):watch.disk_check(50)


if __name__=='__main__':unittest.main()
