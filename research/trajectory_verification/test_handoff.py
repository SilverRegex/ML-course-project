from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from watch import mirror_stage


def test_remote_complete_is_not_local_ready(tmp_path):
    legacy={'stage':'complete','remote':{'status':{'stage':'complete'},'files':{'one':'digest'}}}
    assert mirror_stage(tmp_path,legacy)=='mirroring'
    assert mirror_stage(tmp_path,{'stage':'mirroring'})=='mirroring'
    ready={'stage':'complete','files':{'one':'digest'}}
    with pytest.raises(ValueError,match='sealed'):mirror_stage(tmp_path,ready)
    (tmp_path/'final').mkdir();(tmp_path/'final/hashes.json').write_text('{}')
    assert mirror_stage(tmp_path,legacy)=='mirroring'  # rename happened, local receipt still pending
    assert mirror_stage(tmp_path,ready)=='complete'  # full hash validation follows in verify()


def test_real_failure_is_not_treated_as_transfer(tmp_path):
    with pytest.raises(RuntimeError,match='checksum'):mirror_stage(tmp_path,{'stage':'failed','error':'checksum mismatch'})
    with pytest.raises(ValueError,match='inventory'):mirror_stage(tmp_path,{'stage':'complete'})
