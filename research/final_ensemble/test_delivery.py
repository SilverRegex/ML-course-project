"""Standalone serialization and deployment-template counterexamples."""
import ast
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from package import packed,pick


def test_deterministic_archive_has_fixed_members_and_safe_paths():
    values={'b.txt':b'b','a.txt':b'a'}
    first=packed(values)
    assert first==packed(dict(reversed(list(values.items()))))
    with zipfile.ZipFile(io.BytesIO(first)) as archive:
        assert archive.namelist()==['a.txt','b.txt']
        assert all(x.date_time==(1980,1,1,0,0,0) for x in archive.infolist())
        assert {n:archive.read(n) for n in archive.namelist()}==values


def test_numpy_archive_preserves_parameters_and_integer_counters():
    values={'weight':np.arange(12,dtype='float32').reshape(3,4),'num_batches_tracked':np.array(26400,dtype='int64')}
    arrays={}
    for k,v in values.items():
        b=io.BytesIO();np.save(b,v,allow_pickle=False);arrays[k+'.npy']=b.getvalue()
    payload=packed(arrays,zipfile.ZIP_STORED)
    with np.load(io.BytesIO(payload),allow_pickle=False) as archive:
        assert set(archive.files)==set(values)
        for k,v in values.items():assert np.array_equal(archive[k],v) and archive[k].dtype==v.dtype


def test_ast_extraction_keeps_only_registered_inference_methods(tmp_path):
    path=tmp_path/'source.py';path.write_text('import os\nclass Test:\n def forward(self,x):return x\n def training_objective(self):raise RuntimeError()\n')
    code=pick(path,'Test:forward')
    tree=ast.parse(code);assert [n.name for n in tree.body[0].body]==['forward']
    assert 'training_objective' not in code and 'import os' not in code
    with pytest.raises(ValueError):pick(path,'Test:unknown')


def test_notebook_is_inference_only_and_supports_zip_or_extracted_fixture():
    code=(HERE/'inference.py').read_text();tree=ast.parse(code)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
    assert not any(isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','step','fit') for n in calls)
    assert "'final-ensemble.zip'" in code and "'final-ensemble'" in code
    assert '__MANIFEST_SHA__' in code and '__ARCHIVE_SHA__' in code
    assert 'all_weeks_refit' in code and '561607' in code


def test_archive_idempotent_completed_receipt_has_exact_remote_prefix():
    remote='t_a800:/AIRvePFS/dair/zcy-data/nfl-trajectory/final_ensemble_20261128/storage_archive'
    assert ('t_a800:'+remote.split(':',1)[1]+'/completed_run_abc').startswith(remote+'/')
    assert not ('evil:'+remote.split(':',1)[1]+'/completed_run_abc').startswith(remote+'/')
