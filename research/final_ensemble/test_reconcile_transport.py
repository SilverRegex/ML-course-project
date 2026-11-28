"""Exercise the exact remote byte-reconciliation program in an isolated fixture."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import base64

import pytest


def program():
    path = Path(__file__).with_name('reconcile_transport.py')
    tree = ast.parse(path.read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'remote']
    assert len(calls) == 1
    return ast.literal_eval(calls[0].args[0])


def run(directory, receipt):
    return subprocess.run([sys.executable, '-I', '-B', '-c', program(), str(directory),
                           base64.b64encode(receipt).decode()], capture_output=True, text=True)


def fixture(tmp_path):
    final = b'fixed-final-weights'
    receipt = dict(final_pass=120, final_sha256=hashlib.sha256(final).hexdigest())
    source = (json.dumps(receipt, sort_keys=True, indent=2)+'\n').encode()
    (tmp_path/'final.pt').write_bytes(final)
    (tmp_path/'fit.json').write_text(json.dumps(receipt, indent=2))
    for name in ('identity.json', 'normalization.json', 'epochs.jsonl'):
        (tmp_path/name).write_bytes(b'unchanged')
    return source


def test_preserves_exact_source_bytes_and_idempotence(tmp_path):
    source = fixture(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name != 'fit.json'}
    first = run(tmp_path, source)
    assert first.returncode == 0, first.stderr
    assert (tmp_path/'fit.json').read_bytes() == source
    report = json.loads(first.stdout)
    assert report['semantic_receipt_unchanged'] is True
    assert report['files']['fit.json'] == hashlib.sha256(source).hexdigest()
    second = run(tmp_path, source)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)['old_sha256'] == report['files']['fit.json']
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name != 'fit.json'}


@pytest.mark.parametrize('corruption', ['content', 'weights'])
def test_rejects_semantic_or_weight_changes_without_overwrite(tmp_path, corruption):
    source = fixture(tmp_path)
    if corruption == 'content':
        changed = json.loads(source); changed['final_pass'] = 119
        source = json.dumps(changed).encode()
    else:
        (tmp_path/'final.pt').write_bytes(b'wrong-weights')
    before = (tmp_path/'fit.json').read_bytes()
    result = run(tmp_path, source)
    assert result.returncode != 0
    assert (tmp_path/'fit.json').read_bytes() == before
