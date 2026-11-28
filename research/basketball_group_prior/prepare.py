"""Verify the public GroupNet release and create an isolated deterministic CPU adapter."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'runtime/groupnet_source';PKG=ROOT/'runtime/basketball_group_prior_adapter'/'gn_nba_adapt';REC=json.loads((HERE/'source.json').read_bytes())

def checked(path,name,fetch=False):
    meta=REC['files'][name]
    if not path.exists() and fetch:
        url=f"https://raw.githubusercontent.com/{REC['repository']}/{REC['commit']}/{name}"
        with urlopen(Request(url,headers={'User-Agent':'nfl-trajectory-study'}),timeout=90) as resp: data=resp.read(meta['bytes']+1)
    else:data=path.read_bytes()
    if len(data)!=meta['bytes'] or hashlib.sha256(data).hexdigest()!=meta['sha256'] or hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=meta['blob']:raise ValueError(f'Changed upstream bytes: {name}')
    if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    return data


def prepare(fetch=False):
    data={n:checked(SOURCE/n,n,fetch) for n in REC['files']};PKG.mkdir(parents=True,exist_ok=True)
    replacements={'utils.py':[('import glob, glob2','import glob')], 'GroupNet_nba.py':[('from tkinter import TRUE\n',''),('from model.utils import initialize_weights','from .utils import initialize_weights')], 'MS_HGNN_batch.py':[('rel_rec = rel_rec.cuda()','rel_rec = rel_rec.cpu()'),('rel_send = rel_send.cuda()','rel_send = rel_send.cpu()'),('gumbel_noise = sample_gumbel(logits.size(), eps=eps)','gumbel_noise = torch.zeros_like(logits)'),('soft_max_1d = F.softmax(trans_input)','soft_max_1d = F.softmax(trans_input, dim=0)')]}
    derived={'__init__.py':b'', 'LICENSE':data['LICENSE']}
    for name,changes in replacements.items():
        text=data['model/'+name].decode()
        for old,new in changes:
            if text.count(old)!=1:raise ValueError('Adapter context mismatch: '+old)
            text=text.replace(old,new)
        derived[name]=text.encode()
    for name,bytes_ in derived.items():
        p=PKG/name
        if p.exists() and p.read_bytes()!=bytes_:raise ValueError('Existing derived source changed: '+name)
        if not p.exists():p.write_bytes(bytes_)
    return {n:hashlib.sha256(b).hexdigest() for n,b in derived.items()}

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--fetch',action='store_true');print(json.dumps(prepare(cli.parse_args().fetch),indent=2))
