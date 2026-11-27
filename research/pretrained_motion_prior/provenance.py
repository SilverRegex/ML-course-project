"""Record first-party registry identities plus PyPI release metadata for the local wheels."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent;OUT=HERE.parents[1]/'runtime/pretrained_motion_prior'
urls=re.findall(r'Downloading (https://\S+?\.whl)',(OUT/'dependencies.log').read_text())
assert len(urls)==7

def lookup(url):
    file=url.rsplit('/',1)[1];name,version=file.split('-')[:2]
    with urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=15) as response:release=json.load(response)
    wheel=next(w for w in release['urls'] if w['filename']==file)
    return dict(package=release['info']['name'],version=version,file=file,mirror_url=url,official_url=wheel['url'],
                pypi_sha256=wheel['digests']['sha256'],download_bytes=wheel['size'])

with ThreadPoolExecutor(4) as ex:wheels=list(ex.map(lookup,urls))
reg=json.loads((OUT/'model/registry.json').read_bytes());files={}
for name in ['model.safetensors','config.json','README.md']:
    item=next(d for d in reg['siblings'] if d['rfilename']==name);raw=(OUT/'model'/name).read_bytes();sha=hashlib.sha256(raw).hexdigest()
    assert len(raw)==item['size']
    if 'lfs' in item:assert sha==item['lfs']['sha256']
    else:assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==item['blobId']
    files[name]=dict(bytes=len(raw),sha256=sha,registry_blob_id=item['blobId'])
assert reg['id']=='amazon/chronos-bolt-tiny' and reg['cardData']['license']=='apache-2.0'
total=sum(w['download_bytes'] for w in wheels)+sum(v['bytes'] for v in files.values()); assert total<160_000_000
assert (OUT/'packages/chronos/chronos_bolt.py').read_bytes()==(OUT/'tmp/upstream_bolt.py').read_bytes()
result=dict(publisher_repo=reg['id'],revision=reg['sha'],official_registry_url='https://huggingface.co/api/models/amazon/chronos-bolt-tiny/revision/'+reg['sha']+'?blobs=true',
            weight_source='https://hf-mirror.com/amazon/chronos-bolt-tiny/resolve/'+reg['sha']+'/model.safetensors',license=reg['cardData']['license'],
            scope='Registry metadata and pinned model card identify Apache-2.0. Upstream sample provenance, overlap with NFL data and original corpus licenses are unverified.',
            model_files=files,code_tag='v1.5.3',code_commit='fcd09fe8b6bf57643bde7847bf42a6719b7ee205',code_source='https://github.com/amazon-science/chronos-forecasting',
            wheel_model_code_matches_first_party=True,wheel_packages=wheels,local_dependencies_only=True,weight_config_card_and_wheels_payload_bytes=total,
            other_transfers='Small registry, package metadata, candidate card/config and license/source text requests. Only one weight file downloaded.')
(HERE/'source.json').write_text(json.dumps(result,indent=2)+'\n');print(total)
