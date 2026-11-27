"""Audit the public collection's Git tree and dictionaries, without reading event or tracking data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
COMMIT = '0ef19db20d768f34ad0e260c9c19b85c30ab8984'
TREE = '8253c401a8b56e97151a2af1290911a6a548b8fe'
BASE = f'https://github.com/hudl/amf-open-data/blob/{COMMIT}/'
DOCS = ('LICENSE.pdf', 'README.md', 'doc/coordinates_explainer.pdf', 'doc/events_dictionary.pdf',
        'doc/plays_dictionary.pdf', 'doc/full_tracking_dictionary.pdf', 'doc/lft_dictionary.pdf',
        'examples/TB12DB_tracking_parsing.R')


def inventory(path):
    rev=json.loads((path/'revision.json').read_bytes()); tree=json.loads((path/'tree.json').read_bytes())
    if rev['commit']!=COMMIT or rev['tree']!=TREE or tree['sha']!=TREE or tree['truncated']:
        raise ValueError('Unexpected or incomplete public source tree')
    blobs={x['path']:x for x in tree['tree'] if x['type']=='blob'}
    if len(blobs)!=sum(x['type']=='blob' for x in tree['tree']):raise ValueError('Duplicated blob path')
    docs={}
    for key in DOCS:
        raw=(path/key).read_bytes();row=blobs[key];git_blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        if row['sha']!=git_blob or row['size']!=len(raw):raise ValueError('Corrupt dictionary '+key)
        docs[key]=dict(url=BASE+key,bytes=len(raw),git_blob=git_blob,sha256=hashlib.sha256(raw).hexdigest())
    groups={}
    for category in ('tracking','lft','events','plays'):
        values=[x for k,x in blobs.items() if k.startswith(f'data/{category}/')]
        groups[category]=dict(files=len(values),compressed_or_serialized_bytes=sum(x['size'] for x in values))
    tracks=[(k,x['sha']) for k,x in blobs.items() if k.startswith('data/tracking/')]
    dates=[]
    for k,_ in tracks:
        m=re.fullmatch(r'data/tracking/SB_tracking_(\d{8})_[A-Z0-9]+_[A-Z0-9]+\.json\.gz',k)
        if not m:raise ValueError('Unexpected tracking file naming: '+k)
        dates.append(m[1])
    if len(set(dates))!=len(dates) or len(set(h for _,h in tracks))!=len(tracks):raise ValueError('Tracking inventory is not one unique dated file per entry')
    return dict(repository='https://github.com/hudl/amf-open-data',commit=COMMIT,tree=TREE,
                recursive_tree_url=f'https://api.github.com/repos/hudl/amf-open-data/git/trees/{TREE}?recursive=1',
                inventory=groups,tracking_files_by_calendar_year=dict(sorted(Counter(d[:4] for d in dates).items())),
                earliest_filename_date=min(dates),latest_filename_date=max(dates),verified_documents=docs,
                tracking_bytes_acquired=0,event_payload_bytes_acquired=0,usable_airborne_plays=None,
                competition_use_permission_verified=False,training_weights_derived=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metadata_directory',type=Path);a=p.parse_args()
    print(json.dumps(inventory(a.metadata_directory),indent=2,sort_keys=True))
