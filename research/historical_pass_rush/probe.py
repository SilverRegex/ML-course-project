"""Check official 2023-edition access, starting with a 6.7 kB game roster."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import signal
import sys
import zipfile

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from fetch_historical import AcquisitionError, download_response, digest, safe_error, timeout_handler

EDITION = 'nfl-big-data-bowl-2023'
LISTING = ROOT/'research/leading_sources/historical_metadata/nfl-big-data-bowl-2023.json'
FOLDER = ROOT/'runtime/historical_pass_rush'


def main(name):
    listing = json.loads(LISTING.read_bytes())
    if digest(LISTING) != 'd3b317d793a8e052aa748d792c22cca579e7ceaabf69630596edd9760e9a22dd' or listing['competition'] != EDITION:
        raise ValueError('Unrecognized official file listing')
    listed = next(f['total_bytes'] for f in listing['files'] if f['name'] == name)
    receipt = HERE / (name + '.json'); payload = FOLDER / (name + '.payload')
    if receipt.exists() or payload.exists(): raise FileExistsError('Existing attempt; inspect its outcome')
    if name == 'week1.csv' and json.loads((HERE/'games.csv.json').read_text())['state'] != 'downloaded':
        raise ValueError('The official roster must be accessible before requesting tracking')
    logging.disable(logging.CRITICAL); FOLDER.mkdir(exist_ok=True,parents=True)
    report = dict(competition=EDITION,file=name,listing_sha256=digest(LISTING),sdk=version('kaggle'),
                  listed_bytes=listed,utc=datetime.now(timezone.utc).isoformat(),source='Official Kaggle API; no rules agreement')
    signal.signal(signal.SIGALRM, timeout_handler);signal.alarm(90 if name=='games.csv' else 300)
    try:
        import kaggle
        original=kaggle.api.download_file
        def transfer(response, outfile, *args, **kwargs):
            size=response.headers.get('Content-Length','')
            if not size.isdigit() or not 0<int(size)<=140_000_000:
                response.close(); raise AcquisitionError('Unknown or excessive transfer size')
            tr={};download_response(response,payload,8,tr);report['transport']=tr['mode']
        kaggle.api.download_file=transfer
        try:kaggle.api.competition_download_file(EDITION,name,path=str(FOLDER),force=True,quiet=True,unzip=False)
        finally:kaggle.api.download_file=original
        if zipfile.is_zipfile(payload):
            with zipfile.ZipFile(payload) as z:
                if z.namelist()!=[name] or z.getinfo(name).file_size!=listed: raise ValueError('Unexpected official archive layout')
                with z.open(name) as member: table=pd.read_csv(member,nrows=None if name=='games.csv' else 1)
        else:
            if payload.stat().st_size!=listed:raise ValueError('Incomplete file')
            table=pd.read_csv(payload,nrows=None if name=='games.csv' else 1)
        report.update(state='downloaded',payload_sha256=digest(payload),payload_bytes=payload.stat().st_size,columns=list(table))
        if name=='games.csv':report['games']=int(table.gameId.nunique());report['years']=sorted(int(x) for x in table.season.unique())
    except Exception as exc:
        report.update(state='unavailable',**safe_error(exc))
    finally:signal.alarm(0)
    with receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(report));return int(report['state']!='downloaded')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('file',choices=['games.csv','week1.csv']);sys.exit(main(p.parse_args().file))
