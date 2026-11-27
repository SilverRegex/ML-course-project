"""Probe the official API for the two 2022 tracking editions using SDK-managed access."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/official_tracking_2022'
sys.path.insert(0, str(ROOT / 'scripts'))
from fetch_historical import AcquisitionError, digest, download_response, safe_error, timeout_handler

BUDGET = 190_000_000
ALLOWED = {'README', 'games.csv', 'players.csv', 'plays.csv', 'player_play.csv', 'tracking_week_1.csv'}


def probe(year, name):
    slug = f'nfl-big-data-bowl-{year}'
    import kaggle
    stamp = datetime.now(timezone.utc).isoformat()
    record = dict(edition=year, slug=slug, sdk=version('kaggle'), started_utc=stamp, operation='list' if name is None else 'download', file=name)
    if name is None:
        files = kaggle.api.competition_list_files(slug, page_size=100)
        if files.next_page_token:
            raise AcquisitionError('Expected the whole file inventory on one listing page')
        record['files'] = [{'name':f.name,'bytes_listed':int(f.total_bytes),'created':str(f.creation_date)} for f in files.files]
    else:
        listing = json.loads((HERE / f'{year}_listing.json').read_text())
        selected = next(f for f in listing['files'] if f['name'] == name)
        folder = RUNTIME / str(year)
        folder.mkdir(parents=True, exist_ok=True)
        original = kaggle.api.download_file
        def transfer(response, outfile, *args, **kwargs):
            declared = response.headers.get('Content-Length', '')
            previous = sum(p.stat().st_size for p in RUNTIME.glob('*/*.payload'))
            if not declared.isdigit() or int(declared) <= 0 or previous + int(declared) >= BUDGET:
                response.close()
                raise AcquisitionError('Transport length unknown or aggregate payload would exceed the budget')
            info = {}
            destination = folder / (name+'.payload')
            # Validates response, caps bytes, and requires parallel ranges for >=50 MB.
            download_response(response, destination, 8, info)
            record.update(payload_bytes=destination.stat().st_size,payload_sha256=digest(destination), mode=info['mode'])
        kaggle.api.download_file = transfer
        try:
            kaggle.api.competition_download_file(slug,name,path=str(folder),force=True,quiet=True,unzip=False)
        finally:
            kaggle.api.download_file = original
        record['listed_bytes'] = selected['bytes_listed']
    return dict(record, state='complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('year',choices=('2024','2025'));parser.add_argument('--file',choices=sorted(ALLOWED));args=parser.parse_args()
    dest=HERE / f"{args.year}_{args.file or 'listing'}.json"
    if dest.exists():raise SystemExit('An official receipt exists for this request. No automatic retry.')
    logging.disable(logging.CRITICAL);signal.signal(signal.SIGALRM,timeout_handler);signal.alarm(60 if not args.file else 180)
    try:
        record=probe(args.year,args.file)
    except Exception as error:
        record=dict(edition=args.year,slug=f'nfl-big-data-bowl-{args.year}',file=args.file,operation='list' if not args.file else 'download',
                    sdk=version('kaggle'),state='failed',**safe_error(error))
        # Expose only an explicit official rules instruction, never raw response text or URLs.
        response=getattr(error,'response',None)
        if record.get('http_status')==403 and response is not None:
            try:
                message=str(response.json().get('message','')).lower()
                if 'rule' in message and any(s in message for s in ('accept','consent','agree')):
                    record['reason']='Official response explicitly requires competition rules acceptance'
            except (ValueError, AttributeError):pass
    finally:signal.alarm(0)
    record['finished_utc']=datetime.now(timezone.utc).isoformat()
    with dest.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in record.items() if k!='files'},allow_nan=False))
    if record.get('files'): print([(f['name'],f['bytes_listed']) for f in record['files']])
    return int(record['state']=='failed')


if __name__=='__main__':raise SystemExit(main())
