"""Extract only the first 120 seconds of tracking from one CC BY 4.0 Bundesliga match."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
import requests

HERE=Path(__file__).resolve().parent;RUN=HERE.parents[1]/'runtime/cross_sport_motion';MATCH='J03WOH'
LIMIT=3000;START=10000;SIZE=348945715;URL='https://ndownloader.figshare.com/files/51643520';SPAN=178_000_000
FRAME=re.compile(rb'<Frame N="(\d+)"[^>]*?/>');HEADER=re.compile(rb'<FrameSet\b[^>]+>')


def ranged(a,b):
    for i in range(3):
        try:
            with requests.get(f'{URL}?slice={a}-{b}',headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'},timeout=(6,20),stream=True) as res:
                if res.status_code!=206 or res.headers.get('Content-Range')!=f'bytes {a}-{b}/{SIZE}':raise ValueError(f'Unexpected range {a}/{b}: {res.status_code}')
                data=res.content
                if len(data)!=b-a+1:raise ValueError('Incomplete range')
                return data
        except (requests.RequestException,ValueError):
            if i==2:raise
            time.sleep(.3*(i+1))


def probe(pos):
    data=ranged(pos,pos+3071)
    frame=FRAME.search(data)
    if frame is None:raise ValueError('No frame in range probe')
    return int(frame[1])


def boundary(interval):
    lo,hi,left_frame=interval
    # For two neighboring wide probes bracketing a reset, frames preceding the
    # reset increase from left_frame. The new series starts at the kickoff clock.
    while hi-lo>16000:
        mid=(lo+hi)//2
        if probe(mid)>=left_frame:lo=mid
        else:hi=mid
    return probe_window(max(0,lo-4096))


def probe_window(offset):
    # First-half tracks start at the same clock for starting players and the ball.
    data=ranged(offset,min(SIZE-1,offset+800000-1));results=[]
    for head in HEADER.finditer(data):
        attrs=ET.fromstring(head.group()[:-1]+b'/>').attrib
        if attrs['GameSection']!='firstHalf':continue
        end=data.find(b'</FrameSet>',head.end());end=len(data) if end<0 else end
        frames=[]
        for f in FRAME.finditer(data,head.end(),end):
            n=int(f[1]);
            if n>=START+LIMIT:break
            frames.append(f.group())
        if len(frames)==LIMIT and int(FRAME.fullmatch(frames[0])[1])==START:
            results.append((attrs,offset+head.start(),frames))
    return results


def fetch():
    RUN.mkdir(exist_ok=True,parents=True);mp=RUN/'figv1.metadata'
    if not mp.exists():
        res=requests.get('https://api.figshare.com/v2/articles/28196177/versions/1',timeout=20);res.raise_for_status();mp.write_bytes(res.content)
    meta=json.loads(mp.read_bytes()); assert meta['license']['url']=='https://creativecommons.org/licenses/by/4.0/'
    for f in meta['files']:
        if MATCH not in f['name'] or f['size']>=1_000_000:continue
        p=RUN/f['name']
        if not p.exists():
            res=requests.get(f['download_url'],timeout=30);res.raise_for_status();p.write_bytes(res.content)
        if hashlib.md5(p.read_bytes()).hexdigest()!=f['computed_md5']:raise ValueError('Metadata/event checksum mismatch')
    found={};log=RUN/'download.log'
    with ThreadPoolExecutor(12) as exe,log.open('w') as file:
        offsets=list(range(0,SPAN,3_500_000))+[SPAN]
        coarse=list(exe.map(probe,offsets))
        intervals=[(a,b,l) for a,b,l,h in zip(offsets,offsets[1:],coarse,coarse[1:]) if h<l]
        print(f'{len(intervals)} reset brackets',file=file,flush=True)
        jobs=[exe.submit(boundary,x) for x in intervals]+[exe.submit(probe_window,0)]
        for i,job in enumerate(as_completed(jobs),1):
            for attrs,offset,frames in job.result() or []:
                pid=attrs.get('PersonId','')+'_'+attrs['TeamId'];found[pid]=(attrs,offset,frames)
            print(f'{i}/{len(jobs)} ranges, {len(found)} complete track prefixes',file=file,flush=True)
    roster=ET.parse(next(RUN.glob('DFL_02*'))); expected={p.get('PersonId') for p in roster.findall('.//Player') if p.get('Starting')=='true'}
    accepted=[v for v in found.values() if v[0].get('PersonId') in expected or b'BallStatus=' in v[2][0]]
    if len(expected)!=22 or len(accepted)!=23 or not expected.issubset({v[0].get('PersonId') for v in accepted}):
        raise ValueError(f'Incomplete starting roster/ball: {len(accepted)}, missing {expected-set(v[0].get("PersonId") for v in accepted)}')
    slices=[];p=RUN/'two_minute_tracks.xml.gz'
    with gzip.GzipFile(p,'wb',mtime=0) as stream:
        stream.write(b'<sample>\n')
        for attrs,offset,frames in sorted(accepted,key=lambda x:x[1]):
            header=ET.tostring(ET.Element('FrameSet',attrs)).replace(b' />',b'>'); payload=b'\n'.join(frames)
            stream.write(header+b'\n'+payload+b'\n</FrameSet>\n');slices.append(dict(team=attrs['TeamId'],player=attrs.get('PersonId'),source_byte_offset=offset,frame_count=len(frames),frames_sha256=hashlib.sha256(payload).hexdigest()))
        stream.write(b'</sample>\n')
    record=dict(source=URL,match=MATCH,original_bytes=SIZE,published_file_md5=next(f['computed_md5'] for f in meta['files'] if f['id']==51643520),
                license=meta['license'],match_file_verified_in_full=False,range_protocol='HTTP 206 with validated Content-Range, concurrent independent requests',
                start=START,frames=LIMIT,roster=22,source_slices=slices,gzip_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (HERE/'sample_receipt.json').write_text(json.dumps(record,indent=2)+'\n');print('Extracted',len(accepted),'complete tracks;',p.stat().st_size,'compressed bytes',flush=True)


if __name__=='__main__':fetch()
