"""Acquire only the authorized J03WOH file, in independently reusable compressed ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]; RUN=ROOT/'runtime/cross_sport_transfer'; PARTS=RUN/'ranges'
SIZE=348945715; CHUNK=4_000_000; URL='https://ndownloader.figshare.com/files/51643520'
MD5='3efff25a86a61768e7d253b4bba137a3'; DOI='10.6084/m9.figshare.28196177.v1'
FROZEN='56966ac0e3ba96129e43feb9049d0973c6d09668e8bbdc1dfed269139946854f'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def get_parts():
    PARTS.mkdir(parents=True,exist_ok=True); ledger=RUN/'network.json';lock=threading.Lock()
    budget=json.loads(ledger.read_bytes()) if ledger.exists() else {'reserved_bytes':0,'successful_payload_bytes':0,'attempts':0}
    def download(start):
        end=min(start+CHUNK,SIZE)-1;size=end-start+1; dest=PARTS/f'{start:09d}.gz'
        if dest.exists():
            if len(gzip.decompress(dest.read_bytes()))!=size:raise ValueError('Damaged range')
            return
        for attempt in range(4):
            with lock:
                if budget['reserved_bytes']+size>438_000_000:raise RuntimeError('Network cap: stop with verified range artifacts')
                budget['reserved_bytes']+=size;budget['attempts']+=1;write(ledger,budget)
            try:
                with requests.get(f'{URL}?cross_sport={start}-{end}',headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=(8,40),stream=True) as res:
                    if res.status_code!=206 or res.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':raise ValueError(f'Invalid range status {res.status_code}')
                    tmp=dest.with_suffix('.partial');n=0
                    with gzip.GzipFile(tmp,'wb',compresslevel=1,mtime=0) as f:
                        for block in res.iter_content(262144):
                            n+=len(block)
                            if n>size:raise ValueError('Range exceeds authorized length')
                            f.write(block)
                    if n!=size:raise ValueError('Truncated range')
                    tmp.replace(dest)
                with lock:budget['successful_payload_bytes']+=n;write(ledger,budget)
                return
            except (requests.RequestException,ValueError) as exc:
                print(f'Range {start} attempt {attempt+1}: {type(exc).__name__}',flush=True)
                if attempt==3:raise
                time.sleep(.5)
    starts=list(range(0,SIZE,CHUNK));
    with ThreadPoolExecutor(8) as pool:
        jobs=[pool.submit(download,x) for x in starts]
        for i,f in enumerate(as_completed(jobs),1):
            f.result()
            if i%10==0 or i==len(starts):print(f'Ranges {i}/{len(starts)}, payload {budget["successful_payload_bytes"]:,} bytes',flush=True)
    return [PARTS/f'{k:09d}.gz' for k in starts],budget


def main():
    if sha(HERE/'protocol.md')!=FROZEN:raise ValueError('Frozen design changed')
    manifest=ROOT/'runtime/cross_sport_motion/figv1.metadata';meta=json.loads(manifest.read_bytes());official=next(f for f in meta['files'] if f['id']==51643520)
    if (meta['doi']!=DOI or meta['license']['url']!='https://creativecommons.org/licenses/by/4.0/' or official['size']!=SIZE or official['computed_md5']!=MD5 or 'J03WOH' not in official['name']):raise ValueError('License or data source mismatch')
    receipt=HERE/'source.json';dest=RUN/'soccer_25hz.npz'
    if receipt.exists() and dest.exists() and sha(dest)==json.loads(receipt.read_bytes())['derived_sha256']:
        print('Verified existing derived match.');return
    start=time.monotonic();parts,budget=get_parts();digest=hashlib.md5();secure=hashlib.sha256();parser=ET.XMLPullParser(events=('start','end'));tracks={};sets=[];attrs=None;frame_block=None
    for i,p in enumerate(parts):
        with gzip.open(p,'rb') as f:
            for block in iter(lambda:f.read(128*1024),b''):
                digest.update(block);secure.update(block);parser.feed(block)
                for ev,e in parser.read_events():
                    if ev=='start' and e.tag=='FrameSet':
                        attrs=dict(e.attrib);assert attrs['MatchId']=='DFL-MAT-J03WOH';frame_block=e;frames=[];xs=[];ys=[];active=[]
                    elif ev=='end' and e.tag=='Frame':
                        frames.append(int(e.get('N')));xs.append(float(e.get('X')));ys.append(float(e.get('Y')));active.append(e.get('BallStatus','')=='1');e.clear()
                    elif ev=='end' and e.tag=='FrameSet':
                        key=f't{len(sets)}';numbers=np.array(frames,dtype=np.int32)
                        if np.any(np.diff(numbers)<=0):raise ValueError('Duplicate or reversed frame clock')
                        tracks[key+'_n']=numbers;tracks[key+'_xy']=np.array([xs,ys],np.float32).T
                        ball=attrs.get('TeamId')=='BALL' or attrs.get('PersonId')=='DFL-OBJ-0000XT' and any(active) or any(active)
                        if ball:tracks[key+'_active']=np.array(active,dtype=bool)
                        sets.append(dict(key=key,section=attrs['GameSection'],team=attrs['TeamId'],person=attrs.get('PersonId'),ball=ball,rows=len(frames)));frame_block.clear();attrs=None
        if (i+1)%25==0:print('Stream parsed ranges',i+1,flush=True)
    parser.close()
    if digest.hexdigest()!=MD5:raise ValueError('Official full-file MD5 mismatch')
    for half in ('firstHalf','secondHalf'):
        if sum(s['ball'] for s in sets if s['section']==half)!=1:raise ValueError('Invalid ball track')
    np.savez_compressed(dest,**tracks);write(receipt,dict(doi=DOI,license=meta['license'],attribution='Manuel Bassek, Robert Rein, Hendrik Weber and Daniel Memmert (2025). DFL-authorized release. Changes: selected one match, parsed XY and match status.',
        match='DFL-MAT-J03WOH',url=URL,bytes=SIZE,md5=digest.hexdigest(),sha256=secure.hexdigest(),derived_sha256=sha(dest),blocks=sets,network=budget,wall_seconds=time.monotonic()-start))
    for part in parts:part.unlink()
    PARTS.rmdir();print(f'Whole-file MD5 verified, extracted {len(sets)} tracks from both halves.',flush=True)


if __name__=='__main__':main()
