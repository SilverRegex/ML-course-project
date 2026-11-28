"""Read only observed motion fields from the 16 registered training input weeks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from research.role_corridor_energy import release_data as rd

MOTION_COLUMNS=['game_id','play_id','nfl_id','frame_id','play_direction','x','y','s','dir','o']
check,sha,dump=rd.require,rd.sha,rd.write_json


def read(path): return json.loads(path.read_bytes())


def pack_week(week,group,hashes,out):
    relative=f'data/raw/train/input_2023_w{week:02}.csv'; path=ROOT/relative; check(sha(path)==hashes[relative],'Wrong raw history')
    data=pd.read_csv(path,usecols=MOTION_COLUMNS).merge(group[['game_id','play_id']],on=['game_id','play_id'],validate='many_to_one')
    data=data.sort_values(['game_id','play_id','nfl_id','frame_id'],ignore_index=True)
    number=data.nfl_id.to_numpy(); clock=data.frame_id.to_numpy(); left=data.play_direction.eq('left').to_numpy()
    check(data.play_direction.isin(['left','right']).all(),'Unknown direction')
    xy=data[['x','y']].to_numpy(); xy[left]=np.array([120.,53.3])-xy[left]
    direction=np.deg2rad((90-data.dir.to_numpy()+left*180)%360); orientation=np.deg2rad((90-data.o.to_numpy()+left*180)%360)
    features=np.column_stack((xy,np.sin(orientation),np.cos(orientation),np.sin(direction)*data.s,np.cos(direction)*data.s)).astype('float32')
    check(np.isfinite(features).all(),'Nonfinite raw observations'); meta=[]; players=[]; segments=[]; offset=0
    groups=data.groupby(['game_id','play_id'],sort=True).indices; check(len(groups)==len(group),'Missing raw play')
    for (game,play),indices in groups.items():
        ids,counts=np.unique(number[indices],return_counts=True); size=len(ids); length=int(counts[0]); times=clock[indices].reshape(size,-1)
        check(size<=22 and (counts==length).all() and (times==times[0]).all() and (np.diff(times)==1).all() and
              np.array_equal(number[indices],np.repeat(ids,length)) and (left[indices]==left[indices[0]]).all(),'Inconsistent raw tracks')
        if length<24: continue
        roster=np.zeros(22,dtype='int64');roster[:size]=ids;players.append(roster)
        meta.append((game,play,size,length,offset)); segments.append(features[indices]); offset+=size*length
    target=out/f'week_{week:02}.npz'
    with target.open('xb') as stream: np.savez_compressed(stream,motion=np.concatenate(segments),meta=np.array(meta),players=np.stack(players))
    return dict(week=int(week),input_plays=len(group),eligible=len(meta),tracks=sum(row[2] for row in meta),packed_frames=offset,
                raw=relative,raw_sha256=hashes[relative],sha256=sha(target))


def pack(root):
    check(root.resolve().is_relative_to(HERE),'Keep output local');out=root/'pack';out.mkdir(exist_ok=False)
    roster,hashes=rd.roster('training');jobs=[];rows=[]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for week,group in roster.groupby('week'): jobs.append(pool.submit(pack_week,week,group,hashes,out))
        for job in as_completed(jobs):
            row=job.result();rows.append(row);print(f'{len(rows)}/16 weeks; {row["eligible"]} eligible in week {row["week"]}',flush=True)
    rows.sort(key=lambda row:row['week']); check(len(rows)==16 and sum(row['input_plays'] for row in rows)==12544,'Wrong cohort')
    dump(out/'manifest.json',dict(weeks=rows,columns=MOTION_COLUMNS,source=sha(Path(__file__)),protocol=sha(HERE/'protocol.md'),split=rd.SPLIT_SHA))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);pack(parser.parse_args().root)
