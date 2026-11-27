"""Verify the NFL's currently published 2017 sample and count reconstructible passes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]/'runtime/external_tracking_pilot'
COMMIT = '9ad0b4b2ea36697e29e44e2399512cc1ce70358c'
GAME = 2017090700
TRACK = f'Data/tracking_gameId_{GAME}.csv'
RAW = f'https://raw.githubusercontent.com/nfl-football-ops/Big-Data-Bowl/{COMMIT}/'
BLOBS = {'Data/games.csv':'3835c453e8c37342394267c384948b7d88fe55f1',
         'Data/players.csv':'a2851f4827a652576f3b22be6db871f6f0bd795b',
         'Data/plays.csv':'08b1ad5f88efb89939c17a8793a55fcddf2511ca',
         TRACK:'2394ce60e8947eb7e73d36515c021a0699768ca1',
         'README.md':'0036fa5d3ddde54303218dff3765afbcf230ff99',
         'faqs.md':'a33a7f59938a451b2a172b38445498a87f055618',
         'schema.md':'d50ff5358998266dca3ec3944fbd1b67b89ac7ef'}


def local(path):
    return LOCAL/('source_readme.md' if path=='README.md' else Path(path).name)


def checked(path, fetch):
    dest=local(path)
    if not dest.exists() and fetch:
        request=subprocess.run(['curl','-q','--fail','--silent','--show-error','--location','--max-time','90',RAW+path],capture_output=True,check=True)
        body=request.stdout
    else:
        body=dest.read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
    if blob!=BLOBS[path]:raise ValueError(f'Incorrect Git blob {path}')
    if not dest.exists():dest.write_bytes(body)
    return {'path':path,'url':RAW+path,'git_blob_sha1':blob,'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()}


def audit(fetch=False):
    LOCAL.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(4) as executor:
        source=list(executor.map(lambda path:checked(path,fetch),BLOBS))
    d=pd.read_csv(local(TRACK),low_memory=False).rename(columns={'frame.id':'frame'})
    all_plays=pd.read_csv(local('Data/plays.csv')); games=pd.read_csv(local('Data/games.csv')); players=pd.read_csv(local('Data/players.csv'))
    if games.gameId.duplicated().any() or all_plays.duplicated(['gameId','playId']).any() or players.nflId.duplicated().any():raise ValueError('Duplicate source metadata')
    game=games.set_index('gameId').loc[GAME]; meta=all_plays[all_plays.gameId.eq(GAME)].set_index('playId')
    if set(d.gameId)!={GAME} or game.season!=2017 or set(d.playId)!=set(meta.index):raise ValueError('Unexpected game universe')
    ball=d.team.eq('ball'); p=d[~ball]; key=['playId','frame','nflId']; position=players.set_index('nflId').PositionAbbr
    if p[key].isna().any().any() or p.duplicated(key).any() or d[ball].duplicated(['playId','frame']).any():raise ValueError('Ambiguous frame key')
    events=d[['playId','frame','event']].dropna().drop_duplicates()
    counts=Counter(); detailed=[]; samples=[]
    for pid,rows in d.groupby('playId'):
        m=meta.loc[pid]; tags=events[events.playId.eq(pid)]; counts['tracked_plays']+=1
        def frames(tag):return tags.loc[tags.event.eq(tag),'frame'].to_numpy(dtype=int)
        snaps,rel,arr=(frames(k) for k in ('ball_snap','pass_forward','pass_arrived'))
        row={'play_id':int(pid),'has_release':bool(len(rel)),'has_arrival':bool(len(arr)),'pass_result':None if pd.isna(m.PassResult) else m.PassResult}
        detailed.append(row)
        if len(rel):counts['plays_with_release']+=1
        if len(arr):counts['plays_with_arrival']+=1
        if len(rel)!=1 or len(arr)!=1 or not 1<=arr[0]-rel[0]<=48:row['status']='release_arrival_pair_missing_or_invalid';continue
        start,end=int(rel[0]),int(arr[0]); h=end-start
        counts['unique_ordered_pair_horizon_1_to_48']+=1
        if len(snaps)!=1 or snaps[0]>start:row['status']='missing_or_ambiguous_snap';continue
        if m.PassResult not in ('C','I','IN') or m.isSTPlay or m.isPenalty:row['status']='special_teams_penalty_or_nonpass_result';continue
        counts['regular_pass_unique_ordered_events']+=1
        history_start=max(int(snaps[0]),start-19); nh=start-history_start+1
        if nh<2:row['status']='insufficient_history';continue
        obs=rows[rows.frame.between(history_start,start)&rows.team.ne('ball')]; fut=rows[rows.frame.between(start+1,end)&rows.team.ne('ball')]; roster=obs[obs.frame.eq(start)].set_index('nflId')
        if roster.team.value_counts().to_dict()!={'home':11,'away':11} or len(roster)!=22:row['status']='incomplete_roster';continue
        if (len(obs)!=22*nh or len(fut)!=22*h or set(obs.nflId)!=set(roster.index) or set(fut.nflId)!=set(roster.index)
                or not np.isfinite(obs[['x','y','s','dir']]).all().all() or not np.isfinite(fut[['x','y']]).all().all()
                or not (pd.concat([obs,fut]).groupby('nflId').team.nunique()==1).all()):row['status']='incomplete_or_nonfinite_player_tracks';continue
        counts['complete_player_tracks']+=1
        landed=rows[rows.team.eq('ball') & rows.frame.eq(end)][['x','y']].to_numpy()
        if landed.shape!=(1,2) or not np.isfinite(landed).all():row['status']='missing_ball_landing';continue
        lx,ly=landed[0]; row.update(release_frame=start,arrival_frame=end,horizon=h,history_frames=nh)
        if not (0<=lx<=120 and 0<=ly<=53.333333):row['status']='ball_landing_outside_field';continue
        if m.possessionTeam not in (game.homeTeamAbbr,game.visitorTeamAbbr):row['status']='unknown_possession';continue
        offense='home' if m.possessionTeam==game.homeTeamAbbr else 'away'
        positions=roster.index.map(position); qbs=roster.index[(roster.team==offense)&(positions=='QB')]
        if len(qbs)!=1 or positions.isna().any():row['status']='unknown_roster_position_or_ambiguous_qb';continue
        receiver_ids=roster.index[(roster.team==offense)&positions.isin(['WR','TE','RB','FB','HB'])]
        if not len(receiver_ids):row['status']='no_receiver_candidate';continue
        near=fut[fut.frame.eq(end)&fut.nflId.isin(receiver_ids)].copy(); near['distance']=np.hypot(near.x-lx,near.y-ly);near=near.sort_values(['distance','nflId']);rx=int(near.nflId.iat[0]);gap=float(near.distance.iat[0]);
        # An independent check using the target named in the historical play description.
        named=re.search(r'\bpass\b[^.;]*?\bto\s+([A-Z])\.([A-Za-z\'-]+)',str(m.playDescription))
        matches=[]
        if named:
            for ident,display in roster.loc[receiver_ids,'displayName'].items():
                words=display.split()
                if words[0][0].lower()==named[1].lower() and words[-1].lower()==named[2].lower():matches.append(int(ident))
        row.update(uniquely_named_receiver=len(matches)==1,nearest_matches_named=len(matches)==1 and rx==matches[0],
                   target_like_filters=bool(h>=5 and not len(frames('pass_tipped')) and len(matches)==1))
        # A diagnostic of reception proximity. This is an inferred role, including on incompletions.
        row.update(status='reconstructible',receiver_distance_yards=gap,defender_tracks=11,
                   full_20_frame_history=bool(nh==20),out_of_field_player_xy=bool(((obs.x<0)|(obs.x>120)|(obs.y<0)|(obs.y>53.333333)).any() or ((fut.x<0)|(fut.x>120)|(fut.y<0)|(fut.y>53.333333)).any()))
        counts['reconstructible']+=1
        if pid==938:
            sample=pd.concat([obs.assign(phase='history'),fut.assign(phase='future')],ignore_index=True)
            sample['relative_frame']=sample.frame-start;sample['role_proxy']=np.select([sample.nflId.eq(rx),sample.nflId.eq(qbs[0]),sample.team.ne(offense)],['receiver_inferred','passer_inferred','defense'],'other_offense')
            samples.append(sample[['gameId','playId','nflId','frame','relative_frame','phase','team','role_proxy','x','y']].sort_values(['relative_frame','nflId']))
    good=pd.DataFrame([v for v in detailed if v['status']=='reconstructible']); assert len(samples)==1 and len(good)>0
    example=LOCAL/'example_938.parquet';samples[0].to_parquet(example,index=False)
    selector=all_plays.PassResult.isin(['C','I','IN']) & ~all_plays.isSTPlay & ~all_plays.isPenalty
    table=pd.DataFrame(detailed); table.to_csv(LOCAL/'play_audit.csv',index=False)
    return {'repo':'nfl-football-ops/Big-Data-Bowl','commit':COMMIT,'tree':'10feeb275b548581a3a93e0d0a186038f95f76b2','blobs':source,
            'game_id':GAME,'teams':[game.visitorTeamAbbr,game.homeTeamAbbr],'counts':dict(counts),'exclusive_status':dict(Counter(r['status'] for r in detailed)),
            'tracking_rows':len(d),'ball_tracking_rows':int(ball.sum()),'all_metadata_games':len(games),'all_metadata_plays':len(all_plays),
            'all_metadata_regular_pass_plays':int(selector.sum()),'sample_metadata_regular_pass_plays':int((selector & all_plays.gameId.eq(GAME)).sum()),
            'reconstructed_by_pass_result':{str(k):int(v) for k,v in good.pass_result.value_counts().items()},'reconstructed_full_20':int(good.full_20_frame_history.sum()),
            'reconstructed_with_out_of_field_player_xy':int(good.out_of_field_player_xy.sum()),'horizon_min_med_max':[float(f(good.horizon)) for f in (np.min,np.median,np.max)],
            'inferred_receiver_nearest_within_3_yards':int((good.receiver_distance_yards<=3).sum()),'passes_reaching_15':int((good.horizon>=15).sum()),'passes_reaching_20':int((good.horizon>=20).sum()),
            'uniquely_named_receiver':int(good.uniquely_named_receiver.sum()),'nearest_matches_named':int(good.nearest_matches_named.sum()),
            'target_like_named_receiver_at_least_5_frames_no_tagged_tip':int(good.target_like_filters.sum()),
            'target_like_defender_and_named_receiver_frames':int(12*good.loc[good.target_like_filters,'horizon'].sum()),
            'defender_player_frames':int(11*good.horizon.sum()),'defender_and_receiver_proxy_player_frames':int(12*good.horizon.sum()),'all_player_future_frames':int(22*good.horizon.sum()),
            'sample':dict(play_id=938,**{k:v for k,v in next(r for r in detailed if r['play_id']==938).items() if k!='play_id'},
                          file=example.name,rows=len(samples[0]),sha256=hashlib.sha256(example.read_bytes()).hexdigest()),
            'per_play_csv_sha256':hashlib.sha256((LOCAL/'play_audit.csv').read_bytes()).hexdigest(),'cpu_only':True,'competition_clearance_verified_plays':0}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fetch',action='store_true',help='Download only missing public blobs from the pinned NFL commit')
    result=audit(p.parse_args().fetch);(HERE/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='blobs'},indent=2))
