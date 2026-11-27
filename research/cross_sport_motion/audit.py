"""Verify a high soccer pass against synchronized ball and player positions in one clip."""
import csv
import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;RUN=HERE.parents[1]/'runtime/cross_sport_motion'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    receipt=json.loads((HERE/'sample_receipt.json').read_text());sample=RUN/'two_minute_tracks.xml.gz';assert sha(sample)==receipt['gzip_sha256']
    match_meta=next(RUN.glob('DFL_02*J03WOH.xml'));events=next(RUN.glob('DFL_03*J03WOH.xml'));files=json.loads((RUN/'figv1.metadata').read_text())['files']
    for p in (match_meta,events):assert hashlib.md5(p.read_bytes()).hexdigest()==next(f['computed_md5'] for f in files if f['name']==p.name)
    tree=ET.fromstring(gzip.decompress(sample.read_bytes()));players={};by_team={};times=None
    for block in tree:
        rows=list(block);n=np.array([int(row.get('N')) for row in rows]);t=np.array([datetime.fromisoformat(row.get('T')).timestamp() for row in rows]);xy=np.array([[float(row.get(k)) for k in ('X','Y')] for row in rows]);assert np.array_equal(n,np.arange(10000,13000));np.testing.assert_allclose(np.diff(t),.04,rtol=0,atol=3e-7)
        if times is None:times=t
        else:np.testing.assert_array_equal(t,times)
        if 'BallStatus' in rows[0].attrib:
            ball=xy;z=np.array([float(row.get('Z')) for row in rows]);active=np.array([row.get('BallStatus')=='1' for row in rows])
        else:
            pid=block.get('PersonId');players[pid]=xy;by_team[pid]=block.get('TeamId')
    assert len(players)==22 and all(np.isfinite(arr).all() for arr in [ball,z,*players.values()]);g=ET.parse(match_meta);home=g.find('.//General').get('HomeTeamId');away=g.find('.//General').get('GuestTeamId');env=g.find('.//Environment')
    listed=[];high=[];success=0;pass_total=0
    for e in ET.parse(events).iter('Event'):
        play=e.find('.//Play');
        if play is None or play.find('Pass') is None:continue
        pass_total+=1;ts=datetime.fromisoformat(e.get('EventTime')).timestamp();elapsed=ts-times[0]
        if not 0<=elapsed<120:continue
        listed.append(e.get('EventId'))
        if play.get('Evaluation')!='successfullyCompleted' or play.get('Recipient') not in players:continue
        success+=1
        if play.get('Height')!='high':continue
        who=play.get('Player');recv=play.get('Recipient');team=play.get('Team');assert by_team[who]==by_team[recv]==team
        # A rising ball after close contact at the named passer, then close contact
        # at its named recipient. Reject contact proxies near other intervening players.
        d=np.linalg.norm(ball-players[who],axis=1);rd=np.linalg.norm(ball-players[recv],axis=1)
        releases=[];valid=[]
        for k in range(2,len(t)-80):
            if abs(t[k]-ts)>3 or not active[k] or d[k]>1.5 or z[k]>1.25 or d[k+4]-d[k]<1.25:continue
            releases.append(k)
            near=np.flatnonzero((rd[k+6:k+126]<=1.75)&(z[k+6:k+126]<=2.5));
            if not len(near):continue
            # First close approach; use its closest frame in at most 0.16 s.
            j0=k+6+int(near[0]);j=j0+int(np.argmin(rd[j0:j0+5]));sl=slice(k,j+1)
            if not active[sl].all() or z[sl].max()<1.5 or np.linalg.norm(ball[j]-ball[k])<8 or np.linalg.norm(ball[k+3]-ball[k])/.12<6:continue
            others=np.stack([p for pid,p in players.items() if pid not in (who,recv)]);mid=slice(k+4,j-2)
            if j-k<=7 or (np.min(np.linalg.norm(others[:,mid]-ball[mid],axis=-1),axis=0)[z[mid]<=1.5]<.8).any():continue
            valid.append((d[k]+.25*abs(t[k]-ts)+.25*z[k],k,j))
        item=dict(event_id=e.get('EventId'),event_utc=datetime.fromtimestamp(ts,tz=datetime.fromisoformat(rows[0].get('T')).tzinfo).isoformat(),event_seconds_from_clip_start=elapsed,
                  passer=who,receiver=recv,team=team,open_play=play.get('FromOpenPlay'),near_release_candidates=len(releases),valid_pairs=len(valid))
        if valid:
            _,k,j=min(valid);opponents=[pid for pid,tid in by_team.items() if tid!=team];assert len(opponents)==11
            dist=np.array([np.linalg.norm(players[pid][k]-players[recv][k]) for pid in opponents]);marker=opponents[np.argmin(dist)];sl=slice(k,j+1)
            item.update(release=int(n[k]),arrival=int(n[j]),release_offset_s=float(t[k]-ts),flight_s=(j-k)/25,frames=j-k+1,
                        passer_ball_at_release_m=float(d[k]),recipient_ball_at_arrival_m=float(rd[j]),
                        horizontal_displacement_m=float(np.linalg.norm(ball[j]-ball[k])),peak_ball_z_m=float(np.max(z[sl])),
                        ball_z_release_m=float(z[k]),ball_z_arrival_m=float(z[j]),marker_at_release=marker,
                        marker_receiver_release_m=float(dist.min()),marker_receiver_arrival_m=float(np.linalg.norm(players[recv][j]-players[marker][j])),
                        chosen_marker_receiver_min_m=float(np.min(np.linalg.norm(players[recv][sl]-players[marker][sl],axis=-1))))
        high.append(item)
    accepted=[a for a in high if 'release' in a];artifact=None
    if accepted:
        event=sorted(accepted,key=lambda v:v['release'])[0];k=event['release']-10000;j=event['arrival']-10000; cols=['frame','t_release_s','ball_x_m','ball_y_m','ball_z_m','passer_x_m','passer_y_m','receiver_x_m','receiver_y_m','opponent_x_m','opponent_y_m'];dest=HERE/'pass_clip.csv'
        with dest.open('w',newline='') as stream:
            wr=csv.writer(stream);wr.writerow(cols)
            for i in range(k,j+1):wr.writerow([n[i],(i-k)/25,*ball[i],z[i],*players[event['passer']][i],*players[event['receiver']][i],*players[event['marker_at_release']][i]])
        artifact=dict(event_id=event['event_id'],path=dest.name,sha256=sha(dest))
    out=dict(attribution='Derived from Bassek, Rein, Weber & Memmert (2025), DOI 10.6084/m9.figshare.28196177.v1. CC BY 4.0. Changes: time subset and inferred contact windows/distances.',
        pitch_metres=[float(env.get('PitchX')),float(env.get('PitchY'))],source_seconds=120,first_half=True,frames_per_entity=3000,period_s=.04,players=len(players),balls=1,
        home_team=home,away_team=away,full_match_event_feed_pass_elements=pass_total,raw_pass_events_in_clip=len(listed),completed_named_passes_in_clip=success,
        classified_high_candidates=len(high),accepted_airborne_windows=len(accepted),selected=artifact,high_candidates=high,sample_receipt_sha256=sha(HERE/'sample_receipt.json'),code_sha256=sha(Path(__file__)))
    (HERE/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':audit()
