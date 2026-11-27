"""Freeze matched play orders and verify every selected sequence against its raw clock."""
from concurrent.futures import ThreadPoolExecutor
import io
import pandas as pd
from common import HERE, ROOT, RUN, CK, PROTOCOL, inputs, sha, write_json, np


def prepare():
    ck,c,contract=inputs();frame=c['training'].sort_values(['game_id','play_id']).reset_index(drop=True)
    manifests={v['path']:v['sha256'] for v in ck['conditions']['cache_manifest']['dataset_files']}
    def week(w):
        name=f'data/raw/train/input_2023_w{w:02}.csv';path=ROOT/name
        if sha(path)!=manifests[name]:raise ValueError('Raw training source hash mismatch')
        raw=pd.read_csv(path,usecols=['game_id','play_id','nfl_id','frame_id','num_frames_output','x','y','play_direction'],dtype={'game_id':'str','play_id':'str'})
        raw['key']=raw.game_id+'_'+raw.play_id; groups=raw.groupby('key',sort=False)
        summaries=[]
        for key in frame.loc[frame.week==w,'game_play_id']:
            a=groups.get_group(key); item=c['data'][key]; hist=item['i_data']; p,t=hist.shape[:2]
            clock=a.sort_values(['nfl_id','frame_id']); ids=clock.nfl_id.to_numpy().reshape(p,t)
            frames=clock.frame_id.to_numpy().reshape(p,t); horizon=int(a.num_frames_output.iloc[0]); indices=np.argsort(item['i_info_df'].nfl_id.astype('int64'))
            if not (np.all(ids==ids[:,:1]) and np.array_equal(ids[:,0],item['i_info_df'].nfl_id.astype('int64').to_numpy()[indices]) and
                    np.all(frames==frames[:1]) and (np.diff(frames,axis=1)==1).all() and a.num_frames_output.eq(horizon).all() and horizon==item['o_data'].shape[1]):
                raise ValueError(f'Clock/roster/request mismatch: {key}')
            xy=clock[['x','y']].to_numpy().reshape(p,t,2)
            if a.play_direction.iloc[0]=='left':xy=np.array([120.,53.3])-xy
            np.testing.assert_allclose(xy,hist[indices,:,:2],rtol=0,atol=1e-5)
            summaries.append(dict(key=key,week=int(w),players=p,length=t,h=horizon))
        return summaries
    with ThreadPoolExecutor(max_workers=8) as pool: rows=[r for part in pool.map(week,range(1,17)) for r in part]
    def draw(seed,count,pre):
        rng=np.random.default_rng(seed); selected=[]
        for w in range(1,17):
            available=[r for r in rows if r['week']==w and (not pre or r['length']>=5+r['h']+1)]
            for i in rng.choice(len(available),count,replace=False):
                record=available[i].copy()
                if pre:record['cut']=int(rng.integers(5,record['length']-record['h']))
                selected.append(record)
        return [selected[i] for i in rng.permutation(len(selected))]
    pre,fine=draw(28001,128,True),draw(28002,256,False)
    write_json(RUN/'schedule.json',dict(pre=pre,fine=fine))
    receipt=dict(protocol_sha256=PROTOCOL,champion_sha256=CK,normalization_sha256=contract['contract_sha256'],
        raw_training_inputs={k:v for k,v in manifests.items() if 'input_2023_w' in k and int(k[-6:-4])<=16},schedule_sha256=sha(RUN/'schedule.json'),
        verified_training_plays=len(rows),eligible_pretraining=sum(r['length']>=5+r['h']+1 for r in rows),
        pretraining_plays=len(pre),fine_tuning_plays=len(fine),overlap_plays=len({r['key'] for r in pre}&{r['key'] for r in fine}),
        pre_history_rows=sum(r['players']*r['h'] for r in pre),pre_native_rows=sum(np.prod(c['data'][r['key']]['o_data'].shape[:2]).item() for r in pre),
        fine_native_rows=sum(np.prod(c['data'][r['key']]['o_data'].shape[:2]).item() for r in fine))
    write_json(HERE/'schedule_receipt.json',receipt);print(receipt,flush=True)


if __name__=='__main__':prepare()
