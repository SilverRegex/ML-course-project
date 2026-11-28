"""Use the historical trainer's literal initialization and optimizer loop, with fixed-final persistence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

RELEASE = Path(__file__).resolve().parent
HERE = RELEASE.parent
ROOT = HERE.parents[1]


def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def install(dataset):
    from nfl_route_history import FEATURES, landmark_histories

    class LongClock(dataset):
        def __getitem__(self,index):
            row = super().__getitem__(index)
            if self.train:
                history,ball = self.source.last_geometry
            else:
                item = self.data[self.frame.game_play_id.iloc[index]]
                history,ball = item['i_data'],item['ball_land_xy']
            assert tuple(self.source.ext_feat_names[4:8]) == FEATURES
            receiver, = np.flatnonzero(row['static'][:len(history),1].numpy() == 1)
            offsets = landmark_histories(history[...,:2],ball,receiver,self.source.feat_mean[4:8],self.source.feat_std[4:8])
            row['dynamic'][...,4:8] = torch.from_numpy(offsets[...,:4])
            return row
    return LongClock


def save_atomic(value,path):
    temp = path.with_suffix('.partial'); torch.save(value,temp); temp.replace(path)


def end_pass(state,ctx):
    epoch=state['epoch']; args=state['args']; model=state['model']; ema=state['ema']; output=ctx.output
    assert state['skipped'] == 0 and state['batches'] == (2 if ctx.smoke else 196)
    list(torch.utils.data.DataLoader((),num_workers=0))
    elapsed=time.monotonic()-state['started']
    record=dict(seed=args.seed,device=args.device,physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),epoch=epoch,
                cumulative_updates=epoch*state['batches'],train_loss=state['loss_sum']/state['batches'],skipped=state['skipped'],
                seconds=time.monotonic()-state['pass_started'],eta_seconds=elapsed/(epoch-state['completed_pass'])*(args.epochs-epoch))
    with (output/'epochs.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
    print(json.dumps(record),flush=True)
    if epoch == args.epochs:
        assert ema is not None and all(torch.isfinite(value).all() for value in ema.module.state_dict().values())
        ck=dict(model=args.model,controls=args.controls,hidden_dim=args.hidden_dim,state_dict=ema.module.state_dict(),
                epoch=epoch,model_kind='ema',selection='fixed_final_pass',conditions=dict(normalization=state['normalization'],
                arguments={key:str(val) if isinstance(val,Path) else val for key,val in vars(args).items()},clock='wall_time_39_to_20',
                native_control=ctx.native,release_sha256=ctx.seal,training_plays=len(state['train_data']),training_updates=record['cumulative_updates']))
        save_atomic(ck,output/'final.pt')
        if ctx.smoke:
            from admission import verify
            verify(state,ctx)
        (output/'complete.json').write_text(json.dumps(dict(**record,release=ctx.seal,final_sha256=digest(output/'final.pt')),indent=2)+'\n')
        (output/'recovery.pt').unlink(missing_ok=True)
    elif not ctx.smoke and epoch % 5 == 0:
        save_atomic(dict(release=ctx.seal,epoch=epoch,model=model.state_dict(),ema=ema.module.state_dict() if ema else None,
                         optimizer=state['optimizer'].state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                         loader=state['generator'].get_state(),python=random.getstate(),numpy=np.random.get_state()),output/'recovery.pt')


def restore(state,ctx):
    if not ctx.resume: return 0,None
    data=torch.load(ctx.output/'recovery.pt',map_location='cpu',weights_only=False);assert data['release']==ctx.seal
    model=state['model']; model.load_state_dict(data['model']);state['optimizer'].load_state_dict(data['optimizer'])
    ema=ctx.trainer.ReferenceEma(model,state['args'].ema_decay) if data['ema'] is not None else None
    if ema: ema.module.load_state_dict(data['ema'])
    state['generator'].set_state(data['loader']);torch.set_rng_state(data['rng']);torch.cuda.set_rng_state(data['cuda'])
    random.setstate(data['python']);np.random.set_state(data['numpy']);return data['epoch'],ema


def main():
    parser=argparse.ArgumentParser();parser.add_argument('seed',type=int,choices=(0,1));parser.add_argument('device',choices=('cpu','cuda'))
    parser.add_argument('stage',choices=('admission','full'));parser.add_argument('--resume',action='store_true');cli=parser.parse_args()
    seal=json.loads((RELEASE/'seal.json').read_text());assert all(digest(RELEASE/name)==value for name,value in seal['files'].items())
    seed=cli.seed;folder=RELEASE/f'seed{seed}';sys.path[:0]=[str(folder/'scripts'),str(folder/'src')]
    import train_leading as trainer
    assert Path(trainer.__file__).resolve().is_relative_to(folder)
    smoke=cli.stage=='admission';cuda=cli.device=='cuda';args=SimpleNamespace(**json.loads((folder/'arguments.json').read_text()))
    assert args.seed==seed and (not cuda or (os.environ['CUDA_VISIBLE_DEVICES']==str(4+seed) and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA A800-SXM4-80GB'))
    assert smoke or cuda
    output=HERE/'runs'/f'{cli.stage}_{cli.device}_{seed}';output.mkdir(parents=True,exist_ok=cli.resume)
    ctx=SimpleNamespace(trainer=trainer,output=output,smoke=smoke,resume=cli.resume,seal=digest(RELEASE/'seal.json'),native=seal['native'][seed]['sha256'])
    args.device='cuda:0' if cuda else 'cpu';args.cache=ROOT/'data/cache/leading_reference';args.normalization=folder/args.normalization;args.output=output
    if smoke: args.epochs,args.ema_start,args.limit_train_plays,args.limit_val_plays=2,1,128,32
    if not smoke:
        for backend,index in [('cpu',0),('cuda',0),('cuda',1)]:
            prior=json.loads((HERE/'runs'/f'admission_{backend}_{index}'/'complete.json').read_text());assert prior['release']==ctx.seal and prior['cumulative_updates']==4
    src=Path(trainer.__file__).read_text();setup=src[src.index('    torch.set_num_threads(args.threads)'):src.index('    training_identity =')]
    loop=src[src.index('    started = time.monotonic()\n    for epoch in range(completed_pass'):src.index('        score, frame = evaluate(model if ema')]
    body='def registered(args,ctx):\n'+setup+'    completed_pass,ema=restore(locals(),ctx)\n    true_release_after_pass=muon_scaler=None\n'+loop+'        end_pass(locals(),ctx)\n'
    trainer.LeadingPlayDataset=install(trainer.LeadingPlayDataset);trainer.restore=restore;trainer.end_pass=end_pass
    exec(compile(body,str(RELEASE/'train.py')+':historical_blocks','exec'),trainer.__dict__)
    print(json.dumps(dict(event='start',pid=os.getpid(),seed=seed,device=args.device,stage=cli.stage,release=ctx.seal)),flush=True)
    trainer.registered(args,ctx)


if __name__ == '__main__': main()
