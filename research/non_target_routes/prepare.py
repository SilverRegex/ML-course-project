import time
from data import *
from routes import fit_ridges

def main():
    start=time.monotonic();rows,scenes,meta=source('train');games=np.sort(rows.game_id.unique());order=np.random.default_rng(28119).permutation(games);folds={int(g):i%4 for i,g in enumerate(order)}
    histories=[(k[0],s[1]) for k,s in scenes.items()];models,count=fit_ridges(histories,folds)
    dest=OUT/'runner_ridges.npz';np.savez(dest,models=models,games=order,fold=np.arange(len(order))%4)
    runner_count=sum(len(s[0]) for s in scenes.values()); eligible_count=sum(len(s[0]) for s in scenes.values() if s[1].shape[1]>=4)
    dump(HERE/'prior_receipt.json',dict(protocol_sha256=PROTOCOL,weights_sha256=sha(dest),training=meta,runner_tracks=runner_count,runner_tracks_with_training_cut=eligible_count,
        training_count_per_fold_and_lead=count.tolist(),fold_games={str(i):sorted(g for g,f in folds.items() if f==i) for i in range(4)},seconds=time.monotonic()-start))
    print(f'Prior complete: {runner_count} runner tracks, {count.sum()} supervised rows',flush=True)
if __name__=='__main__':main()
