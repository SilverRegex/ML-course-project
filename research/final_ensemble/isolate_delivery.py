"""Install observation-only read access before independent delivery verification."""
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from isolation import install,runtime_paths,read,require


def main():
    require(sys.flags.isolated and sys.dont_write_bytecode and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
            'Use a fresh CPU python -I -B process')
    run=ROOT/'runtime/final_ensemble';output=run/'delivery/verified';output.mkdir(parents=True,exist_ok=False)
    payload=run/'delivery/payload';allowed=runtime_paths()+[payload,output]
    frozen=run/'source';seal=read(run/'source_seal.json')
    allowed.extend(frozen/name for name in seal['files'])
    allowed.extend(HERE.glob('*.py'));allowed.extend([HERE/'game_folds.json',HERE/'protocol.md',HERE/'selection_protocol.md'])
    allowed.extend([ROOT/'data/cache/leading_reference/manifest.json',ROOT/'data/cache/leading_reference/split.json',
                    run/'normalization/fold_0.json',run/'selection/decision/decision.json'])
    allowed.extend(ROOT/f'data/raw/train/input_2023_w{w:02d}.csv' for w in range(1,19))
    for family in ('native','long','role'):
        for seed in (0,1,2):
            directory=run/'all18'/f'{family}_seed{seed}'
            allowed.extend(directory/name for name in ('final.pt','identity.json','normalization.json','fit.json'))
            if family=='role':allowed.extend(directory/'heads'/name for name in ('moving.pt','player_energy.pt','fit.json'))
    # Importing current common/train is allowed only as code, never their data links.
    allowed.extend((ROOT/'src').glob('*.py'));allowed.extend((ROOT/'scripts').glob('*.py'))
    source_names=seal['files']
    allowed.extend(ROOT/name for name in source_names if name.endswith('.py'))
    abi=install(allowed)
    denied=[ROOT/'data/cache/leading_reference/data.pkl',*(ROOT/f'data/raw/train/output_2023_w{w:02d}.csv' for w in range(1,19))]
    for path in denied:
        try:
            with path.open('rb') as stream:stream.read(1)
        except PermissionError:continue
        raise ValueError('Future label/cache readable during final serving verification')
    import verify_delivery
    verify_delivery.verify(payload,output,precreated=True)
    from common import put,sha
    put(output/'isolation.json',dict(landlock_abi=abi,installed_before_numerical_imports=True,
        denied=[str(p.relative_to(ROOT)) for p in denied],acceptance_sha256=sha(output/'acceptance.json')))


if __name__=='__main__':main()
