"""Run one isolated fit or forecast stage using the verified upstream implementation."""
import argparse
from functools import partial
from pathlib import Path
import sys
from common import ROOT,ENERGY,OUT,read,require,verify_code


def run(action,folder):
    verify_code()
    require(folder.resolve().is_relative_to(OUT),'Output outside the owned area')
    b=read(folder/'inputs.json')
    sys.path.insert(0,str(ENERGY))
    import release_data as d
    role=Path(b['role']);head=Path(b['moving']);archive=Path(b['archive'])
    # The supplier class binds its default file paths at definition. Supply both
    # files explicitly and retain its checksum and strict model-state checks.
    d.serving.ROLE_PATH,d.serving.HEAD_PATH=role,head
    d.serving.ROLE_SHA,d.serving.HEAD_SHA=b['role_sha256'],b['moving_sha256']
    d.serving.RoleCorridorPredictor=partial(d.serving.RoleCorridorPredictor,role_path=role,readout_path=head)
    if action=='fit':
        from research.role_corridor_energy import fit
        # Before training enforce a read allowlist with only training-week raw
        # input/output, metadata, the pilot configuration pins and frozen weights.
        from research.role_corridor_energy.forecast import seal
        allowed=[d.SPLIT,d.MANIFEST,role,head,ENERGY/'protocol.md',ENERGY/'fit.py',ENERGY/'release_data.py',
                 ROOT/'research/joint_energy_decoder/result.json',ROOT/'research/joint_energy_decoder/scene.py',
                 ROOT/'src/nfl_primary_path_scores.py',Path(d.serving.__file__),ROOT/'research/flight_corridor/features.py',
                 ROOT/'src/nfl_role_decomposition.py',folder,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),
                 Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]
        allowed.extend(ROOT/f'data/raw/train/{kind}_2023_w{w:02d}.csv' for kind in ('input','output') for w in range(1,17))
        # Initialize optimizer internals before the OS read policy (lazy torch imports).
        import torch
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))],lr=.0005)
        seal(allowed)
        for file in (archive, ROOT/'data/raw/train/output_2023_w17.csv',ROOT/'data/raw/train/output_2023_w18.csv',ROOT/'data/cache/leading_reference/data.pkl'):
            try: file.open('rb').close()
            except PermissionError: pass
            else: raise ValueError(f'Training read boundary failed: {file}')
        fit.fit(folder/'fit')
    else:
        from research.role_corridor_energy import forecast
        forecast.ARCHIVE=archive
        forecast.predict(folder/'fit',folder/'release')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('fit','forecast'));p.add_argument('folder',type=Path);a=p.parse_args();run(a.action,a.folder)
