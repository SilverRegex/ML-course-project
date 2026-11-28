"""Mirror verified final artifacts without modifying either remote campaign."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.scene_relative_risk import monitor

if __name__ == '__main__':
    monitor.CAMPAIGNS['temporal_error_sharing']='temporal-sharing-'
    monitor.main('temporal_error_sharing')

    # main() returns only after verified mirroring, not after remote completion alone.
    from research.trajectory_verification.verify import verify, FAMILIES
    FAMILIES['temporal_error_sharing'] = ('share', ('direct','cumulative'))
    from research.energy_seed_mean.evaluate import dump
    dump(Path(__file__).resolve().parents[2]/'runtime/temporal_error_sharing/monitor/raw_verification.json',verify('temporal_error_sharing'))
