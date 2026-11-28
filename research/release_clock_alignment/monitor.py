"""Mirror verified final artifacts without modifying either remote campaign."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.scene_relative_risk import monitor

if __name__ == '__main__':
    monitor.CAMPAIGNS['release_clock_alignment']='release-clock-'
    monitor.main('release_clock_alignment')
