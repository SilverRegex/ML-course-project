"""Different seed errors can cancel exactly without any change in each seed's risk."""
import numpy as np
import pandas as pd
from score import ARMS, statistics


def test_complementary_errors_and_game_weighting():
    meta=pd.DataFrame(dict(week=[17,17,17,18],game_id=[1,1,1,2],frame_id=[11]*4,player_role=['Defensive Coverage']*4))
    y=np.zeros((4,2)); xy=np.ones((3,len(ARMS),4,2));xy[:,0]=0;xy[0,0,:3]=1;xy[1,0,:3]=-1
    r,g=statistics(meta,xy,y)
    assert r['ensemble_scores']['moving']['all']==0 and r['ensemble_scores']['original_champion']['all']==1
    assert r['individual_scores']['moving'][0]['all']==np.sqrt(3/4) and r['diversity_yd2']['moving']==.5
    assert r['paired']['moving_vs_original_champion']['ci95_yards']==[1,1]
    assert r['paired']['moving_vs_moving_seed0']['games_won']==1 and list(g.rows)==[3,1]
