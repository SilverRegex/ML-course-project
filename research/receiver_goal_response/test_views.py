import numpy as np
import pandas as pd
from research.receiver_goal_response.predict import cue,views
from research.receiver_goal_response.score import triangle_dist2,constrained_reference


def test_cap_and_directions_with_scrambled_requests():
    class Echo:
        def predict(self,req,obs):return pd.DataFrame(np.tile(obs[['ball_land_x','ball_land_y']].iloc[0],(len(req),1))+np.array([6.,8.]))
    df=pd.DataFrame(dict(nfl_id=[5,6],player_role=['Defensive Coverage','Targeted Receiver'],num_frames_output=[2,2],ball_land_x=15.,ball_land_y=20.));req=pd.DataFrame(dict(nfl_id=[6,5,5,6],frame_id=[2,1,2,1]));b,p,m,s,r=views(Echo(),req,df);assert s==10 and r.tolist()==[True,False,False,True];np.testing.assert_allclose((p-b)[~r],np.tile([2.4,3.2],(2,1)));np.testing.assert_allclose(p+m,2*b);np.testing.assert_array_equal(p[r],b[r]);assert df.ball_land_x.eq(15.).all();np.testing.assert_equal(cue(np.zeros(2),np.zeros(2))[0],0)


def test_triangle_interior_edge_point_and_line():
    a=np.zeros((4,2));b=np.array([[1.,0],[1,0],[0,0],[1,2]]);c=np.array([[0.,1],[0,1],[0,0],[-1,-2]]);y=np.array([[.2,.3],[1,1],[3,4],[2,4]]);sq,deg=triangle_dist2(y,a,b,c);np.testing.assert_allclose(sq,[0,.5,25,5]);assert deg.tolist()==[False,False,True,True]


def test_tiny_convex_hull_does_not_stop_at_initial_weights():
    a=np.array([25.,33.]);b=a+[.0001,0.];c=a+[0.,.0001];y=a+[.001,-.001]
    np.testing.assert_allclose(constrained_reference(y,a,b,c),np.square(y-b).sum(),rtol=1e-11,atol=1e-16)
