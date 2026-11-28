"""Post-freeze observation-only description; not an optimization or score gate."""
import numpy as np

from common import HOME,check,check_freeze,write
from model import histories
from raw import release


def describe():
    freeze=check_freeze();roster,files=release.roster('validation');sums=np.zeros(5);count=short=long=short_rows=long_rows=0;max_delta=0.
    for week,group in roster.groupby('week'):
        observed=release.raw_table('input',week,group,files)
        for _,_,play in release.observed_plays(observed,group):
            receiver,=np.flatnonzero(play.roles=='Targeted Receiver');values=histories(play.motion[...,:2],play.ball,receiver,np.zeros(4),np.ones(4))
            if play.motion.shape[1]<=20:
                check(not values[...,4:].any(),'Short history has detail');short+=1;short_rows+=play.targets*play.horizon;continue
            long+=1;long_rows+=play.targets*play.horizon
            measured=values[:len(play.ids),:,4:8].astype('float64');proxy=values[:len(play.ids),:,8:].astype('float64');count+=measured.size
            sums+=np.array([measured.sum(),proxy.sum(),np.square(measured).sum(),np.square(proxy).sum(),(measured*proxy).sum()]);max_delta=max(max_delta,float(np.abs(measured-proxy).max()))
    first,second,first_sq,second_sq,cross=sums/count
    check(short+long==1559 and short_rows+long_rows==62758,'Observation roster mismatch')
    write(HOME/'input_description.json',dict(freeze=freeze,observations_only=True,short_plays=short,long_plays=long,short_requested_rows=short_rows,long_requested_rows=long_rows,
          long_description='All active observed players, last 20 native frames, 4 physical relative-coordinate channels, including coarse knots',long_coordinate_count=count,
          long_measured_rms_yards=float(np.sqrt(first_sq)),long_proxy_rms_yards=float(np.sqrt(second_sq)),long_difference_rms_yards=float(np.sqrt(first_sq+second_sq-2*cross)),
          long_measured_proxy_correlation=float((cross-first*second)/np.sqrt((first_sq-first**2)*(second_sq-second**2))),long_max_abs_difference_yards=max_delta))


if __name__=='__main__':describe()
