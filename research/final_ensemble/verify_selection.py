"""Recompute sealed selection scores and constrained fits independently.

This verifier does not call the producer's scoring or coefficient routines and
does not change the predeclared selection or any model.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import RUN, KEYS, read, put, sha, require


def verify():
    directory = RUN/'selection/decision'
    decision = read(directory/'decision.json')
    points = pd.read_parquet(directory/'outer_predictions.parquet')
    prepared = pd.read_parquet(RUN/'selection/prepared/oof.parquet')
    require(points[KEYS+['x','y']].equals(prepared[KEYS+['x','y']]),
            'Scored keys or labels differ from sealed prepared rows')
    for name, digest in decision['output_files'].items():
        require(sha(directory/name) == digest, 'Changed sealed decision output')
    truth = points[['x','y']].to_numpy()
    names = list(decision['primary']['rmse_yards'])
    grouped = points.groupby(['fold','game_id'], sort=True)
    games = grouped.size().rename('rows').reset_index()
    values = [2*games.rows.to_numpy()]
    scores = {}
    maximum = 0.
    for name in names:
        residual = points[[name+'_x',name+'_y']].to_numpy()-truth
        sse = pd.Series(np.square(residual).sum(1),index=points.index)
        per_game = sse.groupby([points.fold,points.game_id], sort=True).sum().to_numpy()
        values.append(per_game)
        scores[name] = float(np.sqrt(per_game.sum()/(2*len(points))))
        maximum = max(maximum,abs(scores[name]-decision['primary']['rmse_yards'][name]))
    matrix = np.column_stack(values)
    rng = np.random.default_rng(0)
    totals = np.zeros((2000,len(names)+1))
    for _, group in games.groupby('fold',sort=True):
        data = matrix[group.index]
        totals += data[rng.integers(len(data),size=(2000,len(data)))].sum(1)
    draws = np.sqrt(totals[:,1:]/totals[:,:1])
    baseline = names.index('fallback')
    for index,name in enumerate(names):
        expected = decision['primary']['comparisons'][name]
        limits = np.quantile(draws[:,baseline]-draws[:,index],[.025,.975])
        actual = [scores['fallback']-scores[name],*limits]
        reference = [expected['improvement_yards'],expected['ci95_low_yards'],expected['ci95_high_yards']]
        maximum = max(maximum,float(np.max(np.abs(np.array(actual)-reference))))
        require(int((matrix[:,index+1]<matrix[:,baseline+1]).sum()) == expected['games_won'],
                'Whole-game win count differs')
    require(maximum<2e-12,'Independent coordinate-pooled score or whole-game interval differs')

    def predictions(frame,view):
        original = np.stack([frame[[f+'_x',f+'_y']].to_numpy() for f in ('native','long','role')],1)
        if view=='reflection_average':
            mirror = np.stack([frame[[f+'_flip_x',f+'_flip_y']].to_numpy() for f in ('native','long','role')],1)
            original = .5*(original+mirror)
        return original

    checked_fits = 0
    weight_error = 0.
    prior = np.array([.25,.25,.5])
    for split in [*decision['outer_splits'],dict(
            fit_games=decision['final_learned_fit']['fitting_games'],held_games=[],
            selected_view=decision['selected_view'],inner=decision['final_learned_fit']['inner'],
            selected_ridge=decision['final_learned_fit']['ridge'],weights=decision['final_learned_fit']['weights'])]:
        fitting=set(split['fit_games']);held=set(split['held_games'])
        require(not fitting&held and (not held or fitting|held==set(points.game_id)),
                'Outer game membership differs')
        inner_errors = {float(r):0. for r in split['inner']['ridge_grid']}
        all_x = predictions(prepared,split['selected_view'])
        all_y = prepared[['x','y']].to_numpy()
        requests=[]
        for inner in split['inner']['splits']:
            require(set(inner['fit_games']).isdisjoint(inner['held_games']) and
                    set(inner['fit_games'])|set(inner['held_games'])==fitting,
                    'An inner fit includes an outer-held game')
            for ridge, weights in inner['weights_by_ridge'].items():
                requests.append((inner['fit_games'],float(ridge),weights))
                mask=prepared.game_id.isin(inner['held_games']).to_numpy()
                point=np.einsum('nfc,f->nc',all_x[mask],weights)
                inner_errors[float(ridge)]+=float(np.square(point-all_y[mask]).sum())
        requests.append((split['fit_games'],split['selected_ridge'],split['weights']))
        expected_inner=split['inner']['coordinate_rmse_yards']
        n=int(prepared.game_id.isin(fitting).sum())
        for ridge,error in inner_errors.items():
            require(abs(np.sqrt(error/(2*n))-expected_inner[str(ridge)])<2e-12,
                    'Inner pooled ridge evaluation differs')
        best=min(expected_inner.values())
        selected=max(float(k)for k,v in expected_inner.items()if v<=best+1e-12)
        require(selected==split['selected_ridge'],'Selected ridge differs from frozen tie rule')
        for fitgames,ridge,expected in requests:
            mask=prepared.game_id.isin(fitgames).to_numpy()
            residual=(all_x[mask]-all_y[mask,None]).transpose(0,2,1).reshape(-1,3)
            gram=residual.T@residual/len(residual)
            objective=lambda w:float(w@gram@w+ridge*np.square(w-prior).sum())
            gradient=lambda w:2*gram@w+2*ridge*(w-prior)
            fit=minimize(objective,prior,jac=gradient,bounds=[(0.,1.)]*3,
                         constraints=[dict(type='eq',fun=lambda w:w.sum()-1.,jac=lambda w:np.ones(3))],
                         method='SLSQP',options=dict(ftol=1e-14,maxiter=100))
            require(fit.success,'Independent simplex optimization did not converge')
            weight_error=max(weight_error,float(np.max(np.abs(fit.x-expected))))
            require(abs(objective(fit.x)-objective(np.asarray(expected)))<1e-11,
                    'Independent constrained regression objective differs')
            checked_fits+=1
    require(weight_error<2e-6,'Independent regression coefficients differ')
    put(RUN/'selection/verification.json',dict(accepted=True,rows=len(points),games=len(games),
        paired_comparisons=len(names),maximum_score_or_interval_error_yards=maximum,
        independent_simplex_fits=checked_fits,maximum_weight_difference=weight_error,
        decision_sha256=sha(directory/'decision.json'),source_sha256=sha(Path(__file__)),
        method='Direct keyed residual sums, independent whole-game draws and SciPy constrained optimization',
        selection_changed=False))
    print('Independent selection audit passed',len(points),'rows;',checked_fits,'constrained fits',flush=True)


if __name__=='__main__':verify()
