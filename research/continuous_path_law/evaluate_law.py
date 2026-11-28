"""Independent NumPy integration of the continuous player marginals."""
import numpy as np
import pandas as pd
from scipy.stats import qmc

from common import check, release


def basis(points):
    standardized = (2*points-1)*np.sqrt(3)
    return np.column_stack((standardized, standardized.prod(axis=1)))


def check_moments(mean, loading, tracks, start):
    nodes, weights = np.polynomial.legendre.leggauss(3)
    grid = (np.stack(np.meshgrid(nodes,nodes,indexing='ij'),-1).reshape(-1,2)+1)/2
    probability = np.outer(weights,weights).ravel()/4
    random = basis(np.random.default_rng(1943).uniform(size=(65536,2)))
    reports = []
    for index in (0,len(tracks)//2,len(tracks)-1):
        row = tracks.iloc[index]
        horizon = int(row.horizon)
        section = slice(start[index],start[index]+horizon)
        loc = mean[section].ravel()
        scale = loading[section].transpose(0,2,1).reshape(-1,3)
        analytic = scale @ scale.T
        quadrature = loc + basis(grid) @ scale.T
        grid_mean = probability @ quadrature
        grid_cov = (quadrature-grid_mean).T @ ((quadrature-grid_mean)*probability[:,None])
        sampled = loc + random @ scale.T
        sample_mean = sampled.mean(axis=0)
        sample_cov = np.cov(sampled,rowvar=False,ddof=0)
        quad_mean_error = float(abs(grid_mean-loc).max())
        quad_cov_error = float(abs(grid_cov-analytic).max())
        sample_mean_sd = float(np.max(abs(sample_mean-loc)/np.sqrt(np.maximum(np.diag(analytic),1e-22))))
        sample_cov_ratio = float(np.linalg.norm(sample_cov-analytic)/max(np.linalg.norm(analytic),1e-22))
        check(quad_mean_error < 1e-12 and quad_cov_error < 1e-11 and sample_mean_sd < .025 and sample_cov_ratio < .04, 'Fitted law moment check')
        reports.append(dict(key=[int(row[name]) for name in release.KEYS[:3]],horizon=horizon,
                            quadrature_mean_max_yards=quad_mean_error,quadrature_covariance_max_square_yards=quad_cov_error,
                            iid_mean_max_standard_deviations=sample_mean_sd,iid_covariance_relative_frobenius_error=sample_cov_ratio))
    return dict(iid_draws=65536,iid_seed=1943,gauss_legendre_order_per_axis=3,tracks=reports)


def integrate(frame, truth, mean, loading, mean_only):
    tracks = frame.loc[frame.frame_id.eq(1)].reset_index(drop=True)
    horizon = tracks.horizon.to_numpy()
    start = np.cumsum(horizon)-horizon
    check(np.array_equal(np.repeat(tracks[release.KEYS[:3]].to_numpy(),horizon,axis=0),frame[release.KEYS[:3]]) and
          np.array_equal(np.arange(len(frame))-np.repeat(start,horizon)+1,frame.frame_id), 'Player trajectory order')
    loading = loading.astype(np.float64)
    moments = check_moments(mean,loading,tracks,start)
    residual = mean-truth
    packed = np.concatenate((residual[:,None,:],loading),axis=1)
    gram = np.add.reduceat(np.einsum('rkc,rjc->rkj',packed,packed),start,axis=0)/(2*horizon[:,None,None])
    def distance(coefficients):
        return np.sqrt(np.maximum(0,gram.reshape(len(gram),16) @ np.einsum('sk,sj->kjs',coefficients,coefficients).reshape(16,-1)))
    estimates = {128:[],256:[]}
    for scramble in range(8101,8105):
        pair = qmc.Sobol(d=4, scramble=True, seed=scramble).random_base2(8)
        first, second = [np.column_stack((np.ones(len(pair)),basis(points))) for points in np.split(pair,2,axis=1)]
        values = .5*(distance(first)+distance(second)-distance(first-second))
        for index in (0,len(tracks)//2,len(tracks)-1):
            region = slice(start[index],start[index]+horizon[index])
            explicit = lambda matrix: np.sqrt((np.einsum('sk,hkc->shc',matrix,packed[region])**2).mean(axis=(1,2)))
            np.testing.assert_allclose(values[index],.5*(explicit(first)+explicit(second)-explicit(first-second)),atol=5e-13,rtol=2e-12)
        for budget in estimates:
            estimates[budget].append(values[:,:budget].mean(axis=1))
    pooled = {budget:np.average(values,axis=1,weights=horizon) for budget,values in estimates.items()}
    track_score = np.mean(estimates[256],axis=0)
    point = np.sqrt(np.add.reduceat(((mean_only-truth)**2).sum(1),start)/(2*horizon))
    game = pd.DataFrame(dict(game_id=tracks.game_id,rows=horizon,continuous=horizon*track_score,mean_only_mass=horizon*point)).groupby('game_id').sum()
    variance = np.square(loading).sum(1)
    track_variance = np.add.reduceat(variance.sum(1),start)/(2*horizon)
    details = dict(scrambles=[8101,8102,8103,8104],pairs_per_scramble=256,pooled_by_scramble=pooled[256].tolist(),
                   scramble_standard_error=float(np.std(pooled[256],ddof=1)/2),nested_128_mean=float(pooled[128].mean()),
                   nested_128_minus_256=float(pooled[128].mean()-pooled[256].mean()),tracks=len(tracks),
                   rms_coordinate_sd=float(np.sqrt(variance.mean())),minimum_track_rms_sd=float(np.sqrt(track_variance.min())),
                   interaction_fraction_of_variance=float(np.square(loading[:,2]).sum()/variance.sum()),moment_check=moments)
    return game, details
