"""Inference: turn a release-frame feature table into Eq. 4-format predictions.

Serving mirrors the competition gateway: one batch per play, and no access to
post-release tracking. `feats` carries the release-frame row per player
(including its own `frame_id`), `request` lists the (player, frame) pairs to
predict, so the join renames the release frame away first.
"""
import numpy as np
import pandas as pd
import nfl_data as nd

JOIN = nd.PLAYER_KEY


def _joined(feats: pd.DataFrame, request: pd.DataFrame) -> pd.DataFrame:
    nd.validate_frame_keys(request)
    columns = nd.FRAME_KEY + (['id'] if 'id' in request else [])
    req = request[columns].copy()
    if 'id' in req and (req.id.isna().any() or req.id.duplicated().any()):
        raise ValueError('Request id must contain non-null, unique row identifiers')
    req['_request_order'] = np.arange(len(req))
    base = nd.prediction_players(feats).rename(
        columns={'x': 'x0', 'y': 'y0', 'frame_id': 'frame_release'})
    p = req.merge(base, on=JOIN, how='left', sort=False, indicator=True, validate='many_to_one')
    if p['_merge'].ne('both').any():
        raise ValueError('Every request must match a player designated for prediction')
    p = p.sort_values('_request_order', kind='stable').drop(columns=['_request_order', '_merge'])
    return nd.add_forecast_features(p.reset_index(drop=True))


def _prediction_frame(rows, x, y):
    result = pd.DataFrame({'x': np.asarray(x, dtype=np.float32),
                           'y': np.asarray(y, dtype=np.float32)})
    if 'id' in rows:
        result.insert(0, 'id', rows.id.to_numpy())
    if not np.isfinite(result[['x', 'y']].to_numpy()).all():
        raise ValueError('Predicted coordinates must be finite')
    return result


def predict_cv(feats: pd.DataFrame, request: pd.DataFrame) -> pd.DataFrame:
    """Constant velocity, evaluated only at the requested player-frames."""
    p = _joined(feats, request)
    return _prediction_frame(p, p.cv_x, p.cv_y)


def expand_rows(feats: pd.DataFrame, request: pd.DataFrame) -> pd.DataFrame:
    """Feature rows for every requested player-frame (what the GBDT consumes)."""
    return _joined(feats, request)


def predict_xgb(feats: pd.DataFrame, request: pd.DataFrame, models) -> pd.DataFrame:
    """Use each saved model's training categories and selected tree range."""
    import nfl_xgb as nx

    rows = _joined(feats, request)
    cats = nx.categories_from_models(models)
    matrix, _ = nx.design_matrix(rows, cats=cats)
    if rows.empty:
        return _prediction_frame(rows, rows.cv_x, rows.cv_y)
    coordinates = {
        axis: rows['cv_' + axis].to_numpy(np.float32) + nx.predict_residual(models[axis], matrix)
        for axis in ('x', 'y')
    }
    return _prediction_frame(rows, coordinates['x'], coordinates['y'])
