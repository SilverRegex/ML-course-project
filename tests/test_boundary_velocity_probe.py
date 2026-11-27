import numpy as np
import pandas as pd
import pytest

from probe_boundary_velocity import correct


def inputs():
    return pd.DataFrame([dict(game_id=1, play_id=2, nfl_id=3, x=4., y=2., s=3., dir=90., num_frames_output=6)])


def trajectory():
    return pd.DataFrame([dict(game_id=1, play_id=2, nfl_id=3, frame_id=i, pred_x=4., pred_y=2.) for i in range(1, 7)])


def test_correction_uses_raw_clockwise_heading_and_has_compact_support():
    adjusted = correct(trajectory().iloc[::-1], inputs())
    np.testing.assert_allclose(adjusted.pred_x, [4.192, 4.216, 4.144, 4.048, 4., 4.], atol=1e-12)
    np.testing.assert_allclose(adjusted.pred_y, 2.)


def test_matching_boundary_velocity_never_changes_a_curving_forecast():
    f = trajectory()
    f.loc[0, 'pred_x'] = 4.3
    f.loc[2:, 'pred_y'] += 2.
    np.testing.assert_allclose(correct(f, inputs())[['pred_x', 'pred_y']], f[['pred_x', 'pred_y']], atol=1e-12)


def test_refuses_silently_missing_late_request():
    with pytest.raises(ValueError, match='horizon'):
        correct(trajectory().iloc[:-1], inputs())
