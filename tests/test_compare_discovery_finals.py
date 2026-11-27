import pandas as pd
import pytest

from compare_discovery_finals import BASELINES, compare, read_verified_comparison


def frame(error):
    return pd.DataFrame([dict(game_id=i, play_id=1, nfl_id=5, frame_id=f, x=1., y=2., pred_x=1.+error,
                              pred_y=2.+error) for i in (1, 2) for f in (1, 11)])


def test_requires_practical_gain_against_the_stronger_reference():
    frames = {BASELINES[0]: frame(.49), BASELINES[1]: frame(.47), 'a': frame(.48), 'b': frame(.46)}
    result = compare(frames, ['a', 'b'], require_full=False)
    b, a = result['candidates']
    assert b['candidate'] == 'b' and b['meets_practical_screen'] and not a['meets_practical_screen']
    assert a['comparisons'][BASELINES[1]]['improvement_yards'] == pytest.approx(-.01)
    assert a['comparisons'][BASELINES[0]]['improvement_yards'] == pytest.approx(.01)


@pytest.mark.parametrize('column', ['nfl_id', 'y'])
def test_refuses_different_future_universe_or_labels(column):
    candidate = frame(.4); candidate.loc[0, column] += 1
    with pytest.raises(ValueError, match='differ'):
        compare({BASELINES[0]: frame(.5), BASELINES[1]: frame(.5), 'a': candidate}, ['a'], require_full=False)


def test_no_provisional_promotion_without_both_references(tmp_path):
    assert read_verified_comparison(tmp_path, {BASELINES[0]}, [*BASELINES, 'a'])['shortlist'] == []
