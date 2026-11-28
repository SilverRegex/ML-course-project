import numpy as np

from research.pocket_clock.features import describe, passer_features


def test_retreat_recovery_turns_and_target_bearing():
    path = np.array([[0.,0.],[-1,0],[-2,0],[-3,0],[-3,1],[-3,2],[-3,3],[-2,3],[-1,3],[0,3]])
    actual = passer_features(path, np.array([0,10]))
    np.testing.assert_allclose(actual, [0,3,3,3,0,3,9,6,10,0,2,np.pi,3,0,-3], atol=1e-12)


def test_control_blind_to_passer_history_and_motion_interactions():
    time = np.arange(10)*.1
    history = np.zeros((3,10,2))
    history[0] = [40,20]
    history[1] = np.stack((42+2*time, 30+time), axis=1)
    history[2] = np.stack((43-time, 30-.5*time), axis=1)
    roles = np.array(['Passer','Targeted Receiver','Defensive Coverage'])
    requested = np.array([False,True,True])
    def encode(xy):
        return describe(xy,[53,34],roles,requested,20,1)
    before, straight, _ = encode(history)
    history[0, :, 1] += np.arange(-9, 1)
    after, rollout, axes = encode(history)
    np.testing.assert_equal(before, after)
    np.testing.assert_equal(straight[:,1], 0)
    np.testing.assert_allclose(rollout[:,1], 9)
    np.testing.assert_allclose(rollout[:,15:19], 9*np.array([[2,1,2,1],[-1,-.5,2,1]]))
    mirrored = history.copy()
    mirrored[:,:,1] = 53.3-history[:,:,1]
    permutation = [2,1,0]
    mirror_static, mirror_path, mirror_axes = describe(mirrored[permutation],[53,53.3-34],roles[permutation],
                                                        requested[permutation],20,1)
    np.testing.assert_allclose(after, mirror_static[::-1], atol=1e-12)
    np.testing.assert_allclose(rollout, mirror_path[::-1], atol=1e-12)
    np.testing.assert_equal(mirror_axes, axes*[1,-1])


def test_minimal_or_stationary_paths():
    for count in (2,4,8):
        xy = np.zeros((count,2))
        np.testing.assert_array_equal(passer_features(xy,xy[0]),np.zeros(15))
    tiny = np.array([[0,0],[-.02,0],[-.04,0],[-.06,0],[-.06,.02],[-.06,.04],[-.06,.06]])
    np.testing.assert_equal(passer_features(tiny, [3,0])[10:12], [0,0])


def test_compressed_regression_has_identical_loss_differences():
    rng = np.random.default_rng(92)
    sizes = np.array([1,11,23])
    starts = sizes.cumsum()-sizes
    time = np.concatenate([np.arange(1,h+1)*.1 for h in sizes]); basis = time**2/(1+time)
    residual = rng.normal(size=(len(time),2)); a,b = rng.normal(size=(2,len(sizes),2))
    weight = np.add.reduceat(basis**2, starts)
    target = np.add.reduceat(residual*basis[:,None], starts, axis=0)/weight[:,None]
    def frames(coef):
        return np.square(residual - basis[:,None]*np.repeat(coef,sizes,axis=0)).sum()
    def reduced(coef):
        return (weight[:,None]*np.square(target-coef)).sum()
    np.testing.assert_allclose(frames(a)-frames(b),reduced(a)-reduced(b),rtol=2e-14)
