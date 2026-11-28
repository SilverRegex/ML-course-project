import numpy as np

from research.route_clock_serving.predictor import time_landmarks


def test_common_fractional_times_and_normalization():
    ticks=np.arange(27,dtype=np.float32);positions=np.stack((np.column_stack((ticks,2*ticks)),np.column_stack((3*ticks,40-ticks))))
    times=np.arange(20)*26/19;ball=np.array([100,30]);center=np.array([1,2,3,4]);scale=np.array([2,3,4,5]);features=time_landmarks(positions,ball,1,center,scale)
    expected=np.column_stack((100-times,30-2*times,2*times,40-3*times));np.testing.assert_allclose(features[0],(expected-center)/scale,atol=2e-6)
    np.testing.assert_allclose(features[1,:,2:],np.broadcast_to(-center[2:]/scale[2:],(20,2)),atol=1e-7);assert not features[2:].any()


def test_truncation_and_padding():
    rng=np.random.default_rng(281001);tracks=rng.normal(size=(3,53,2)).astype('float32');ball=np.array([2.5,6]);center=np.ones(4);scale=np.ones(4)*2
    def encode(data):return time_landmarks(data,ball,2,center,scale)
    np.testing.assert_array_equal(encode(tracks),encode(tracks[:,-39:]));short=encode(tracks[:,-2:]);assert not short[:,:18].any() and not short[3:].any()
    np.testing.assert_allclose(short[:3,-1,:2],(ball-tracks[:,-1]-1)/2,atol=2e-7)
