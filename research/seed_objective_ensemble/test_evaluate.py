"""The Gaussian is a fourth physical member, not a second family with half weight."""
import numpy as np
import pytest
from evaluate import four_mean


def test_equal_member_weights_and_dispersion():
    roles=np.arange(18.,dtype=float).reshape(3,3,2);g=np.full((3,2),-12.);y=np.arange(6.).reshape(3,2)
    pt,variance=four_mean(roles,g);np.testing.assert_array_equal(pt,(roles[0]+roles[1]+roles[2]+g)/4)
    assert not np.allclose(pt,(roles.mean(0)+g)/2)
    assert np.mean([np.mean((m-y)**2) for m in [*roles,g]])-np.mean((pt-y)**2)==pytest.approx(variance)
    with pytest.raises(ValueError): four_mean(roles[:2],g)
    with pytest.raises(ValueError): four_mean(roles,g*np.nan)
