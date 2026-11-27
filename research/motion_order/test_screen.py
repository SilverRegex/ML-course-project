import numpy as np

from screen import pair_order


def test_movement_order_not_endpoint():
    runner = np.array([[0.,0.],[0.,2.],[0.,2.]])
    defender = np.array([[0.,0.],[0.,0.],[1.,0.]])
    a=pair_order(defender,runner); b=pair_order(defender[::-1],runner[::-1])
    np.testing.assert_allclose(a,[0,-1/3,0,0]); np.testing.assert_allclose(b,-a)
    np.testing.assert_array_equal(pair_order(defender+7,runner-4),a)
    np.testing.assert_array_equal(pair_order(2*defender,defender),np.zeros(4))


def test_stationary_and_single_frame_fallback():
    np.testing.assert_array_equal(pair_order(np.zeros((2,2)),np.ones((2,2))),np.zeros(4))
    np.testing.assert_array_equal(pair_order(np.ones((1,2)),np.zeros((1,2))),np.zeros(4))
