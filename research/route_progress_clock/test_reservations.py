import pytest
from research.route_progress_clock.device_policy import blocked_slots


def test_peer_may_select_any_reserved_card_until_every_job_is_assigned():
    assert blocked_slots({1,2,7},{'a':'complete','b':'pending'},{'a':1},set())=={1,2,7}
    assert blocked_slots({1,2,7},{'a':'complete','b':'running'},{'a':1,'b':2},{'a'})=={1,2}
    assert blocked_slots({1,2,7},{'a':'complete','b':'running'},{'a':1,'b':2},set())=={2}
    with pytest.raises(ValueError):blocked_slots({1,2},{'a':'failed'},{'a':1},set())
    with pytest.raises(ValueError):blocked_slots({1,2},{'a':'running'},{'a':3},set())
