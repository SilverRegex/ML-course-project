"""Analytic checks on the two preregistered residual decoders."""
import importlib.util
from pathlib import Path

import numpy as np
import torch

module_path = Path(__file__).resolve().parents[1] / 'research/phase_decoder/model.py'
spec = importlib.util.spec_from_file_location('dual_clock_phase_decoder', module_path)
phase = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase)


def test_clocks_reproduce_physical_time_or_fraction_with_linear_controls():
    # A clamped cubic spline with Greville-point coefficients reproduces u exactly.
    knots = np.r_[[0.]*4, np.arange(1,7)/7, [1.]*4]
    weights = torch.tensor([np.mean(knots[j+1:j+4]) for j in range(1,10)], dtype=torch.float32)
    physical = phase.spline_table('physical') @ weights
    arrival = phase.spline_table('arrival') @ weights
    steps = torch.arange(1,49,dtype=torch.float32)
    for length in (1, 8, 12, 24, 48):
        torch.testing.assert_close(physical[length-1], steps/48)
        torch.testing.assert_close(arrival[length-1], (steps/length).clamp(max=1))
    torch.testing.assert_close(arrival[7,3], arrival[23,11])
    assert physical[7,3] < physical[23,11]
    torch.testing.assert_close(phase.spline_table('arrival')[-1],phase.spline_table('physical')[-1],rtol=0,atol=0)


def test_zero_correction_then_distinct_trajectory_from_identical_weights():
    x = torch.ones(2,269)
    h = torch.tensor([8,24])
    physical, arrival = phase.PhaseDecoder('physical'), phase.PhaseDecoder('arrival')
    arrival.load_state_dict(physical.state_dict(),strict=True)
    assert sum(p.numel() for p in physical.parameters()) == sum(p.numel() for p in arrival.parameters()) == 36882
    for head in (physical,arrival):
        delta,_ = head(x,h)
        assert torch.count_nonzero(delta)==0
        with torch.no_grad():
            head.output.bias[-2:].copy_(torch.tensor([3.,-2.]))
    physical_path,_ = physical(x,h)
    arrival_path,_ = arrival(x,h)
    torch.testing.assert_close(arrival_path[[0,1],h-1],torch.tensor([[3.,-2.],[3.,-2.]]))
    assert torch.count_nonzero(physical_path[[0,1],h-1])==0
