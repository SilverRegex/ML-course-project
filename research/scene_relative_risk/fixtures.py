import torch

def tiny_batch():
    return dict(dynamic=torch.randn(1,3,20,10),static=torch.zeros(1,3,12),player_mask=torch.ones(1,3,dtype=torch.bool),history_mask=torch.ones(1,20,dtype=torch.bool),requested_player_mask=torch.tensor([[True,True,False]]),forecast_horizon=torch.tensor([8]))
