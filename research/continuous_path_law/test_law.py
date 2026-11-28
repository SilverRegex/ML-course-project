import numpy as np
import torch

from model import PathLaw, draws, expected_offset, loss_for


def test_exact_moments_and_continuum():
    generator = torch.Generator().manual_seed(12)
    curves = torch.randn(7,4,2, generator=generator, dtype=torch.float64)
    nodes, weights = np.polynomial.legendre.leggauss(3)
    uniforms = torch.cartesian_prod(torch.tensor(nodes), torch.tensor(nodes))
    probability = torch.tensor(np.outer(weights,weights).ravel()/4)
    paths = draws(curves, uniforms).flatten(1)
    mean = probability @ paths
    torch.testing.assert_close(mean, expected_offset(curves).flatten(), rtol=0, atol=2e-15)
    loading = curves[:,1:,:].transpose(-1,-2).reshape(-1,3)
    torch.testing.assert_close((paths-mean).T @ ((paths-mean)*probability[:,None]), loading @ loading.T)
    for budget in (7,577):
        sampled = draws(curves, 2*torch.rand(budget,2,dtype=curves.dtype,generator=generator)-1)
        assert sampled.unique(dim=0).shape[0] == budget


def test_energy_weighting_independent_reference_and_padding():
    torch.manual_seed(827)
    lengths = torch.tensor([[3,0],[1,2]])
    curves = torch.randn(2,2,3,4,2,dtype=torch.float64)
    target = torch.randn(2,2,3,2,dtype=torch.float64)
    uniforms = 2*torch.rand(2,2,5,4,dtype=torch.float64)-1
    mask = torch.arange(3) < lengths[...,None]
    curves[~mask] = target[~mask] = float('nan')
    curves.requires_grad_()
    exact = torch.zeros((),dtype=curves.dtype)
    for batch, player in torch.nonzero(lengths):
        size = int(lengths[batch,player]); coeff = curves[batch,player,:size].detach().numpy()
        for record in uniforms[batch,player].numpy():
            pair = [coeff[:,0]+np.sqrt(3)*first*coeff[:,1]+np.sqrt(3)*second*coeff[:,2]+3*first*second*coeff[:,3] for first,second in record.reshape(2,2)]
            rms = lambda delta: np.sqrt(np.square(delta).mean())
            truth = target[batch,player,:size].numpy()
            exact += size*(rms(pair[0]-truth)+rms(pair[1]-truth)-rms(pair[0]-pair[1]))/10
    estimated = loss_for('continuous',curves,target,lengths,uniforms)
    torch.testing.assert_close(estimated,exact/lengths.sum())
    estimated.backward()
    assert curves.grad.isfinite().all() and not curves.grad[~mask].count_nonzero()
    assert curves.grad[mask].abs().sum((0,2)).gt(0).all()


def test_initial_mean_and_cuda_update():
    lengths = torch.tensor([[4,1],[2,0]],device='cuda')
    model = PathLaw().cuda()
    features = torch.randn(2,2,269,device='cuda').masked_fill(lengths[...,None]==0,float('nan'))
    curves = model(features,lengths,4)
    assert curves.isfinite().all() and not expected_offset(curves).count_nonzero()
    uniforms = 2*torch.rand(2,2,8,4,device='cuda')-1
    target = torch.ones(2,2,4,2,device='cuda')
    assert loss_for('mean_only',curves,target,lengths).item() == 1.
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0005)
    loss_for('continuous',curves,target,lengths,uniforms).backward()
    assert all(param.grad.isfinite().all() for param in model.parameters())
    optimizer.step()
    assert expected_offset(model(features,lengths,4)).count_nonzero()
