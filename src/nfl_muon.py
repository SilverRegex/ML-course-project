"""Single-device Muon + AdamW control for PyTorch 2.6; no trainer integration.

Algorithm adapted from KellerJordan/Muon, commit
64560829f70a216f8263ea8ae0fefeac8b451d36, muon.py SHA256
2479665a90124f62e4df557816665851ca317e42fcfda2af1da02c1f44ab5f3d.
Official PyTorch v2.9.1 _muon.py was consulted for algorithm/scaling semantics.
FP32 orthogonalization is the default local control; BF16 is explicit opt-in.
This does not reproduce the unavailable fifth-place author's optimizer recipe.

MIT License
Copyright (c) 2024 Keller Jordan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


PROVENANCE = {
    'author_commit': '64560829f70a216f8263ea8ae0fefeac8b451d36',
    'author_source_url': 'https://github.com/KellerJordan/Muon/blob/64560829f70a216f8263ea8ae0fefeac8b451d36/muon.py',
    'author_source_sha256': '2479665a90124f62e4df557816665851ca317e42fcfda2af1da02c1f44ab5f3d',
    'author_license_sha256': '8c8d17398ecce3dd3fcb1bb77b5d268a427f8250f364ac655c9b38df5b693f6b',
    'pytorch_commit': 'd38164a545b4a4e4e0cf73ce67173f70574890b6',
    'pytorch_source_url': 'https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/torch/optim/_muon.py',
    'pytorch_source_sha256': 'abaa98c693e0ece4f9143a6bdc49496c9c317d81b6af40939c0a197583492097',
    'documentation_url': 'https://docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html',
    'license': 'MIT; Keller Jordan notice retained in this module',
}
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def _finite_number(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')


def _ns_options(steps, dtype, eps):
    if type(steps) is not int or not 1 <= steps < 100:
        raise ValueError('ns_steps must be an integer in 1..99')
    if dtype not in ('float32', 'bfloat16'):
        raise ValueError('ns_dtype must be float32 or bfloat16')
    _finite_number(eps, 'ns_eps', positive=True)


@torch.no_grad()
def newton_schulz(matrix: Tensor, *, steps=5, dtype='float32', eps=1e-7) -> Tensor:
    """Five-step quintic approximate polar update; returns FP32 in original shape.

    Transpose tall matrices so the Gram matrix uses the shorter axis. Normalize
    by max(norm, eps), computing the norm via max-absolute scaling to avoid
    overflow for finite FP32 inputs. Singular values are NOT forced to one:
    these optimized quintic coefficients produce approximate orthogonalization.
    Exact arithmetic preserves rank; finite precision can perturb numerical
    rank. Zero inputs stay zero. Inputs are not mutated.
    """
    _ns_options(steps, dtype, eps)
    if (not isinstance(matrix, Tensor) or matrix.ndim != 2 or min(matrix.shape) < 1
            or not matrix.is_floating_point() or matrix.is_complex()):
        raise ValueError('Orthogonalization requires a nonempty real floating 2D matrix')
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        x = matrix.detach().float().clone()
        if not torch.isfinite(x).all():
            raise ValueError('Matrix must be finite and representable in FP32')
        magnitude = x.abs().amax()
        if magnitude == 0:
            return x
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.T
        x = x / magnitude
        scaled_norm = x.norm()
        x = x / scaled_norm
        # Evaluate this scalar ratio in Python's double precision. Computing
        # eps / magnitude in FP32 can overflow its intermediate reciprocal for
        # subnormal inputs even when the normalized result is representable.
        epsilon_scale = min(1.0, magnitude.item() / eps * scaled_norm.item())
        x = x * epsilon_scale
        if dtype == 'bfloat16':
            x = x.bfloat16()
        a, b, c = NS_COEFFICIENTS
        for _ in range(steps):
            gram = x @ x.T
            polynomial = b * gram + c * (gram @ gram)
            x = a * x + polynomial @ x
        if transposed:
            x = x.T
        x = x.float()
        if not torch.isfinite(x).all():
            raise FloatingPointError('Newton-Schulz update is nonfinite')
        return x


def matrix_lr_factor(shape, adjustment='original'):
    """Use [out, product(other axes)] before transposition and before scaling."""
    if len(shape) < 2 or min(shape) < 1:
        raise ValueError('Muon weights must have at least two nonempty axes')
    rows, columns = shape[0], math.prod(shape[1:])
    if adjustment == 'original':
        return math.sqrt(max(1.0, rows / columns))
    if adjustment == 'match_rms_adamw':
        return 0.2 * math.sqrt(max(rows, columns))
    raise ValueError('adjustment must be original or match_rms_adamw')


def make_muon_groups(model: nn.Module, *, muon_lr, adamw_lr,
                     muon_weight_decay, adamw_weight_decay, adamw_module_names):
    """Select hidden matrices; caller MUST explicitly identify output-head modules.

    Every trainable parameter is assigned exactly once. All <2D parameters,
    Embedding/EmbeddingBag parameters, names containing 'embed' (including
    learned positional tables), and explicitly excluded module descendants use
    AdamW. Tied parameters use AdamW if ANY alias is excluded. Other >=2D hidden
    tensors use Muon, flattening all axes after the first. This flattening also
    applies to convolution kernels; recurrent gate matrices are not split.
    No guessed output-head naming or global RNG is involved in selection.
    """
    for value, name in ((muon_lr, 'muon_lr'), (adamw_lr, 'adamw_lr'),
                        (muon_weight_decay, 'muon_weight_decay'), (adamw_weight_decay, 'adamw_weight_decay')):
        _finite_number(value, name)
    if isinstance(adamw_module_names, str):
        raise ValueError('adamw_module_names must be an explicit nonempty sequence of module names')
    exclusions = tuple(adamw_module_names)
    modules = dict(model.named_modules(remove_duplicate=False))
    if not exclusions or any(not name or name not in modules for name in exclusions):
        raise ValueError('Explicit output-head/excluded module names must exist in the model')
    embedding_ids = {id(parameter) for module in model.modules()
                     if isinstance(module, (nn.Embedding, nn.EmbeddingBag))
                     for parameter in module.parameters()}
    aliases, parameters = {}, {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if parameter.requires_grad:
            aliases.setdefault(id(parameter), []).append(name)
            parameters[id(parameter)] = parameter
    groups = {True: {'params': [], 'param_names': [], 'name': 'muon', 'use_muon': True,
                     'lr': muon_lr, 'weight_decay': muon_weight_decay},
              False: {'params': [], 'param_names': [], 'name': 'adamw', 'use_muon': False,
                      'lr': adamw_lr, 'weight_decay': adamw_weight_decay}}
    for identity, names in aliases.items():
        parameter = parameters[identity]
        excluded = (parameter.ndim < 2 or identity in embedding_ids
                    or any('embed' in name.lower() for name in names)
                    or any(name == module or name.startswith(module + '.')
                           for name in names for module in exclusions))
        groups[not excluded]['params'].append(parameter)
        groups[not excluded]['param_names'].append(names[0])
    return [group for group in groups.values() if group['params']]


class MuonAdamW(Optimizer):
    """One optimizer/state_dict for explicit Muon and AdamW groups on one device.

    Each group requires params, use_muon(bool), lr and weight_decay. FP32 model
    parameters are required; FP16/BF16 forward autocast is supported because it
    leaves parameters FP32. Gradients must be dense, finite and unscaled before
    step. No distributed synchronization, clipping, scheduler or loss is hidden.
    grad=None skips decay, state and update; an explicit zero gradient still
    advances momentum and applies decay, matching standard optimizer semantics.
    Updates/state are staged before committing so numerical rejection cannot
    leave a partially applied step. This requires extra temporary tensor memory.
    """
    def __init__(self, param_groups, *, momentum=0.95, nesterov=True,
                 ns_steps=5, ns_dtype='float32', ns_eps=1e-7,
                 adjustment='original', betas=(0.9, 0.999), eps=1e-8):
        _finite_number(momentum, 'momentum')
        if momentum >= 1 or type(nesterov) is not bool:
            raise ValueError('momentum must be <1 and nesterov must be bool')
        _ns_options(ns_steps, ns_dtype, ns_eps)
        matrix_lr_factor((1, 1), adjustment)
        if len(betas) != 2:
            raise ValueError('AdamW betas must have two values')
        for beta in betas:
            _finite_number(beta, 'AdamW beta')
            if beta >= 1:
                raise ValueError('AdamW betas must be <1')
        _finite_number(eps, 'AdamW eps', positive=True)
        defaults = dict(momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        ns_dtype=ns_dtype, ns_eps=ns_eps, adjustment=adjustment,
                        betas=tuple(betas), eps=eps)
        super().__init__(param_groups, defaults)

    def add_param_group(self, param_group):
        group = dict(param_group)
        if type(group.get('use_muon')) is not bool or 'lr' not in group or 'weight_decay' not in group:
            raise ValueError('Every group requires explicit use_muon, lr and weight_decay')
        _finite_number(group['lr'], 'group lr')
        _finite_number(group['weight_decay'], 'group weight_decay')
        if group['lr'] * group['weight_decay'] > 1:
            raise ValueError('lr*weight_decay must be <=1')
        group['params'] = list(group['params'])
        for parameter in group['params']:
            if parameter.dtype != torch.float32 or not parameter.numel():
                raise ValueError('Hybrid optimizer requires nonempty FP32 parameters')
            if group['use_muon'] and parameter.ndim < 2:
                raise ValueError('Muon group contains a nonmatrix parameter')
        names = group.get('param_names')
        if names is not None and (len(names) != len(group['params']) or len(set(names)) != len(names)):
            raise ValueError('param_names must uniquely name every parameter in a group')
        existing = {id(parameter) for current in self.param_groups for parameter in current['params']}
        identities = [id(parameter) for parameter in group['params']]
        if len(set(identities)) != len(identities) or existing.intersection(identities):
            raise ValueError('Parameters must belong to exactly one optimizer group')
        options = {**self.defaults, **group}
        _ns_options(options['ns_steps'], options['ns_dtype'], options['ns_eps'])
        matrix_lr_factor((1, 1), options['adjustment'])
        _finite_number(options['momentum'], 'momentum')
        if options['momentum'] >= 1 or type(options['nesterov']) is not bool:
            raise ValueError('Invalid momentum or Nesterov option')
        if len(options['betas']) != 2:
            raise ValueError('Invalid AdamW betas')
        for beta in options['betas']:
            _finite_number(beta, 'AdamW beta')
            if beta >= 1:
                raise ValueError('Invalid AdamW betas')
        _finite_number(options['eps'], 'AdamW eps', positive=True)
        group['param_shapes'] = [list(parameter.shape) for parameter in group['params']]
        super().add_param_group(group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # Validate ALL gradients before updating any parameter or optimizer state.
        for group in self.param_groups:
            _finite_number(group['lr'], 'group lr')
            _finite_number(group['weight_decay'], 'group weight_decay')
            if group['lr'] * group['weight_decay'] > 1:
                raise ValueError('lr*weight_decay must be <=1')
            for parameter in group['params']:
                if parameter.grad is not None:
                    if parameter.grad.layout != torch.strided or parameter.grad.is_complex():
                        raise ValueError('Dense real gradients are required')
                    if not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError('Nonfinite gradient; unscale/check GradScaler before step')
        pending = []
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad.detach()
                # Reading a missing state through self.state[parameter] would
                # insert it even if a later parameter fails. Clone existing
                # buffers too, keeping the entire step transactional.
                state = {key: value.clone() if isinstance(value, Tensor) else value
                         for key, value in self.state.get(parameter, {}).items()}
                with torch.autocast(device_type=parameter.device.type, enabled=False):
                    if group['use_muon']:
                        if not state:
                            state['momentum_buffer'] = torch.zeros_like(parameter)
                        buffer = state['momentum_buffer']
                        buffer.lerp_(gradient, 1 - group['momentum'])
                        update = gradient.lerp(buffer, group['momentum']) if group['nesterov'] else buffer
                        update = newton_schulz(update.reshape(parameter.shape[0], -1),
                                               steps=group['ns_steps'], dtype=group['ns_dtype'], eps=group['ns_eps'])
                        update = update.reshape_as(parameter)
                        factor = matrix_lr_factor(parameter.shape, group['adjustment'])
                    else:
                        if not state:
                            state.update(step=0, exp_avg=torch.zeros_like(parameter),
                                         exp_avg_sq=torch.zeros_like(parameter))
                        state['step'] += 1
                        beta1, beta2 = group['betas']
                        state['exp_avg'].lerp_(gradient, 1 - beta1)
                        state['exp_avg_sq'].mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                        if not torch.isfinite(state['exp_avg']).all() or not torch.isfinite(state['exp_avg_sq']).all():
                            raise FloatingPointError('AdamW moment overflow; inspect gradient magnitudes')
                        first = state['exp_avg'] / (1 - beta1 ** state['step'])
                        second = state['exp_avg_sq'] / (1 - beta2 ** state['step'])
                        update = first / (second.sqrt() + group['eps'])
                        factor = 1.0
                    if not torch.isfinite(update).all():
                        raise FloatingPointError('Optimizer update overflow; inspect gradient magnitudes')
                    candidate = parameter.detach().clone()
                    candidate.mul_(1 - group['lr'] * group['weight_decay'])
                    candidate.add_(update, alpha=-group['lr'] * factor)
                    if not torch.isfinite(candidate).all():
                        raise FloatingPointError('Parameter update overflow; inspect learning rates and magnitudes')
                    pending.append((parameter, candidate, state))
        for parameter, candidate, state in pending:
            parameter.copy_(candidate)
            current = self.state[parameter]
            for key, value in state.items():
                if isinstance(value, Tensor) and key in current:
                    current[key].copy_(value)
                else:
                    current[key] = value
        return loss

    def load_state_dict(self, state_dict):
        incoming = state_dict.get('param_groups', [])
        if len(incoming) != len(self.param_groups):
            raise ValueError('Resume optimizer group count differs')
        for saved, current in zip(incoming, self.param_groups, strict=True):
            for name in ('use_muon', 'param_shapes', 'param_names'):
                if saved.get(name) != current.get(name):
                    raise ValueError(f'Resume parameter selection/order differs: {name}')
        super().load_state_dict(state_dict)

    def conditions(self):
        """JSON-safe exact groups/shapes/effective rates, for the parent run log."""
        return {'optimizer': type(self).__name__, 'provenance': dict(PROVENANCE),
                'parameter_dtype': 'float32', 'ns_coefficients': list(NS_COEFFICIENTS),
                'groups': [{**{key: value for key, value in group.items() if key != 'params'},
                            'parameter_count': sum(parameter.numel() for parameter in group['params']),
                            'effective_lrs': [group['lr'] * matrix_lr_factor(parameter.shape, group['adjustment'])
                                              if group['use_muon'] else group['lr'] for parameter in group['params']]}
                           for group in self.param_groups]}
