"""Compare leading-method reconstructions under one numerical training recipe."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.utils.data import DataLoader

from nfl_leading_dataset import LeadingPlayDataset, leading_collate, reference_rows
from nfl_leading_objectives import leading_objective
from nfl_reference_predict import _load_reference
from nfl_sequence import sha256
from nfl_training_state import save_training_state, load_training_state, restore_training_state
from nfl_exploration_common import observation_inputs, request_mask
from run_leading_experiments import Job, training_source_hashes
from train_neural import set_seed, atomic_json
import train_champion_reference as reference_runner
reference_runner.torch = torch
ReferenceEma = reference_runner.ReferenceEma


def pass_grad_scaler(optimizer_kind, device, precision, previous=None, *, scaler_factory=None):
    """Muon retains one scaler across passes/resume; legacy recreates each pass."""
    if optimizer_kind == 'muon_adamw' and previous is not None:
        return previous
    factory = torch.amp.GradScaler if scaler_factory is None else scaler_factory
    return factory('cuda', init_scale=1024.,
                   enabled=torch.device(device).type == 'cuda' and precision == 'float16')


def reconcile_uncommitted_artifacts(output, completed_pass):
    """Quarantine only post-commit artifacts before explicit state continuation.

    A complete state and selection have already been verified by the caller.
    Nothing is deleted and no live process may call this concurrently.
    """
    state = output / 'training_state'
    candidates = []
    for path in (state / 'selected').glob('pass_*'):
        suffix = path.name.removeprefix('pass_')
        if suffix.isdigit() and int(suffix) > completed_pass:
            candidates.append(path)
    for path in state.glob('pass_*.pt'):
        suffix = path.stem.removeprefix('pass_')
        if suffix.isdigit() and int(suffix) > completed_pass:
            candidates.append(path)
    candidates.extend(path for path in state.glob('*.partial') if path.is_file())
    if not candidates:
        return
    archive = output / 'uncommitted_recovery' / str(time.time_ns())
    for path in candidates:
        if path.is_symlink():
            raise ValueError('Refuse symlink in uncommitted training state')
    for path in candidates:
        target = archive / path.relative_to(state)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)


def reconcile_epoch_log(output, completed_pass):
    path = output / 'epochs.jsonl'
    lines = path.read_text().splitlines()
    committed = []
    for index, line in enumerate(lines):
        try:
            value = json.loads(line)
        except ValueError:
            if index != len(lines) - 1 or len(committed) < completed_pass:
                raise ValueError('Invalid committed/interior epoch log')
            break
        if value['pass'] <= completed_pass:
            committed.append(value)
    if [v['pass'] for v in committed] != list(range(1, completed_pass + 1)):
        raise ValueError('Committed training pass log is incomplete or duplicated')
    if len(committed) != len(lines):
        archive = output / f'uncommitted_epoch_log_{time.time_ns()}.jsonl'
        archive.write_text(path.read_text())
        partial = path.with_suffix('.recovery.partial')
        partial.write_text('\n'.join(json.dumps(v) for v in committed) + '\n')
        partial.replace(path)


def apply_optimizer_update(model, optimizer, scaler, *, optimizer_kind, device,
                           precision, clip_norm, ema=None):
    """Unscale/clip/update; Muon fails before clipping on any nonfinite gradient.

    Legacy operation order and skipped-step EMA behavior remain unchanged.
    Return the original preclip norm and whether GradScaler lowered its scale.
    """
    scaler.unscale_(optimizer)
    muon = optimizer_kind == 'muon_adamw'
    if muon:
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f'Nonfinite Muon unscaled gradient: {name}')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
    if (muon or torch.device(device).type == 'cpu' or precision != 'float16') and not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite unscaled gradients')
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skipped = int(scaler.get_scale() < previous_scale)
    if muon and skipped:
        raise FloatingPointError('Muon optimizer step was skipped; refusing EMA/update continuation')
    if ema is not None:
        ema.update(model)
    return norm, skipped


def make_model(name, hidden_dim=128, **controls):
    if name == 'champion':
        from nfl_champion import ChampionModel
        return ChampionModel()
    if name == 'target_interaction':
        from nfl_target_interaction import TargetInteractionModel
        return TargetInteractionModel(hidden_dim=hidden_dim, **controls)
    if name == 'spatiotemporal':
        from nfl_spatiotemporal import SpatioTemporalModel
        return SpatioTemporalModel(hidden_dim=hidden_dim, **controls)
    if name == 'coarse_to_fine':
        from nfl_coarse_to_fine import CoarseToFineModel
        return CoarseToFineModel(hidden_dim=hidden_dim, **controls)
    if name == 'selective':
        from nfl_selective import SelectiveTrajectoryModel
        return SelectiveTrajectoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'recurrent_delta':
        from nfl_recurrent_delta import RecurrentDeltaModel
        return RecurrentDeltaModel(hidden_dim=hidden_dim, **controls)
    if name == 'rope_recurrent':
        from nfl_rope_recurrent import RoPERecurrentModel
        return RoPERecurrentModel(hidden_dim=hidden_dim, **controls)
    if name == 'dual_auxiliary':
        from nfl_dual_auxiliary import DualAuxiliaryModel
        return DualAuxiliaryModel(hidden_dim=hidden_dim, **controls)
    if name == 'dynamic_relations':
        from nfl_dynamic_relations import DynamicRelationsModel
        return DynamicRelationsModel(hidden_dim=hidden_dim, **controls)
    if name == 'geometric':
        from nfl_geometric import GeometricTrajectoryModel
        return GeometricTrajectoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'probabilistic':
        from nfl_probabilistic import ProbabilisticTrajectoryModel
        return ProbabilisticTrajectoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'generative':
        from nfl_generative import GenerativeTrajectoryModel
        return GenerativeTrajectoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'path':
        from nfl_path_models import PathTrajectoryModel
        return PathTrajectoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'engineered':
        from nfl_engineered import EngineeredTrajectoryModel
        return EngineeredTrajectoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'parallel_relations':
        from nfl_parallel_relations import ParallelRelationsModel
        return ParallelRelationsModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_encoder':
        from nfl_discovery_encoder import DiscoveryEncoderModel
        return DiscoveryEncoderModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_relations':
        from nfl_discovery_relations import DiscoveryRelationsModel
        return DiscoveryRelationsModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_geometry':
        from nfl_discovery_geometry import DiscoveryGeometryModel
        return DiscoveryGeometryModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_generative':
        from nfl_discovery_generative import DiscoveryGenerativeModel
        return DiscoveryGenerativeModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_path':
        from nfl_discovery_paths import DiscoveryPathModel
        return DiscoveryPathModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_intent':
        from nfl_discovery_intent import DiscoveryIntentModel
        return DiscoveryIntentModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_history':
        from nfl_discovery_history import DiscoveryHistoryModel
        return DiscoveryHistoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_receiver_response':
        from nfl_receiver_response import ReceiverResponseModel
        return ReceiverResponseModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_champion_proxy':
        from nfl_proxy_champion import ChampionProxyModel
        return ChampionProxyModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_role_decomposition':
        from nfl_role_decomposition import RoleDecompositionModel
        return RoleDecompositionModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_active_roster':
        from nfl_active_roster import ActiveRosterChampion
        return ActiveRosterChampion(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_motion_frame':
        from nfl_motion_frame import MotionFrameModel
        return MotionFrameModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_route_clock':
        from nfl_route_clock import RouteClockModel
        return RouteClockModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_landmark_dropout':
        from nfl_landmark_dropout import LandmarkDropoutModel
        return LandmarkDropoutModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_temporal_sharing':
        from nfl_temporal_sharing import TemporalSharingModel
        return TemporalSharingModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_release_clock':
        from nfl_release_clock import ReleaseClockModel
        return ReleaseClockModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_motion_goal':
        from nfl_motion_goal import MotionGoalModel
        return MotionGoalModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_scene_risk':
        from nfl_scene_risk import SceneRiskModel
        return SceneRiskModel(hidden_dim=hidden_dim, **controls)
    if name == 'discovery_pass_frame':
        from nfl_pass_frame import PassFrameModel
        return PassFrameModel(hidden_dim=hidden_dim, **controls)
    raise ValueError(f'Unknown model: {name}')


def validate_training_family(model, loss, mean_mse_weight, device,
                             beta_nll_beta=None, auxiliary_nll_weight=None):
    """Reject unsupported objectives/backends before allocating a run directory."""
    if loss == 'dual_auxiliary' and model != 'dual_auxiliary':
        raise ValueError('Dense auxiliary loss requires the matching multi-head model')
    if model == 'dual_auxiliary' and loss == 'gaussian':
        raise ValueError('Dual-path model has placeholder variance fields; use physical objectives')
    if loss in ('probabilistic', 'generative') and model != loss:
        raise ValueError('Distribution/generative objective requires its matching model')
    if model == 'generative' and loss != 'generative':
        raise ValueError('Distribution/generative models require their declared objectives')
    if loss == 'discovery' and not model.startswith('discovery_'):
        raise ValueError('Discovery objective requires a discovery model')
    if model.startswith('discovery_') and loss != 'discovery':
        raise ValueError('Discovery model requires its declared objective')
    if model == 'probabilistic' and loss not in ('probabilistic', 'physical_mse'):
        raise ValueError('Distribution model requires its likelihood or explicit physical mean-only control')
    if model in ('geometric', 'path') and loss not in ('physical_mse', 'temporal_huber'):
        raise ValueError('This exploration model has compatibility fields; use a physical point objective')
    if not math.isfinite(mean_mse_weight) or mean_mse_weight < 0:
        raise ValueError('mean-mse-weight must be finite and nonnegative')
    if mean_mse_weight and loss != 'probabilistic':
        raise ValueError('mean-mse-weight applies only to the probabilistic objective')
    risk_objective = loss in ('beta_nll', 'physical_mse_aux')
    if risk_objective and model in ('dual_auxiliary', 'geometric', 'path', 'probabilistic', 'generative'):
        raise ValueError('Mean-risk Gaussian auxiliary controls require real variance/auxiliary heads')
    if loss == 'beta_nll':
        if (isinstance(beta_nll_beta, bool) or not isinstance(beta_nll_beta, (int, float))
                or not math.isfinite(beta_nll_beta) or not 0 <= beta_nll_beta <= 1):
            raise ValueError('beta_nll requires an explicit beta in [0,1]')
    elif beta_nll_beta is not None:
        raise ValueError('beta-nll-beta applies only to beta_nll')
    if risk_objective:
        if (isinstance(auxiliary_nll_weight, bool) or not isinstance(auxiliary_nll_weight, (int, float))
                or not math.isfinite(auxiliary_nll_weight) or auxiliary_nll_weight < 0):
            raise ValueError('Mean-risk objectives require an explicit nonnegative auxiliary-nll-weight')
    elif auxiliary_nll_weight is not None:
        raise ValueError('auxiliary-nll-weight applies only to the named mean-risk controls')
    if torch.device(device).type not in ('cpu', 'cuda'):
        raise ValueError('Trajectory training supports CPU or CUDA devices')


def compute_training_objective(model, data, *, family, kind, mean_mse_weight=0.,
                               delta_yards=.5, time_decay=.03, noise_generator=None,
                               precision='float16', beta_nll_beta=None, auxiliary_nll_weight=None):
    """Keep model observations separate from supervised loss and request checks."""
    if family.startswith('discovery_') or family in ('dynamic_relations', 'geometric', 'probabilistic', 'generative', 'path', 'engineered', 'parallel_relations'):
        expected = request_mask(observation_inputs(data), model.horizon)
        mask = data['target_mask']
        if mask.shape != expected.shape or mask.dtype != torch.bool or mask.device != expected.device or not torch.equal(mask, expected):
            raise ValueError('target_mask must exactly match the explicit forecast request')
    device_type = data['dynamic'].device.type
    if precision not in ('float16', 'bfloat16', 'float32'):
        raise ValueError('Unknown forward precision')
    autocast_dtype = torch.bfloat16 if precision == 'bfloat16' else torch.float16
    with torch.autocast(device_type=device_type, dtype=autocast_dtype,
                        enabled=device_type == 'cuda' and precision != 'float32'):
        if kind in ('generative', 'discovery'):
            components = model.training_objective(data, generator=noise_generator)
        else:
            prediction = model(observation_inputs(data))
    if kind not in ('generative', 'discovery'):
        if kind == 'probabilistic':
            from nfl_probabilistic import probabilistic_objective
            components = probabilistic_objective(prediction, data, mean_mse_weight=mean_mse_weight,
                                                mean_mse_space='physical')
        elif kind in ('beta_nll', 'physical_mse_aux'):
            from nfl_mean_risk import beta_nll_objective, physical_mse_objective
            if auxiliary_nll_weight is None or (kind == 'beta_nll' and beta_nll_beta is None):
                raise ValueError('Mean-risk objective coefficients must be explicit')
            if kind == 'beta_nll':
                components = beta_nll_objective(prediction, data, beta=beta_nll_beta,
                                                primary_weight=.2, auxiliary_weight=auxiliary_nll_weight,
                                                time_decay=time_decay)
            else:
                components = physical_mse_objective(prediction, data, primary_weight=1.,
                                                    auxiliary_weight=auxiliary_nll_weight,
                                                    time_decay=time_decay)
        else:
            components = leading_objective(prediction, data, kind=kind,
                                           delta_yards=delta_yards, time_decay=time_decay)
    if not isinstance(components, dict) or 'loss' not in components:
        raise ValueError('Training objective must return named scalar components including loss')
    for name, value in components.items():
        if not isinstance(value, torch.Tensor) or value.ndim != 0 or not torch.isfinite(value):
            raise FloatingPointError(f'Nonfinite or nonscalar training component: {name}')
    return components


def evaluate(model, loader, dataset, device):
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.RNNBase):
            module.flatten_parameters()
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: value.to(device) for key, value in observation_inputs(batch).items()}
            mean = model(inputs)['mean'].float().cpu().numpy()
            if mean.shape != (len(batch['index']), 22, 48, 2) or not np.isfinite(mean).all():
                raise ValueError('Invalid validation output shape or coordinates')
            predictions.extend(mean)
    frame = reference_rows(dataset, predictions)
    selected_plays = set(dataset.frame.game_play_id)
    expected_rows = sum(item['o_data'].shape[0] * item['o_data'].shape[1]
                        for play, item in dataset.data.items() if play in selected_plays)
    if len(frame) != expected_rows:
        raise ValueError('Validation does not cover every future key')
    score = float(np.sqrt(np.square(frame[['pred_x', 'pred_y']].to_numpy(dtype=np.float64)
                                   - frame[['x', 'y']].to_numpy(dtype=np.float64)).mean()))
    return score, frame


def set_training_pass(dataset, epoch, true_release_after_pass=None):
    """Set augmentation before each fresh loader iterator, including the first resumed pass."""
    dataset.epoch = epoch
    if true_release_after_pass is not None:
        dataset.source.frame_shift_rate = (
            dataset.configuration.frame_shift_rate if epoch <= true_release_after_pass else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=['champion', 'target_interaction', 'spatiotemporal',
                                          'coarse_to_fine', 'selective', 'recurrent_delta',
                                          'rope_recurrent', 'dual_auxiliary', 'dynamic_relations',
                                          'geometric', 'probabilistic', 'generative', 'path',
                                          'engineered', 'parallel_relations', 'discovery_encoder',
                                          'discovery_relations', 'discovery_geometry', 'discovery_generative',
                                          'discovery_path', 'discovery_intent', 'discovery_history',
                                          'discovery_receiver_response', 'discovery_champion_proxy',
                                          'discovery_role_decomposition', 'discovery_pass_frame', 'discovery_scene_risk', 'discovery_motion_goal', 'discovery_release_clock', 'discovery_temporal_sharing', 'discovery_landmark_dropout', 'discovery_route_clock', 'discovery_motion_frame', 'discovery_active_roster'], required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/cache/leading_reference'))
    parser.add_argument('--normalization', type=Path, help='Verified training-only normalization contract')
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--ema-start', type=int, default=30)
    parser.add_argument('--ema-decay', type=float, default=0.9995)
    parser.add_argument('--loss', choices=['gaussian', 'temporal_huber', 'physical_mse', 'dual_auxiliary',
                                         'probabilistic', 'generative', 'beta_nll', 'physical_mse_aux', 'discovery'], default='gaussian')
    parser.add_argument('--beta-nll-beta', type=float, help='Required explicit detached variance exponent for beta_nll')
    parser.add_argument('--auxiliary-nll-weight', type=float, help='Required explicit Gaussian auxiliary coefficient for mean-risk controls')
    parser.add_argument('--mean-mse-weight', type=float, default=0., help='Explicit point-mean MSE weight for probability-distribution training')
    parser.add_argument('--huber-delta-yards', type=float, default=0.5)
    parser.add_argument('--time-decay', type=float, default=0.03)
    parser.add_argument('--optimizer', choices=['radam', 'adamw', 'muon_adamw'], default='radam')
    parser.add_argument('--precision', choices=['float16', 'bfloat16', 'float32'], default='float16')
    parser.add_argument('--muon-learning-rate', type=float)
    parser.add_argument('--adamw-module-names', type=json.loads)
    parser.add_argument('--ns-dtype', choices=['float32', 'bfloat16'], default='float32')
    parser.add_argument('--learning-rate', type=float, default=5e-4)
    parser.add_argument('--transformer-learning-rate', type=float)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--clip-norm', type=float, default=200.)
    parser.add_argument('--scheduler', choices=['constant', 'cosine'], default='constant')
    parser.add_argument('--minimum-learning-rate', type=float, default=1e-5)
    parser.add_argument('--controls', type=json.loads, default={})
    parser.add_argument('--limit-train-plays', type=int)
    parser.add_argument('--limit-val-plays', type=int)
    parser.add_argument('--true-release-after-pass', type=int, default=argparse.SUPPRESS,
                        help='Disable training frame shifts after this many passes (0 starts at true release)')
    parser.add_argument('--progress-seconds', type=float, default=30)
    parser.add_argument('--resume', action='store_true', help='Restore the complete committed end-of-pass state in --output')
    parser.add_argument('--stop-after-pass', type=int, help='Save complete state and stop at this pass; intended for controlled interruptions')
    args = parser.parse_args()
    if args.model == 'discovery_pass_frame' and args.normalization is None:
        raise ValueError('PassFrame requires a training-only --normalization contract')
    true_release_after_pass = getattr(args, 'true_release_after_pass', None)
    if true_release_after_pass is not None and true_release_after_pass < 0:
        raise ValueError('true_release_after_pass must be a nonnegative integer')
    if min(args.epochs, args.batch_size, args.threads) <= 0 or args.workers < 0:
        raise ValueError('Invalid training dimensions')
    positive = (args.learning_rate, args.clip_norm, args.huber_delta_yards,
                args.minimum_learning_rate)
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        raise ValueError('Learning rates, Huber delta and gradient cap must be positive and finite')
    if not 0 <= args.ema_decay < 1 or args.ema_start < 0:
        raise ValueError('Invalid EMA conditions')
    if any(not math.isfinite(value) or value < 0 for value in (args.weight_decay, args.time_decay)):
        raise ValueError('Weight/time decay must be nonnegative and finite')
    validate_training_family(args.model, args.loss, args.mean_mse_weight, args.device,
                             args.beta_nll_beta, args.auxiliary_nll_weight)
    if args.optimizer == 'muon_adamw':
        if args.muon_learning_rate is None or not math.isfinite(args.muon_learning_rate) or args.muon_learning_rate <= 0:
            raise ValueError('Muon requires an explicit positive muon-learning-rate')
        if (not isinstance(args.adamw_module_names, list) or not args.adamw_module_names
                or any(not isinstance(name, str) or not name for name in args.adamw_module_names)):
            raise ValueError('Muon requires an explicit nonempty JSON list of AdamW output modules')
        if args.transformer_learning_rate is not None:
            raise ValueError('Muon grouping and separate Transformer learning rate are independent recipes')
    elif args.muon_learning_rate is not None or args.adamw_module_names is not None:
        raise ValueError('Muon options require the muon_adamw optimizer')
    if args.stop_after_pass is not None and not 1 <= args.stop_after_pass <= args.epochs:
        raise ValueError('stop-after-pass must lie within the training budget')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Run must remain inside workspace')
    if args.resume:
        if not (output / 'training_state/latest.json').is_file():
            raise ValueError('Complete training state is required; best.pt alone cannot resume optimization')
    else:
        output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    cache_path = args.cache / 'data.pkl'
    manifest = json.loads((args.cache / 'manifest.json').read_text())
    if sha256(cache_path) != manifest['cache_sha256']:
        raise ValueError('Shared cache checksum mismatch')
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)  # Locally built and checksum-verified only.
    source = ROOT / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
    reference, config = _load_reference(source)
    normalization = None
    if args.normalization:
        import fit_leading_normalization
        normalization = fit_leading_normalization.load_contract(args.normalization, cache_sha256=manifest['cache_sha256'])
        fit_leading_normalization.verify_cache_binding(normalization, cache)
        reference = fit_leading_normalization.apply_normalization(reference, normalization)
    if json.loads(json.dumps(dict(config))) != cache['source_configuration']:
        raise ValueError('Cache and source configuration disagree')
    train, validation = cache['training'], cache['validation']
    if args.limit_train_plays:
        train = train.head(args.limit_train_plays)
    if args.limit_val_plays:
        validation = validation.head(args.limit_val_plays)
    history_options = {'include_route_history': True} if args.model == 'discovery_route_clock' else {}
    train_data = LeadingPlayDataset(reference, config, train, cache['data'], train=True, seed=args.seed, **history_options)
    val_data = LeadingPlayDataset(reference, config, validation, cache['data'], **history_options)
    generator = torch.Generator().manual_seed(args.seed)
    options = {'batch_size': args.batch_size, 'num_workers': args.workers,
               'collate_fn': leading_collate, 'pin_memory': device.type == 'cuda'}
    train_loader = DataLoader(train_data, shuffle=True, drop_last=True, generator=generator, **options)
    val_loader = DataLoader(val_data, shuffle=False, drop_last=False, **options)
    if not len(train_loader) or not len(val_loader):
        raise ValueError('Empty train/validation loader')
    model = make_model(args.model, hidden_dim=args.hidden_dim, **args.controls).to(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    parameters = list(model.parameters())
    parameter_groups = None
    if args.transformer_learning_rate is not None:
        if (not math.isfinite(args.transformer_learning_rate) or
                args.transformer_learning_rate <= 0):
            raise ValueError('Transformer learning rate must be positive and finite')
        attention_ids = {id(parameter) for module in model.modules()
                         if isinstance(module, (torch.nn.MultiheadAttention,
                                                torch.nn.TransformerEncoderLayer))
                         for parameter in module.parameters()}
        if not attention_ids:
            raise ValueError('Transformer rate requested for a model without attention parameters')
        parameter_groups = [
            {'params': [parameter for parameter in parameters if id(parameter) not in attention_ids],
             'lr': args.learning_rate, 'name': 'remaining'},
            {'params': [parameter for parameter in parameters if id(parameter) in attention_ids],
             'lr': args.transformer_learning_rate, 'name': 'attention'},
        ]
        parameter_groups = [group for group in parameter_groups if group['params']]
    optimizer_parameters = parameters if parameter_groups is None else parameter_groups
    if args.optimizer == 'muon_adamw':
        from nfl_muon import MuonAdamW, make_muon_groups
        groups = make_muon_groups(model, muon_lr=args.muon_learning_rate, adamw_lr=args.learning_rate,
                                  muon_weight_decay=args.weight_decay, adamw_weight_decay=args.weight_decay,
                                  adamw_module_names=args.adamw_module_names)
        optimizer = MuonAdamW(groups, ns_dtype=args.ns_dtype)
    else:
        optimizer_class = torch.optim.RAdam if args.optimizer == 'radam' else torch.optim.AdamW
        optimizer_options = {'decoupled_weight_decay': True} if args.optimizer == 'radam' else {}
        optimizer = optimizer_class(optimizer_parameters, lr=args.learning_rate,
                                    weight_decay=args.weight_decay, **optimizer_options)
    if args.scheduler == 'cosine' and args.minimum_learning_rate > min(group['lr'] for group in optimizer.param_groups):
        raise ValueError('Minimum cosine rate exceeds an initial parameter-group rate')
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.minimum_learning_rate)
        if args.scheduler == 'cosine' else None)
    training_identity = {
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                      if key not in ('output', 'resume', 'stop_after_pass', 'progress_seconds')},
        'cache_sha256': manifest['cache_sha256'],
        'source_sha256': training_source_hashes(Path(__file__).resolve(), jobs=[
            Job(name='identity', model=args.model, optimizer=args.optimizer,
                loss=args.loss, controls=args.controls,
                normalization=str(args.normalization) if args.normalization else None)]),
        'dependencies': {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'pandas']},
        'backend': device.type,
    }
    if normalization is not None:
        training_identity['normalization_contract_sha256'] = normalization['contract_sha256']
        training_identity['source_sha256']['scripts/fit_leading_normalization.py'] = sha256(ROOT / 'scripts/fit_leading_normalization.py')
    conditions = {'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                  'git_status': subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).splitlines(),
                  'cache_sha256': manifest['cache_sha256'], 'cache_manifest': manifest,
                  'normalization': normalization,
                  # Retain every selected execution dependency, including EMA,
                  # checkpoint/launcher helpers and the pinned notebook source.
                  # Existing src-wide snapshots are retained for review.
                  'source_sha256': {
                      **training_identity['source_sha256'],
                      **{str(path.relative_to(ROOT)): sha256(path)
                         for path in [Path(__file__), *sorted((ROOT / 'src').glob('*.py'))]}},
                  'training_plays': len(train), 'validation_plays': len(validation),
                  'training_target_rows': len(train_data.source.valid_df),
                  'validation_target_rows': len(val_data.source.valid_df),
                  'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
                  'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'dependencies': {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'pandas']},
                  'precision': (f'{args.precision} CUDA forward, FP32 validation; TF32 disabled; deterministic math attention'
                                if device.type == 'cuda' else 'FP32 CPU training/validation; deterministic algorithms'),
                  'training_identity': training_identity,
                  'loss': {'discovery': 'Model-declared point/auxiliary research objective; all scalar components logged',
                           'gaussian': '0.2 masked coordinate-mean Gaussian NLL + 0.8 masked auxiliary-coordinate-mean Gaussian NLL',
                           'temporal_huber': 'Position Huber in physical yards, once-weighted time numerator, unweighted valid-coordinate count',
                           'physical_mse': 'Unweighted coordinate-mean squared physical displacement error in yards',
                           'beta_nll': '0.2 detached-variance beta Gaussian primary plus explicit separately weighted Gaussian auxiliary; once-weighted time numerator',
                           'physical_mse_aux': 'Physical coordinate MSE plus explicit separately weighted Gaussian auxiliary; once-weighted time numerator',
                           'probabilistic': 'Declared trajectory-distribution likelihood plus optional physical conditional-mean MSE',
                           'generative': 'Declared conditional flow velocity matching or diffusion noise prediction on the known requested coordinate layout',
                           'dual_auxiliary': 'Physical position Huber plus masked input-pair/endpoint/dense correspondence terms, weights 1/1/0.1/0.1'}[args.loss],
                  'augmentation': 'Source numerics; index/pass-seeded frame shift, rotation, reflection, translation',
                  'optimizer': {'name': args.optimizer, 'learning_rate': args.learning_rate,
                                'muon_learning_rate': args.muon_learning_rate,
                                'adamw_module_names': args.adamw_module_names, 'ns_dtype': args.ns_dtype,
                                'transformer_learning_rate': args.transformer_learning_rate,
                                'weight_decay': args.weight_decay, 'clip_norm': args.clip_norm,
                                'scheduler': args.scheduler, 'minimum_learning_rate': args.minimum_learning_rate,
                                'parameter_groups': [{'name': group.get('name', 'all'), 'lr': group['lr'],
                                                      'parameter_count': sum(item.numel() for item in group['params'])}
                                                     for group in optimizer.param_groups]},
                  'selection': f'Best pooled raw-coordinate temporal validation RMSE; EMA decay {args.ema_decay} after {args.ema_start} passes',
                  'optimizer_skip_policy': ('Muon: persistent scaler across passes/resume; nonfinite unscaled gradients fail before clipping/update; no skipped-step EMA'
                                            if args.optimizer == 'muon_adamw' else
                                            'Reference-compatible FP16 GradScaler: skipped steps counted; EMA still updates each batch'
                                            if args.precision == 'float16' else
                                            'No scaling; nonfinite gradients fail before optimizer update'),
                  'smoke_only': bool(args.limit_train_plays or args.limit_val_plays)}
    # Instantiate persistent state only for Muon; legacy construction timing
    # and per-pass reset remain exactly as before.
    muon_scaler = (pass_grad_scaler(args.optimizer, device, args.precision)
                   if args.optimizer == 'muon_adamw' else None)
    payload = None
    if args.resume:
        payload = load_training_state(output / 'training_state/latest.json', training_identity)
        conditions = json.loads((output / 'conditions.json').read_text())
        if conditions.get('training_identity') != training_identity:
            raise ValueError('Original run conditions and committed state disagree')
    else:
        atomic_json(output / 'conditions.json', conditions)
        atomic_json(output / 'split.json', {'training': train.to_dict('records'), 'validation': validation.to_dict('records')})
        for name in conditions['source_sha256']:
            target = output / 'source' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    print(json.dumps({key: conditions[key] for key in ['training_plays', 'validation_plays', 'parameter_count', 'gpu_name']}), flush=True)
    best, best_pass, ema = float('inf'), 0, None
    completed_pass, prior_elapsed, selection = 0, 0., None
    if payload is not None:
        completed_pass = payload['completed_pass']
        if completed_pass >= args.epochs:
            raise ValueError('Training budget already completed')
        selection = payload['selection']
        if not isinstance(selection, dict):
            raise ValueError('Complete state is missing its immutable selected artifacts')
        for name, record in selection.items():
            path = (output / 'training_state' / record['file']).resolve()
            if not path.is_relative_to((output / 'training_state').resolve()) or sha256(path) != record['sha256']:
                raise ValueError('Selected training-state artifact checksum/path mismatch')
        best, best_pass, prior_elapsed = payload['best_score'], payload['best_pass'], payload['elapsed_seconds']
        scaler_for_restore = pass_grad_scaler(args.optimizer, device, args.precision, muon_scaler)
        ema = restore_training_state(payload, model=model, optimizer=optimizer, scheduler=scheduler,
                                     scaler=scaler_for_restore, ema_factory=ReferenceEma,
                                     generator=generator, include_cuda=device.type == 'cuda')
        for name, record in selection.items():
            shutil.copyfile(output / 'training_state' / record['file'], output / name)
        reconcile_epoch_log(output, completed_pass)
        reconcile_uncommitted_artifacts(output, completed_pass)
        with (output / 'resume_events.jsonl').open('a') as stream:
            stream.write(json.dumps({'event': 'resume', 'completed_pass': completed_pass,
                                     'restored_rng': True, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                                     'at_utc': datetime.now(timezone.utc).isoformat()}) + '\n')
    # Source dataset standardized its auxiliary labels using these four same values.
    motion_frame_scales = (torch.tensor(train_data.auxiliary_std, dtype=torch.float32, device=device)
                           if args.model == 'discovery_motion_frame' else None)
    started = time.monotonic()
    for epoch in range(completed_pass + 1, args.epochs + 1):
        set_training_pass(train_data, epoch, true_release_after_pass)
        if epoch == args.ema_start + 1:
            ema = ReferenceEma(model, args.ema_decay)
        model.train()
        loss_sum, batches, skipped = 0., 0, 0
        component_sums = {}
        pass_started = last_report = time.monotonic()
        scaler = pass_grad_scaler(args.optimizer, device, args.precision, muon_scaler)
        for batch in train_loader:
            data = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            if motion_frame_scales is not None:
                data['auxiliary_std'] = motion_frame_scales
            optimizer.zero_grad(set_to_none=True)
            # Local transport RNG is reproducible by experiment/pass/batch.
            noise_generator = (torch.Generator(device='cpu').manual_seed(
                args.seed * 1_000_000_000 + epoch * 1_000_000 + batches)
                if args.loss == 'generative' or args.model == 'discovery_landmark_dropout' else None)
            components = compute_training_objective(
                model, data, family=args.model, kind=args.loss,
                mean_mse_weight=args.mean_mse_weight, delta_yards=args.huber_delta_yards,
                time_decay=args.time_decay, noise_generator=noise_generator, precision=args.precision,
                beta_nll_beta=args.beta_nll_beta, auxiliary_nll_weight=args.auxiliary_nll_weight)
            loss = components['loss']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss pass={epoch} batch={batches}')
            scaler.scale(loss).backward()
            norm, step_skipped = apply_optimizer_update(
                model, optimizer, scaler, optimizer_kind=args.optimizer,
                device=device, precision=args.precision, clip_norm=args.clip_norm, ema=ema)
            skipped += step_skipped
            batches += 1
            loss_sum += float(loss.detach())
            for name, value in components.items():
                if name != 'loss':
                    component_sums[name] = component_sums.get(name, 0.) + float(value.detach())
            if time.monotonic() - last_report >= args.progress_seconds:
                print(json.dumps({'event': 'training_progress', 'pass': epoch, 'batch': batches,
                                  'total_batches': len(train_loader), 'loss': loss_sum / batches,
                                  'skipped_optimizer_steps': skipped}), flush=True)
                last_report = time.monotonic()
        score, frame = evaluate(model if ema is None else ema.module, val_loader, val_data, device)
        learning_rates = [group['lr'] for group in optimizer.param_groups]
        if scheduler is not None:
            scheduler.step()
        if score < best:
            best, best_pass = score, epoch
            selected = model if ema is None else ema.module
            torch.save({'state_dict': selected.state_dict(), 'conditions': conditions,
                        'model': args.model, 'controls': args.controls, 'hidden_dim': args.hidden_dim,
                        'epoch': epoch, 'rmse_yards': score, 'model_kind': 'live' if ema is None else 'ema'}, output / 'best.pt')
            frame.to_parquet(output / 'validation_predictions.parquet', index=False)
            selected_directory = output / 'training_state/selected' / f'pass_{epoch:06d}'
            selected_directory.mkdir(parents=True, exist_ok=False)
            selection = {}
            for name in ('best.pt', 'validation_predictions.parquet'):
                selected_path = selected_directory / name
                shutil.copyfile(output / name, selected_path)
                selection[name] = {'file': str(selected_path.relative_to(output / 'training_state')),
                                   'sha256': sha256(selected_path)}
        elapsed = prior_elapsed + time.monotonic() - started
        record = {'pass': epoch, 'total_passes': args.epochs, 'validation_rmse_yards': score,
                  'best_rmse_yards': best, 'best_pass': best_pass, 'train_loss': loss_sum / batches,
                  'pass_seconds': time.monotonic() - pass_started, 'elapsed_seconds': elapsed,
                  'estimated_remaining_seconds': elapsed / epoch * (args.epochs - epoch),
                  'skipped_optimizer_steps': skipped, 'learning_rates': learning_rates,
                  'train_components': {name: value / batches for name, value in component_sums.items()},
                  'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                  'evaluated_model': 'live' if ema is None else 'ema'}
        if true_release_after_pass is not None:
            record['training_frame_shift_rate'] = train_data.source.frame_shift_rate
        with (output / 'epochs.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        atomic_json(output / 'status.json', {'state': 'running', **record})
        state_manifest = save_training_state(output / 'training_state', identity=training_identity,
                                             model=model, optimizer=optimizer, scheduler=scheduler,
                                             scaler=scaler, ema=ema, generator=generator,
                                             completed_pass=epoch, best_pass=best_pass, best_score=best,
                                             elapsed_seconds=elapsed, include_cuda=device.type == 'cuda',
                                             selection=selection)
        print(json.dumps(record), flush=True)
        if args.stop_after_pass == epoch and epoch < args.epochs:
            atomic_json(output / 'status.json', {'state': 'paused', 'training_state': state_manifest, **record})
            print(json.dumps({'event': 'paused_after_committed_pass', 'pass': epoch}), flush=True)
            return
    result = {'best_rmse_yards': best, 'best_pass': best_pass, 'elapsed_seconds': prior_elapsed + time.monotonic() - started,
              'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
              'checkpoint_sha256': sha256(output / 'best.pt'),
              'prediction_sha256': sha256(output / 'validation_predictions.parquet'), 'conditions': conditions}
    atomic_json(output / 'result.json', result)
    atomic_json(output / 'status.json', {'state': 'complete', **record})


if __name__ == '__main__':
    main()
