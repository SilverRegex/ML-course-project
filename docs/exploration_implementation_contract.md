# Independent exploration implementation contract

User authorization: implement the primary research directions using NEW
independent threads, with no GPU operation until explicit approval. All workers
run with empty CUDA_VISIBLE_DEVICES. Do not launch the old GPU coordinator.

The original three directions and engineering integration remain equally
prioritized alongside basic algorithm changes. Read research_priorities.md.
This implementation phase does not claim validation improvement or novelty.

## Shared input/output API

Use the existing leading batch, 20 history frames, up to22player slots and48
forecast capacity. Source-normalized dynamic[B,P,20,10]/static[B,P,12]; boolean
player_mask[B,P]/history_mask[B,20]; canonical physical positions/velocities/
orientation[B,P,20,2], raw_motion[B,P,20,6] in x,y,s,a,mathdir,matho order;
ball[B,2]; fixed unbatched target_mean/std[2]. Unknown original statistics
provenance is retained; no new full-season fitting is allowed.

New forecast_horizon[B] and requested_player_mask[B,P] express the given
inference request layout, not target coordinates. Source augmentation changes
the requested horizon coherently. Optional forecast_shift[B] is the nonnegative
number of historical frames moved into the target by augmentation; it is zero
for original inference. Forecast elapsed time remains frame_id*0.1 seconds
from the new last-input origin, while time relative to the known pass is
(frame_id-forecast_shift)*0.1 seconds. Never add shift to displacement time.
The common adapter records the source augmentation directly and preserves it
through the observation allowlist. For generative losses, validate their derived
request mask matches target_mask; forward accepts request metadata but never
labels or a target-derived feature. Public missing-label players are context,
not zero future supervision. Suffix masks/horizons are not hidden information.

The common module provides observation_inputs, validation, latest_geometry,
request_mask, physical displacement normalization and ObservedPlayEncoder.
The small GRU/context encoder is a shared comparison scaffold; architecture
changes and champion-based variants must be labelled. Do not edit it from worker
threads; send concrete interface needs back to the coordinator.

Discriminative model.forward returns mean/raw_variance[B,P,H,2] and
auxiliary_mean/auxiliary_raw_variance[B,P,H,4]. Primary mean represents physical
displacement normalized once as (d-target_mean)/target_std. Dummy compatibility
fields must be declared; do not pretend Gaussian uncertainty is trained when
the objective does not use it. Extra diagnostic/distribution fields are allowed.
Expose scalar losses separately, so forward never consumes targets.

Probability model exports probabilistic_objective(output,batch,...) returning
named scalar components. Generative model exports training_objective(batch,
generator=...) and sample(batch,num_samples,steps,generator=...), with a
deterministic fixed-seed sample mean for common forward evaluation. Explicitly
separate physical trajectory time from flow/diffusion transport time.

All learned modules must support CPU autograd, strict valid masks, permutation
equivariance where stated, poisoned padding, finite loss, correct physical
units and nonzero anisotropic source scales. Tests of geometry should prove
the exact property claimed, not only inspect shapes. Generation tests need
deterministic isolated RNG, zero-gradient masked supervision and analytic
transport/denoising fixtures. No fake performance result from smoke tests.

## Thread write ownership

| Thread | Exclusive implementation area |
|---|---|
| Dynamic correspondence | nfl_dynamic_relations.py, its tests and research note |
| Geometric interaction | nfl_geometric.py, its tests and research note |
| Distribution assumptions | nfl_probabilistic.py, its tests and research note |
| Conditional flow/diffusion | nfl_generative.py, its tests and research note |
| Path functions/switching dynamics | nfl_path_models.py, its tests and representation audit |
| Engineering combinations | nfl_engineered.py, its tests and combination/control note |
| Coordinator | Shared contracts, adapters, trainer/launcher integration, CPU acceptance, Git and summary |

Workers edit files directly, never launch other agents, GPU jobs, large CPU
training, submissions or package installation. Dedicated workspace tests and
sanitized logs preserve evidence. Only the coordinator commits/integrates.
Frozen original completed sources/checkpoints remain locally preserved.
