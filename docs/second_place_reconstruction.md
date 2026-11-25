# Second-place recurrent reconstruction

`src/nfl_recurrent_delta.py` implements `RecurrentDeltaModel` inspired by [Yuanzhe Zhou's final-second writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/2nd-place-solution). Original complete author code is unavailable in the archive; [source availability](leading_source_availability.md) distinguishes this from the original champion implementation. The described mechanisms motivate simple motion features, recurrent temporal encoding, spatial/temporal interaction and robust temporal training. Exact author layers, state transitions and training details are underspecified. This is an explicit reconstruction, not an exact winning architecture or score reproduction.

The default constructor is `RecurrentDeltaModel(hidden_dim=128, layers=2, horizon=48, dropout=0.05, encoder='gru', interaction=True, decoder='gru', feature_source='raw')`. It uses shared per-player temporal GRUs, followed at each block by mean-of-other-player pooling and a shared GRUCell that fuses spatial context with each player's temporal state. Layer normalization and dropout provide a local regularization choice. There is no recurrent scan over player slots, so arbitrary slot order is not learned. A singleton skips spatial fusion. Encoded latest state and masked temporal mean condition a unidirectional recurrent future decoder; a linear head predicts previous-frame physical displacement. A scalar future-time input supplies progression.

This makes a deliberately simpler decoder comparison with the fifth-place direction: **no future rotary position encoding and no bidirectional recurrent future decoder**. It also has no temporal Transformer, sparse pooling, special ball node, coarse hierarchy or learned player-position embeddings. Symmetric spatial pooling plus GRUCell fusion, precise depth, scalar future time and all dimensions are local reconstruction choices, not recovered author internals.

The common leading input contract is retained:

| Tensor | Shape | Use |
|---|---|---|
| `raw_motion` | `[B,P,20,6]` | Default input: augmented canonical `x,y,s,a,dir,o`; actual acceleration is channel 3 |
| `dynamic`, `static` | `[B,P,20,10]`, `[B,P,12]` | Archived champion scales; static is used in both paths, dynamic in the common-feature control |
| `player_mask`, `history_mask` | `[B,P]`, `[B,20]`, bool | Real players and observed historical frames |
| `positions`, `velocities`, `orientation` | `[B,P,20,2]` | Required common geometry fields; the raw path uses their consistent raw-motion counterparts, avoiding duplicate encoding |
| `ball` | `[B,2]` | Canonical landing coordinates; raw path adds ball-relative x/y |
| `target_mean`, `target_std` | Unbatched `[2]` each | Fixed archived displacement statistics in yards, with unknown original estimation provenance |

The parent owns the adapter supplying `raw_motion` **after the same exact source augmentation**. Angles are mathematical degrees: `cos(dir),sin(dir)` point along x/y; orientation is encoded likewise. Raw features are `(x-60)/25`, `(y-26.65)/25`, `s/10`, **actual `a/10`**, the four angle sine/cosine components, and ball-relative x/y divided by 25. No finite-difference acceleration proxy is substituted. Thus the default raw path has ten explicit inputs plus twelve shared static inputs. The coordinate, speed and acceleration scales are local fixed choices requested for this reconstruction. Shared static features still expose champion role, horizon, shift and coordinate information; this is not a claim to reproduce the author's feature preprocessing exactly.

Padding is masked before arithmetic. Nonfinite observed inputs fail; NaN/Inf padding is ignored with zero gradients. Histories are compacted chronologically once and packed consistently through all temporal blocks. No recurrent step advances for a missing frame. Empty histories/plays yield zero outputs, including biased heads. Shape/device/mask validation is explicit. Extra future labels or target masks are never accessed. Whole-play geometry has no cross-batch interaction.

The increment head predicts **uncentered physical yards per frame**. Under mixed precision its output is cast to float32 before cumulative summation. Only the resulting total displacement is transformed as `(cumsum(increments_yards)-target_mean)/target_std`, with the center subtracted once. In float64 tests this path retains float64. A zero physical trajectory corresponds to standardized `-target_mean/target_std`, not standardized zero. The caller restores absolute coordinates by reversing normalization and adding the final observation; the model never adds that absolute position internally. Future frame 1 already includes its first increment.

Outputs are `mean/raw_variance[B,P,H,2]` and `auxiliary_mean/auxiliary_raw_variance[B,P,H,4]`, including `[B,22,48,2/4]` with the default shared batch. Variances are unconstrained logits for the external positive-variance transform; only mean increments accumulate. Auxiliary heads directly predict the common standardized first/second coordinate differences; they are not computed by differentiating the mean path. Their presence supports the shared recipe and does not establish source use of these heads.

Controls change one mechanism while preserving the contract:

- `encoder='linear'`: replace temporal GRUs by independent per-frame linear maps. Temporal mean/latest pooling remains, so this tests temporal recurrence rather than deleting history.
- `interaction=False`: remove spatial pooling/fusion. Shared role/ball/passer/receiver static information remains; call this “no learned inter-player exchange.”
- `decoder='linear'`: replace future recurrence by independent linear transforms of context and scalar future time; physical accumulation remains.
- `feature_source='common'`: use the ten archived normalized dynamic inputs directly, without raw-motion scaling or a new raw-motion requirement. Static inputs stay unchanged.

The intended later source-mechanism control uses **once-weighted TemporalHuber**, supplied externally by `nfl_robust_losses.temporal_huber_loss`; the parent owns integration. Its denominator and physical delta threshold must be recorded. The defective public baseline's squared temporal weighting is not silently reproduced. No loss is embedded here. A comparison using the leading Gaussian primary/auxiliary objective is a **shared-recipe architecture comparison**, separate from source-inspired robust loss. The author EMA schedule is not established by this reconstruction; shared EMA decay/start and optimizer choices must be labelled shared recipe, not source values. Older historical competition datasets and their construction are not yet part of this implementation; existing current-competition 2023 tracking must not be conflated with an older competition edition. No external data, ensemble or score claim is introduced.

`tests/test_recurrent_delta.py` checks the default 22-player/48-frame contract, raw scales/math-angle semantics and actual acceleration, control paths, poisoned padding gradients, gaps/short history, player permutations, neighbor influence, no future labels, physical accumulation with unequal target scales/nonzero centers, and strict deterministic CPU float16/bfloat16 autocast backward. These synthetic checks do not certify CUDA behavior or generalization. The parent's real-data deterministic CUDA smoke remains the integration gate; no training or shared-runner change is made here.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -B -m pytest -q \
  -o addopts= -p no:cacheprovider tests/test_recurrent_delta.py
```
