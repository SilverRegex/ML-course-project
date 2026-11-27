# Can the two models tell us which trajectory to trust?

**Use the fixed equal mean for this pair.** On 62,758 original weeks 17–18 targets (1,559 plays, 32 games), the uncertainty-conditioned track gate scored **0.472484 yards**, compared with **0.470690** for equal weights and **0.471222** for the same regression using only release context. The reduction vs equal weights was −0.001794 yards (paired whole-game 95% interval −0.004807 to +0.000627; 12/32 wins). The constant fitted Gaussian weight was 0.499576 and scored 0.470687: changing the equal weight by less than 0.0005 made no material difference. The adaptive treatment missed its promotion and absolute goals. [Frozen design](protocol.md) · [Results and coefficients](fixed_final/result.json) · [Game-level error sums](fixed_final/games.csv)

The Gaussian member contributes a learned diagonal variance and the integrated member a between-path spread. Giving a track-specific ridge gate those features improved training-cohort cross-fitted RMSE from 0.417435 (midpoint) to 0.416261. Each gate excluded its held games, but **both backbones saw all these training games**. The effect did not transfer to weeks 17–18, which were excluded from gate fitting, normalization and clipping decisions. Both forecasts used the same seed-0 pass-120 backbones and cost two evaluations per play. The gate uses no post-release information.

A separate diagnostic used true development positions **after** all deployable forecasts had been sealed. The best possible *convex* mixture of these exact two paths, with a common weight for both coordinate axes, has these lower bounds:

| Where a hindsight weight can vary | Lowest possible RMSE (yd) |
|---|---:|
| Once for the whole cohort | 0.470160 |
| Once per play | 0.451205 |
| Once per player per play | 0.436772 |
| Once per player and frame | 0.435574 |

Thus a play-level selector cannot reach 0.45 on these fixed forecasts even with the answers. A track-level selector has enough geometric freedom, but must recover 61.9% of the hindsight squared-error gain over the midpoint to reach the target. The diagnostic does not provide that information at release. No hindsight weight was retained. These bounds say nothing about new predictors or linear combinations outside the segment.

To reproduce on local CPU, run `research/member_reliability/experiment.py` with the project `.venv-neural/bin/python`, `CUDA_VISIBLE_DEVICES=''`, `OPENBLAS_NUM_THREADS=1` and two Torch threads per shard. From the project root run `extract <new-root> --shard N` once per shard 0–5 (parallelizable), then run `fit <new-root>`, `seal <new-root>`, and `score <new-root> --output <new-result>` in that order. `test_reliability.py` verifies the convex optimum against an independent scalar solver (including degenerate and boundary cases) and fitting-fold isolation of the ridge rule. [Extraction logs](../../runtime/member_reliability/logs)
