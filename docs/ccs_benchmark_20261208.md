# CCS benchmark and complexity — 2026-12-08

## Reproduction and evidence boundary

Run from the repository root:

    python3 src/ccs_benchmark.py --out results/ccs
    python3 -m unittest discover -s tests -p test_ccs_benchmark.py -v

These are fixed synthetic logistic-surrogate results, not LLM results. The local execution used a transcription of the repository's relevant surrogate and baseline functions because direct cloning was blocked by DNS. The new benchmark and three tests were run locally against that transcription. Full repository tests and exact-checkout execution have not yet been verified. Timings are descriptive single-session local measurements. The two budget modes duplicate the non-gradient baselines and do not provide independent observations.

## Method

Rank single-token edits by first-order predicted gain, with seeded tie ordering. CCS skips an edit only when its Taylor upper bound is below -EPS, and exactly scores every accepted move. All budgets are fully consumed via restarts. Charge either zero or one unit for each gradient, count all certificates, report actual runtime separately. One gradient is not necessarily equal in real cost to one score call. The fixed curvature bound applies only to the surrogate.

## Results

Four algorithms x three lengths x four budgets x 50 seeds x two budget-accounting modes = 4800 rows. Each method/mode has 600 runs.

| Method | Score-only optimum hits | Score+gradient optimum hits | Score-only mean time (ms) | Combined mean time (ms) |
|---|---:|---:|---:|---:|
| Random | 125 | 125 | 0.257 | 0.255 |
| Coordinate | 336 | 336 | 0.275 | 0.272 |
| Gradient | 516 | 467 | 0.776 | 0.638 |
| CCS | 534 | 476 | 1.234 | 0.927 |

Against gradient-only search, paired development wins/ties/losses: 28/572/0 (score-only), 21/579/0 (combined). Held-out wins/ties/losses: 19/572/9 and 13/579/8. Mean skipped visits: 12.7933 and 8.995 respectively. This is not a statistical significance claim. CCS is slower in this local surrogate despite higher optimum-hit rates. Three new tests passed, including exhaustive rejection checks for all 29520 directed moves, 9103 rejected, zero violations and the same maximum positive gain before and after screening.

## Screening guarantee

For gain Delta and Taylor upper bound U, Delta <= U. If U < -EPS then Delta < -EPS, so the move cannot improve the incumbent. Removing any such moves preserves the maximum of zero and all exact neighboring gains. With identical ordering, start and unlimited within-sweep budget, the first improving move is unchanged. This does not imply a globally optimal prompt or universal performance improvement under every computational budget.

## Cost model and complexity

Let m=prompt length, v=vocabulary size, d=embedding dimension, q=target count, N=m(v-1). A full sweep of exhaustive scoring uses N*C_f. A certified full sweep with K certified rejections uses C_g+N*C_c+(N-K)*C_f when ranking and other common costs are excluded or included consistently. CCS saves work if K*C_f > C_g+N*C_c. For a comparison against gradient ranking, the gradient is common to both and cancels in a fixed sweep; incremental certification overhead must be smaller than avoided evaluations. For the actual first-improvement algorithm compare measured visited counts, total gradients and elapsed time, not the full-sweep formula in isolation.

The current implementation builds and embeds each candidate anew (O(md) per candidate), computes the gradient in O(qd), ranks in O(N log N), and scores remaining candidates in O((m+q)d) each. A full CCS sweep therefore costs O((m+q)d + Nmd + N log N + (N-K)(m+q)d), with O(Nm+d) auxiliary space for candidate tuples, excluding model and experiment-output storage. Sorting and candidate reconstruction can dominate when scoring is cheap. These bounds describe the actual fixed-dimensional surrogate generalized to d and q, not transformer inference.

Next: use the exact additive displacement (1+0.1*i)/m * (e_new-e_old) to compute each candidate estimate/radius in O(d), storing edit indices rather than materialized prompts; compare an optimized gradient baseline with an optimized CCS variant. Ranking work becomes O(Nd + N log N), auxiliary candidate storage O(N+d). Validate arithmetic near EPS and test parity before claiming improvement. No LLM inference or supervisor approval has been obtained.
