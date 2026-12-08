# January proposal — core saved-paper literature review

Date: 2026-12-08. Scope: the student's saved thesis PDF collection (10 distinct works, excluding three duplicate copies). This is a focused literature synthesis based on extracted abstract/method/results passages, not an exhaustive systematic review or proof of novelty. Keep other screened papers as supplementary reading.

## International research

| Paper | Method and model access | Contribution and relevance | Limitation for comparison |
|---|---|---|---|
| Shin et al., AutoPrompt (2020), https://aclanthology.org/2020.emnlp-main.346/ | Gradient-guided search over discrete trigger tokens, masked LM access | Foundational automatic token selection; motivates gradient-guided baseline | Masked-token objective differs from generative task accuracy |
| Wen et al., Hard Prompts Made Easy / PEZ (2023), https://papers.nips.cc/paper/2023/hash/a00548031e4647b13042c97c922fadf1-Abstract-Conference.html | Continuous iterates projected to discrete tokens; gradients | Direct precedent for hybrid hard-prompt optimization | Requires differentiable access, output tokens need not form coherent instructions |
| Chen et al., InstructZero (2024), https://proceedings.mlr.press/v235/chen24e.html | Bayesian optimization of soft inputs to an open generator, decoded instructions evaluated on black-box target | Hybrid approach for API-based instruction search | Generator and target evaluation costs must both be counted |
| Wang et al., Direct Prompt Optimization with Continuous Representations (2025), https://aclanthology.org/2025.acl-long.133/ | Continuous token distributions with greedy updates and historical gradient information | Direct overlap with discrete-continuous representations; addresses rounding instability | Differentiable objective/access differs from text-only API evaluation |
| Zehle et al., CAPO (2025), https://proceedings.mlr.press/v293/zehle25a.html | Evolutionary search with LLM operators, racing and length penalty | Existing cost-aware prompt optimization; motivates accounting for length and calls | Different search space and operator costs, no direct synthetic comparison |
| Zhao et al., GMPO (2026), https://aclanthology.org/2026.acl-long.1089/ | First-order segment attribution using continuous masks, multi-judge cross-entropy, generator proposes edits | Existing efficient gradient attribution and transfer-oriented evaluation | Requires differentiable judges; generator calls and judge computation count |
| Liu et al., BudgetAPO (2026 preprint), https://arxiv.org/abs/2610.05671 | Noise-adaptive allocation, paired candidate evaluation and reflective rewriting | Existing tight-budget optimization; motivates fixed budgets and paired comparisons | Preprint status; evaluation allocation is distinct from mathematical screening |

## Cyprus-linked research

| Paper | Local affiliation / method | Contribution and relevance | Boundary |
|---|---|---|---|
| Vazquez et al., Mind the Prompt (2026), https://arxiv.org/abs/2604.21092 | Cyprus University of Technology / University of York; COMPASS, POMDP | Adaptive explanations according to user preferences and estimated cognitive state | User-centered explanation adaptation, not equivalent to task-score token search |
| Jahani et al., Prompt Adaptation as a Dynamic Complement in Generative AI Systems (2026), https://doi.org/10.1287/isre.2025.2029 | University of Cyprus among affiliations; two preregistered human experiments with 3750 participants | Prompt adaptation benefit varies with task structure; motivates objective scoring | Image generation experiments, not automatic LLM token optimization |
| Nelson et al., Ethical AI prompt recommendations using collaborative filtering (2025), https://doi.org/10.1080/17445760.2025.2573086 | Catalink, Nicosia; collaborative filtering with synthetic ratings | Recommends prompts based on interaction data; motivates transparent evaluation | Synthetic ratings and recommendation relevance are not actual task accuracy or ethical guarantees |

## Research positioning

Automatic optimization, gradient guidance, hybrid representations and evaluation budgets are established. The thesis should not claim these as original inventions. The candidate contribution is an experimentally controlled investigation of how simple discrete and gradient-informed search methods trade off quality, evaluation budget and actual computational cost, with curvature-based screening as an optional surrogate ablation. This is a scoped BSc research question, not a proof of novelty. Mathematical foundations are retained, further theorem development is deferred.

## Proposed research questions

RQ1: How do random search, coordinate search and gradient-informed search compare under a common candidate space and evaluation budget?
RQ2: Does screening using an existing valid curvature bound improve the cost-quality tradeoff on the synthetic surrogate compared with gradient ranking alone?
RQ3: How well do selected prompts generalize to held-out examples, and can feasible automatic search methods improve actual LLM task accuracy at acceptable computational cost?

## Practical next steps

Use the existing synthetic benchmark as preliminary evidence after exact-checkout reproduction; real-model experiments use objectively scored tasks, fixed model, disjoint development/test splits, fixed budgets and repeated seeds. Record accuracy, objective calls, token counts, elapsed time and optimizer overhead. Compare manual, random and discrete search on black-box/local generation; gradient and certified search only where suitable differentiable access and assumptions exist. Do not equate synthetic scores with LLM accuracy or claim actual-model certificates. Keep distributed optimization and deeper mathematics out of the core scope.

## January conclusion

Prior work demonstrates that prompts can be optimized in discrete and continuous spaces, with increasing attention to computational efficiency, adaptation and generalization. The proposed thesis compares these strategies in a reproducible experimental setting, using mathematical modeling to motivate algorithm design and assessing the practical tradeoffs of automated prompt optimization. A real-model study remains planned. Supervisor approval and a final bibliography/novelty review remain pending.
