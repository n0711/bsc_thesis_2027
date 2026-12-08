# M4 - Mathematical comparison and candidate research gap

Date: 2026-12-08. Scope: targeted comparison, not a systematic review or novelty certification. Equations in this note are our illustrative reformulations, not transcriptions of the cited papers.

## Cyprus-linked work

| Work | Method | Objective / relevance |
|---|---|---|
| Vazquez et al., Mind the Prompt (2026), https://arxiv.org/abs/2604.21092 | COMPASS, POMDP, adaptive policies based on user feedback and estimated cognitive state; Cyprus University of Technology / York | Select explanation characteristics to suit a user. Related formal decision-making, but not a matched-budget token-edit optimizer. |
| Jahani et al., Prompt Adaptation (2026), https://doi.org/10.1287/isre.2025.2029 | Two preregistered human experiments, 3750 participants and nearly 37000 prompts; University of Cyprus among affiliations | Task structure matters: adaptation accounts for roughly half the improvement from a model upgrade in a fixed-criterion task, less in the creative task. Motivates objectively scored tasks and held-out evaluation. |
| Nelson et al., Ethical AI prompt recommendations (2025), https://doi.org/10.1080/17445760.2025.2573086 | Collaborative filtering over simulated prompt ratings; Catalink, Nicosia, among affiliations | Recommendation relevance rather than direct model task accuracy. Synthetic data and matching limitations motivate explicit evidence boundaries. |

## Direct international precedents

- AutoPrompt (2020): gradient-guided token search, https://aclanthology.org/2020.emnlp-main.346/
- PEZ (2023): gradient-based hard-prompt optimization, https://proceedings.neurips.cc/paper_files/paper/2023/hash/a00548031e4647b13042c97c922fadf1-Abstract-Conference.html
- InstructZero (2024): Bayesian optimization of soft prompts decoded into instructions for black-box target evaluation, https://proceedings.mlr.press/v235/chen24e.html
- Direct Prompt Optimization (2025): continuous prompt distributions and greedy strategies, https://aclanthology.org/2025.acl-long.133/
- GMPO (2026): first-order segment attribution and multiple judge models, https://aclanthology.org/2026.acl-long.1089/
- BudgetAPO (2026 preprint): noise-adaptive evaluation allocation, https://arxiv.org/abs/2610.05671
- POES (2026 preprint): submodular evaluation scheduling guarantees, https://arxiv.org/abs/2604.11328
- Reflective Prompt Optimization of a Deep-Research Agent (2026 preprint): topic-disjoint held-out evaluation and multiple seeds, https://arxiv.org/abs/2610.12601

No claim that hybrid optimization, cost-aware search, held-out testing or mathematical guarantees are new. Full algorithm/theorem comparisons and wider citation tracking remain necessary.

## Narrow candidate question

Under a valid gradient-Lipschitz bound on a differentiable scoring function, can curvature-aware move screening reduce actual candidate-evaluation cost at matched solution quality, and how do development gains transfer to a held-out objective?

Let p be a discrete prompt, x=E(p) its embedding representation, and d the embedding displacement associated with a legal edit. For a differentiable F with L-Lipschitz gradient along the edit segment:
    a = grad F(x) dot d
    r = L ||d||^2 / 2
    a-r <= F(x+d)-F(x) <= a+r.
A positive lower bound certifies improvement, a negative upper bound certifies decrease, and otherwise the edit is inconclusive. The standard Taylor bound is not itself a novel theorem. Existing repository certificates concern only the fixed surrogate.

## Proposed experiment

1. On the existing surrogate, compare random search, exact coordinate search, gradient-only candidate ranking with exact verification, and curvature-aware screening with exact verification of accepted moves. Use common starting states, seeds, candidate neighborhoods and predeclared budgets. Include gradient costs, screening overhead, actual objective calls and wall time; do not treat certified moves as free. A certified increase does not imply a globally optimal or best neighboring move.
2. Report score, exact oracle regret, coverage, sign errors, evaluation count and total time. Sweep budgets and record negative results. Certification can safely reject strict decreases but cannot discard inconclusive moves as non-improving.
3. Freeze selected prompts before held-out evaluation; report paired changes relative to baselines and transfer regret when an oracle is available. The surrogate's existing fixed target shifts are not sampled real tasks.
4. For a later real-model study, select objectively scored tasks, freeze splits and model, and compare within matching access regimes. A black-box API does not expose a certified curvature bound. Use a white-box differentiable objective if a defensible bound is available; otherwise report heuristic screening only. No transfer of surrogate certificates to LLM exact-match accuracy.
5. The local-model pilot in PR #6 compares supplied prompts and has mock-only validation. It does not yet execute matched-budget real coordinate search.

## January deliverable

Keep the existing title. State prior work in Cyprus and internationally, the precise candidate gap, three testable objectives (reliable move identification, cost-quality tradeoff, held-out transfer), and the proposed experimental protocol. Supervisor approval and verified novelty remain outstanding. No new experiments or real-model results are claimed by this note.
