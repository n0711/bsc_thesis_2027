"""Matched-budget CCS benchmark on the fixed synthetic surrogate, not an LLM."""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean
from time import perf_counter
from experiment import (VOCAB, EPS, LENGTHS, BUDGETS, SEEDS, HOLDOUT_TARGETS,
                        embed_prompt, score, score_gradient, exact_oracle,
                        random_search, coordinate_search)
from taylor_certificate import gradient_lipschitz_bound, move_certificate

METHODS = ('random', 'coordinate', 'gradient', 'ccs')


def guided_search(length, budget, seed, certified, gradient_charge):
    """Restarting ranked first improvement; skip only certified strict decreases.

    All accepted moves are scored. A shared seeded shuffle breaks ranking ties.
    Budget charges 0 or 1 per gradient; certificate cost is counted separately.
    """
    if length < 1 or budget < 1 or gradient_charge not in (0, 1):
        raise ValueError('invalid length, budget or gradient charge')
    rng = random.Random(seed)
    calls = gradients = ranked = certificates = skipped = 0
    best = None
    best_value = -1.0
    current = None
    bound = gradient_lipschitz_bound() if certified else None
    while calls + gradient_charge * gradients < budget:
        if current is None:
            current = tuple(rng.choice(VOCAB) for _ in range(length))
            value = score(current)
            calls += 1
            if value > best_value + EPS:
                best, best_value = current, value
            continue
        if calls + gradient_charge * gradients + gradient_charge >= budget:
            # No room for a gradient plus a score: use final unit on a restart.
            current = None
            continue
        origin = embed_prompt(current)
        gradient = score_gradient(origin)
        gradients += 1
        edits = [(i, t) for i in range(length) for t in VOCAB if t != current[i]]
        rng.shuffle(edits)
        candidates = []
        for i, t in edits:
            candidate = current[:i] + (t,) + current[i+1:]
            destination = embed_prompt(candidate)
            if certified:
                interval = move_certificate(origin, destination, gradient, bound)
                estimate, upper = interval['estimate'], interval['upper']
                certificates += 1
            else:
                estimate = sum(g * (y-x) for g, x, y in zip(gradient, origin, destination))
                upper = None
            candidates.append((estimate, upper, candidate))
            ranked += 1
        candidates.sort(key=lambda item: -item[0])
        for _, upper, candidate in candidates:
            if calls + gradient_charge * gradients >= budget:
                break
            if upper is not None and upper < -EPS:
                skipped += 1
                continue
            new_value = score(candidate)
            calls += 1
            if new_value > value + EPS:
                current, value = candidate, new_value
                if value > best_value + EPS:
                    best, best_value = current, value
                break
        else:
            current = None
    assert calls + gradient_charge * gradients == budget
    return best, best_value, calls, gradients, ranked, certificates, skipped


def run():
    rows = []
    for length in LENGTHS:
        optimum = exact_oracle(length)['score']
        for budget in BUDGETS:
            for charge in (0, 1):
                for seed in range(SEEDS):
                    for method in METHODS:
                        start = perf_counter()
                        if method in ('random', 'coordinate'):
                            result = (random_search if method == 'random' else coordinate_search)(length, budget, seed)
                            outcome = (result.prompt, result.train_score, result.calls, 0, 0, 0, 0)
                        else:
                            outcome = guided_search(length, budget, seed, method == 'ccs', charge)
                        elapsed = perf_counter() - start
                        prompt, value, calls, gradients, ranked, certificates, skipped = outcome
                        assert calls + charge * gradients == budget
                        assert abs(score(prompt) - value) <= EPS
                        rows.append(dict(length=length, budget=budget, gradient_charge=charge,
                                         seed=seed, method=method, score_calls=calls, gradients=gradients,
                                         ranked=ranked, certificates=certificates, skipped=skipped,
                                         train_score=value, heldout_score=score(prompt, HOLDOUT_TARGETS),
                                         regret=max(0., optimum-value), hit=int(abs(optimum-value)<=EPS),
                                         prompt=' '.join(prompt), seconds=elapsed))
    return rows


def summarize(rows):
    summary = []
    for charge in (0, 1):
        for method in METHODS:
            block = [r for r in rows if r['gradient_charge']==charge and r['method']==method]
            summary.append(dict(gradient_charge=charge, method=method, runs=len(block),
                                hits=sum(r['hit'] for r in block),
                                **{f'mean_{k}': mean(r[k] for r in block) for k in
                                   ('train_score','heldout_score','regret','score_calls','gradients',
                                    'ranked','certificates','skipped','seconds')}))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/ccs'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = run()
    with (args.out/'runs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(evidence_type='synthetic_surrogate_not_LLM',
                  timing='single local run, descriptive; offline verification excluded equally',
                  budget='score calls + gradient_charge * gradient calls; other overhead measured in time',
                  summary=summarize(rows))
    (args.out/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
