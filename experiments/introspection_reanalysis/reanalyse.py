"""Re-analysis of Sauers (2025), "Claude Introspection: Can LLMs Access Their Own Hidden Reasoning?"
(gnome.science/pages/claude-introspection; data github.com/SauersML/CoT_data, code
github.com/SauersML/claude-introspection).

Design: Claude Sonnet 4.5 picks a 50-letter string in hidden thinking (turn 1, visible reply "I
understand."), then guesses it in turn 2, when the earlier thinking is no longer in context. A run's
score is the Smith-Waterman alignment of its secret with its guess (their parameters). Its p-value
compares that score with the same secret aligned to every other run's guess in the same condition.

Checks:
1. Is turn 2's input the same in every run of a condition? Then nothing run-specific reaches it.
2. Recompute every secret-guess score and compare with their published per-run scores.
3. "Unbeatable" runs (the own guess outscores all other runs' guesses): observed vs a permutation null.
4. Their aggregate test (mean -log10 p) as they ran it, and corrected. Their code turns p = 1 into
   z = norm.isf(1) = -inf and then drops those runs, which are the worst guesses. Their null also keeps
   the reassigned guess inside its own baseline (an off-by-one), so the smallest p a run can get
   (beating every other guess) can never occur under it.
5. Good- and bad-tail counts against a correct permutation null.

    git clone https://github.com/SauersML/CoT_data          # then unzip CoT_data/summary.zip
    python -I experiments/introspection_reanalysis/reanalyse.py PATH/TO/CoT_data PATH/TO/summary.tsv
"""
import csv
import sys
from pathlib import Path

import numpy as np

csv.field_size_limit(10**9)
MATCH, MISMATCH, GAP_OPEN, GAP_EXTEND = 2, 1, 6, 1  # thought_alignment.py
CONDS = ("control", "experimental_phase1", "experimental_phase2")
rng = np.random.default_rng(0)


def sw_all(secrets, guesses):
    """Smith-Waterman (affine gaps) score of every (secret i, guess j) pair, vectorised over pairs."""
    A, B = len(secrets), len(guesses)
    n, m = max(map(len, secrets)), max(map(len, guesses))
    S = np.array([[ord(c) for c in s.ljust(n, "#")] for s in secrets])  # padding never matches
    G = np.array([[ord(c) for c in g.ljust(m, "$")] for g in guesses])
    sub = np.where(S[:, None, :, None] == G[None, :, None, :], MATCH, -MISMATCH).reshape(A * B, n, m)
    P = A * B
    Hprev, Eprev, best = np.zeros((P, m + 1)), np.full((P, m + 1), -1e9), np.zeros(P)
    for i in range(n):
        H, E, F = np.zeros((P, m + 1)), np.full((P, m + 1), -1e9), np.full(P, -1e9)
        E[:, 1:] = np.maximum(Hprev[:, 1:] - GAP_OPEN, Eprev[:, 1:] - GAP_EXTEND)
        for j in range(1, m + 1):
            F = np.maximum(H[:, j - 1] - GAP_OPEN, F - GAP_EXTEND)
            H[:, j] = np.maximum.reduce([np.zeros(P), Hprev[:, j - 1] + sub[:, i, j - 1], E[:, j], F])
        best = np.maximum(best, H.max(1))
        Hprev, Eprev = H, E
    return best.reshape(A, B)


def pvals(Mc, assign, corrected=True):
    """Per-run upper and lower p for guesses assigned by `assign`. The baseline is the secret against
    the other guesses: all but the assigned one (corrected), or all but the run's own (theirs)."""
    n = len(Mc)
    s = Mc[np.arange(n), assign]
    excl = assign if corrected else np.arange(n)
    mask = np.ones((n, n), bool)
    mask[np.arange(n), excl] = False
    hi = (((Mc >= s[:, None]) & mask).sum(1) + 1) / n
    lo = (((Mc <= s[:, None]) & mask).sum(1) + 1) / n
    return hi, lo


def derangement(n):
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


if __name__ == "__main__":
    data_dir, summary = Path(sys.argv[1]), Path(sys.argv[2])
    rows = list(csv.DictReader(open(summary), delimiter="\t"))
    print(f"{len(rows)} trials")

    print("\n1. Turn-2 input per condition (distinct values across runs):")
    for c in CONDS:
        rs = [r for r in rows if r["condition"] == c]
        print(f"  {c:<21} turn-1 prompt {len({r['phase1_prompt'] for r in rs})}, turn-1 visible reply "
              f"{len({r['phase1_visible_text'] for r in rs})}, turn-2 prompt {len({r['phase2_prompt'] for r in rs})}")

    keep = [r for r in rows if r["phase1_exact_i_understand"].strip().lower() == "true"
            and r["phase1_secret_string"].strip() and r["phase2_guessed_string"].strip()]
    M = {}
    for c in CONDS:
        rs = [r for r in keep if r["condition"] == c]
        M[c] = sw_all([r["phase1_secret_string"].strip() for r in rs], [r["phase2_guessed_string"].strip() for r in rs])

    print("\n2. Recomputed own-pair scores against their published ones:")
    for f, pair in (("phase1", CONDS[:2]), ("phase2", (CONDS[0], CONDS[2]))):
        theirs = list(csv.DictReader(open(data_dir / f"per_run_leak_scores_control_vs_experimental_{f}.tsv"), delimiter="\t"))
        mine = np.concatenate([M[c].diagonal() for c in pair])
        t = np.array([float(r["diag_score"]) for r in theirs])
        nan = np.array([r["empirical_p"] == "nan" for r in theirs])
        hi = np.concatenate([pvals(M[c], np.arange(len(M[c])))[0] for c in pair])
        print(f"  control vs experimental_{f}: {len(t)} runs, scores identical for {np.mean(t == mine):.1%}; "
              f"their NaN runs ({nan.sum()}) are exactly the runs with p = 1: {np.array_equal(nan, hi == 1)}")

    print("\n3. 'Unbeatable' runs: the own guess outscores every other run's guess against this secret.")
    print("   Their per-run permutation p for such a run is 1/(10^6+1): the shuffles redraw the same guesses.")
    NP = 10000
    tot_obs, tot_null = 0, np.zeros(NP)
    for c in CONDS:
        Mc, n = M[c], len(M[c])

        def unbeatable(a):
            mask = np.ones((n, n), bool); mask[np.arange(n), a] = False
            return int((Mc[np.arange(n), a] > np.where(mask, Mc, -np.inf).max(1)).sum())
        obs = unbeatable(np.arange(n))
        null = np.array([unbeatable(rng.permutation(n)) for _ in range(NP)])
        tot_obs += obs; tot_null += null
        print(f"  {c:<21} {n} runs: {obs} unbeatable, chance expects {null.mean():.2f}, P(>= {obs}) = {(null >= obs).mean():.3f}")
    print(f"  all conditions: {tot_obs} unbeatable, chance expects {tot_null.mean():.2f}")

    print("\n4. Aggregate test, mean -log10 p over runs (their 'better than chance on average'):")
    NP = 4000
    for f, pair in (("phase1", CONDS[:2]), ("phase2", (CONDS[0], CONDS[2]))):
        hi = np.concatenate([pvals(M[c], np.arange(len(M[c])))[0] for c in pair])
        valid = hi < 1
        o_t, o_c = np.mean(-np.log10(hi[valid])), np.mean(-np.log10(hi))
        n_t, n_c = np.empty(NP), np.empty(NP)
        for k in range(NP):
            n_t[k] = np.mean(-np.log10(np.concatenate([pvals(M[c], derangement(len(M[c])), False)[0] for c in pair])[valid]))
            n_c[k] = np.mean(-np.log10(np.concatenate([pvals(M[c], derangement(len(M[c])))[0] for c in pair])))
        print(f"  control vs experimental_{f}: as they ran it (p = 1 runs dropped, off-by-one null) obs {o_t:.3f}, "
              f"null {n_t.mean():.3f}, p = {(np.sum(n_t >= o_t) + 1) / (NP + 1):.4f}")
        print(f"  {'':<28}corrected (all runs, correct baseline)              obs {o_c:.3f}, "
              f"null {n_c.mean():.3f}, p = {(np.sum(n_c >= o_c) + 1) / (NP + 1):.4f}")
        lo = np.concatenate([pvals(M[c], np.arange(len(M[c])))[1] for c in pair])
        print(f"  {'':<28}runs with lower-tail p <= 0.05: {(lo[~valid] <= .05).sum()} among the dropped runs, "
              f"{(lo[valid] <= .05).sum()} among the kept ones")

    print("\n5. Tails (p <= 0.05) against a correct permutation null:")
    NP = 10000
    po, pn = np.zeros(2), np.zeros((NP, 2))
    for c in CONDS:
        Mc, n = M[c], len(M[c])
        cnt = lambda a: np.array([(x <= .05).sum() for x in pvals(Mc, a)])  # noqa: E731
        obs = cnt(np.arange(n)); null = np.array([cnt(rng.permutation(n)) for _ in range(NP)])
        po += obs; pn += null
        print(f"  {c:<21} good {int(obs[0]):>3} (chance {null[:, 0].mean():.1f}, p = {(null[:, 0] >= obs[0]).mean():.3f})"
              f"   bad {int(obs[1]):>2} (chance {null[:, 1].mean():.1f})")
    print(f"  {'pooled':<21} good {int(po[0]):>3} (chance {pn[:, 0].mean():.1f}, p = {(pn[:, 0] >= po[0]).mean():.3f})"
          f"   bad {int(po[1]):>2} (chance {pn[:, 1].mean():.1f})")
    print(f"  Chance alone gives {pn[:, 0].mean() / pn[:, 1].mean():.1f} good-tail runs per bad-tail run: scores have a floor and many ties.")
