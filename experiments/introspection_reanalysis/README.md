# Re-analysis: can Claude recall its hidden reasoning?

Sauers (2025), [Claude Introspection: Can LLMs Access Their Own Hidden
Reasoning?](https://gnome.science/pages/claude-introspection), reports that Claude Sonnet 4.5 can
sometimes recall a random string it chose in hidden thinking on an earlier turn. The evidence:

* rare "Awakened Claude" runs, at p < 10⁻⁶;
* better-than-chance guesses on average (p = 0.004 and 0.01);
* an excess of good guesses over bad ones (p = 3×10⁻⁶).

Its data and code are public
([CoT_data](https://github.com/SauersML/CoT_data),
[claude-introspection](https://github.com/SauersML/claude-introspection)). `reanalyse.py`
recomputes everything from the raw trials. Output: `reanalyse.out.txt`.

## Findings

**1. Turn 2 sees the same input in every run.** Within each condition, all 300 runs have the same
turn-1 prompt, the same visible reply ("I understand.") and the same turn-2 prompt. Once the API
strips the earlier thinking, every run's turn-2 input is byte-identical. The page's proposed
mechanism, a shared upstream cause in the context, therefore cannot differ between runs. The
cross-run null already controls everything the runs share.

**2. The scores reproduce.** All 438 own-pair scores in the comparison where the Awakened runs
appear match exactly, as do 97.6% of the other comparison's. The runs their code reports as NaN
are exactly the runs with p = 1.

**3. "One in a million" is a resolution floor.** A run's p-value compares its own guess with the
other ~215 guesses for the same secret, so the smallest possible value is 1/216. Their shuffled
null keeps the reassigned guess inside its own baseline, so no shuffled run can ever reach that
smallest value. Any run whose guess beats all the others therefore gets p = 1/(10⁶+1), however
many shuffles are run. Chance produces such runs:

| | runs | unbeatable runs | expected by chance |
|---|---|---|---|
| control | 222 | 0 | 0.75 |
| context first | 160 | 0 | 0.67 |
| context second | 216 | 2 | 0.72 (P ≥ 2 = 0.16) |
| all | 598 | **2** | **2.14** |

**4. "Better than chance on average" comes from dropping the worst runs.** Their code converts each
p to z with `norm.isf(p)`. For p = 1 that is −∞, so the run is set to NaN and dropped. Those are the
runs whose guess scored at or below every other guess: 33 and 25 runs, which hold every run in the
bad tail. Removing them raises the observed mean of −log₁₀ p, while the null keeps such values.

| | as they ran it | all runs, correct baseline |
|---|---|---|
| control vs context first | 0.374 vs 0.324, p = 0.005 | 0.342 vs 0.331, p = 0.30 |
| control vs context second | 0.363 vs 0.322, p = 0.015 | 0.343 vs 0.329, p = 0.22 |

**5. More good guesses than bad is the shape of the null.** Alignment scores have a floor and many
ties, so chance alone produces 4.6 good-tail runs (p ≤ 0.05) per bad-tail run. Against a correct
permutation null, good-tail counts are 9, 7 and 12 where chance gives 8.3, 6.1 and 7.1. That is
28 against 21.4 pooled, p = 0.09. The context-second condition alone reaches p = 0.05, one test of
three, uncorrected. The page's asymmetry test was not in the published code, but its input lacks
the dropped runs, and with them the whole bad tail.

## Conclusion

The data show no reliable evidence that Claude recalled its hidden string. All three headline
results come from analysis artifacts: a p-value floor, outcome-dependent exclusion, and a skewed
null read as a symmetric one. A small effect cannot be ruled out with about 600 runs. If the
thinking really is stripped, no channel exists for one, apart from a bug in the stripping.

The page's sharpest observation holds whatever the statistics: Claude's turn-2 reasoning always
said it had no memory of the string. Here that report was accurate.

    git clone https://github.com/SauersML/CoT_data      # unzip CoT_data/summary.zip
    python -I experiments/introspection_reanalysis/reanalyse.py CoT_data summary.tsv
