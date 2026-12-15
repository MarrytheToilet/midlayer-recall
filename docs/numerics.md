# Midlayer Recall numerical checks

## Checking the numerical results

This archive accompanies the paired first-token study. It contains numerical scores and evaluation code. The checks use no language model, question text or network access. Run from the unpacked directory with Python 3.10 or later and NumPy and SciPy installed.

```bash
python -m pip install 'numpy>=1.24' 'scipy>=1.10'
python verify.py
```

The checker recomputes fitted and raw excesses for all ten combinations of model and dataset. For the six that pass the fitted control it checks the paired intervals, the overlap of the two events and the Holm-adjusted threshold sweep. It verifies the alternative-foil summaries from per-item scores. It then reconstructs single-rival and full-pool wins, boundary and brevity comparisons, refits 20 switch settings on validation and applies them to confirmation.

## Reading the numeric files

- Files ending in `_margins.npz` contain a matrix named `rows`. The first four columns are the confirmation flag (validation is 0), within-split question index, flip flag (control is 0), and final winner-minus-correct deficit. The next three columns are the band means for correct-minus-foil, correct-minus-winner and winner-minus-foil with the original ridge lens. The last three repeat them for the raw lens. A foil leads when winner-minus-foil is negative.
- `numeric/index.json` records each original discovery margin, control eligibility, planned raw p-values and reference summary. In the sweep we recompute H3 and H6 for each pair of cutoffs and reuse the remaining tests within the original family.
- TriviaQA selector matrices have one row per question. Column 0 is the greedy answer. Other columns follow decreasing mean prefix log probability. The arrays contain prefix sum (`ll`), probe probability (`probe`), exact match (`em`), best alias F1, answer length, first-token and observed stop log probabilities, and original candidate order. Missing scores are negative infinity. The one-dimensional `rival` vector contains the column of the greedy error or the foil on controls, with -1 for ineligible questions. No correctness label enters the ordering.
- `checks/full_items.csv` contains the two lead indicators, correct-minus-foil margin and distance in final first-token score under each alternative rule. Uniform entries average over eligible rivals within a question. `checks/design.md` describes the exploratory comparison. Use each split and row index only within a dataset. The same questions appear under multiple models.
- The primary analysis pooled validation and confirmation. The retrospective switching comparison uses validation alone for decisions and confirmation for evaluation. Model responses to shared questions are correlated.
