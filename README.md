<p align="center">
  <img src="assets/midlayer-recall.png" width="100%" alt="Midlayer Recall — When a wrong answer leads, too">
</p>

<p align="center">
  <strong>Looks Can Be Deceiving: Distractor Choice Shapes Evidence for Factual Recall in LLMs</strong>
</p>
<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#the-paired-test">Method</a> &nbsp;·&nbsp;
  <a href="#what-the-readout-reveals">Results</a> &nbsp;·&nbsp;
  <a href="#the-popqa-peak-test">Peak test</a> &nbsp;·&nbsp;
  <a href="scores/">Scores</a> &nbsp;·&nbsp;
  <a href="#full-reproduction">Full reproduction</a>
</p>

Ask Qwen3-8B where Chang Beer comes from and it answers **China**. A readout of its middle layers puts the start of **Thailand** ahead of China. It looks as if the model knew the answer and changed its mind.

There is another explanation. If China rises late, several countries could have been ahead of it. To tell how much the lead says about Thailand, we need to see what happens to a plausible wrong answer on the **same question**.

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="On the original question, Th leads China by 0.35 logits and Viet trails by 3.69. Only the correct start leads, so the pair contributes plus one."></a>
</p>

> **The rival matters.** On eligible Qwen3-8B errors in TriviaQA, the correct start leads **39.5%** of the time. A plausible wrong start leads **36.1%** of the time. On PopQA, changing which wrong answers compete in an eight-rival test lowers pass rates by **13–16 percentage points** under uniform sampling and **less than two** when each pool supplies its strongest rivals.

## Quick start

Download and extract the **entire repository**. Keep both ZIPs in [scores/](scores/) intact. They contain the paired and selection scores (6 MiB) and the main PopQA peak counts (18 KiB). Run these commands from the repository root with Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.24' 'scipy>=1.10'
python scripts/reproduce.py quick
python scripts/reproduce.py peaks
```

Both commands verify their archive and run offline on CPU. No checkpoints or benchmark downloads are needed.

- `quick` prints `All numerical checks passed.` and writes two charts and a CSV to `outputs/quick/`.
- `peaks` recomputes the [eight-rival test](docs/popqa_decoys.md#recompute-from-the-saved-counts) from paired counts and writes two CSVs to `outputs/quick/peaks/`.

| Output | What to check |
| :--- | :--- |
| [`paired-leads.svg`](assets/paired-leads.svg) | Qwen3-8B excess of **+3.4** points on TriviaQA and **+25.0** on PopQA |
| [`answer-competition.svg`](assets/answer-competition.svg) | **1,024** wins against the original error, **541** against all errors |
| `peaks/comparisons.csv` | Compare `uniform` with `top_final` and see `seeded` for verdict changes |
| `peaks/strength.csv` | Chance of drawing a rival at least as strong as the correct start at the final layer |
| `selectors.csv` | Probe AUC, corrections, losses and net changes for all five models |

<details>
<summary>Use separate copies of the score archives</summary>

```bash
python scripts/reproduce.py quick --archive /path/to/midlayer-recall-numerics-v1.zip
python scripts/reproduce.py peaks --archive /path/to/popqa-peaks-v1.zip
```

The checker uses the repository's own code to verify the paired estimates, alternative rivals and 20 validation-selected switching settings. Rebuilding the layer trajectories and hidden-state projections requires the [model runs](docs/reproduction.md).

</details>

## The paired test

1. **Find two alternatives.** For each English letter and digit, let the model complete a branch from its most probable token starting with that character. Rank completions by mean token log probability. Keep errors where the top correct answer starts differently from the greedy answer and a plausible mistake starts differently from both. The highest-ranked such mistake is the *foil*. For Chang Beer it is Vietnam.
2. **Return to the original question.** Before supplying any answer text, apply a ridge readout at the last prompt position. Compare both starts with the same eventual greedy choice. A start *leads* when its average logit margin is positive across blocks at relative depths from 40% up to, but excluding, 70%. For Qwen3-8B these are blocks 15–25.
3. **Count disagreements.** If only the correct start leads, add one. If only the foil leads, subtract one. Both and neither contribute zero. Divide by **all eligible errors** to obtain the excess lead rate.

For Qwen3-8B on TriviaQA, 64 of the 116 correct leads are shared. Only the correct start leads on 52 questions and only the foil leads on 42. That gives **(52 − 42) / 294 = 3.4 percentage points**. Those ten extra leads are a difference between counts. They do not identify ten facts the model recalled.

## What the readout reveals

<p align="center">
  <a href="assets/lead-rates.png"><img src="assets/lead-rates.png" width="60%" alt="Correct and foil lead rates by transformer block. They track closely on Qwen3-8B TriviaQA and Llama-3.2-3B PopQA, and separate on both Qwen3 models on PopQA."></a>
  <br>
  <sub>Each point tests one block. The paired test averages each question’s margin across the shaded blocks before checking its sign.</sub>
</p>

| Qwen3-8B | Eligible errors | Correct leads | Foil leads | Excess |
| :--- | ---: | ---: | ---: | ---: |
| TriviaQA | 294 | 39.5% | 36.1% | **+3.4 pp** |
| PopQA | 184 | 46.7% | 21.7% | **+25.0 pp** |

**Fewer foil leads account for two thirds of the increase.** The correct rate rises by 7.2 points while the foil rate falls by 14.4. The size of the gap depends on how we score and choose the alternatives. With the raw readout, the Qwen3-8B PopQA excess falls to 8.2 points. On 175 fixed Qwen3-4B PopQA errors with a shared readout, matching foils by final first-token score reduces the excess from 22.9 to 8.0 points.

We first check whether the readout distinguishes correct starts from foils on questions the model answers correctly. Six of ten model–dataset pairs pass this check. Only the two Qwen3 models pass on both datasets. A lead alone cannot establish that the model recalled a fact and later suppressed it.

## The PopQA peak test

Would a test of factual recall give the same verdict if we changed only the wrong answers? We independently implemented the [peak criterion of Ruscio and Thompson](https://arxiv.org/html/2603.13911v2). Each first token gets its highest score across 40–90% of the model’s depth. The correct start passes if its peak beats the peak of **every one of eight rivals**.

We keep the prompt, target, final winner and all token scores fixed. One pool supplies answers to **other questions about the same relation**, the other supplies **wrong answers generated for this question**. Both exclude the winner and recognized correct starts. We average over all uniform draws of eight distinct starts from each pool.

| Raw readout | Eligible questions | Same relation | Same question | Drop (pp) | Drop using top eight (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 420 | 26.45% | 13.49% | **12.96** | 0.24 |
| Qwen3-8B | 408 | 27.79% | 13.55% | **14.24** | 0.74 |
| Llama-3.1-8B | 373 | 34.57% | 18.34% | **16.24** | 1.61 |

The three-example prompts use 500 PopQA questions per model. We keep first-token errors with enough rivals on both sides. This differs from the chat sample above. Drops use unrounded rates. In one fixed draw for Qwen3-8B, **72 questions went from pass to fail and 15 from fail to pass**.

<p align="center">
  <a href="assets/rival-strength.png"><img src="assets/rival-strength.png" width="55%" alt="Chance that at least one of eight rivals matches or beats the target’s final first-token score. For Qwen3-8B this rises from 58.8% to 84.4%."></a>
  <br>
  <sub>How often does a uniform draw include a rival at least as strong as the correct start at the final layer?</sub>
</p>

**The sampling rule changes the comparison.** Uniform draws from the same question more often include a strong rival. If both pools supply their eight highest-scoring starts at the final layer, the gaps shrink below two points and all three paired 95% intervals include zero. Reporting the source and the sampling rule together makes a pass rate interpretable. The [experiment guide](docs/popqa_decoys.md) covers the other readouts, matched rivals and per-question decisions.

## Recognizing an answer and choosing one

<p align="center">
  <a href="assets/hidden-states.png"><img src="assets/hidden-states.png" width="100%" alt="Qwen3-8B at block 22 on 294 TriviaQA errors. The correct answer beats its foil in 51.0% of projected pairs at the first token and 86.7% at the last. The right panels summarize five models across seven depths."></a>
  <br>
  <sub>Each dot pairs the correct answer with one foil. At block 22, the correct answer scores higher on 150 of 294 errors at its first token and 255 at its last. The projection here is fitted separately from the selector below.</sub>
</p>

On the Chang Beer question, the probe scores Thailand above Vietnam after reading both answers. Yet it ranks **China first, Thailand second and Vietnam twelfth** out of 36 candidates. The user still gets China.

To isolate the role of competition, we keep every probe score fixed. Across five models on TriviaQA, the best correct candidate beats the original error **1,024** times. Another wrong answer already ranks higher in **483** of those cases.

![Probe wins against one rival and the full pool, with per-model counts. Of 1,546 eligible errors, 541 are corrected.](assets/answer-competition.svg)

### What users gain and lose

Always returning the probe's favorite answer reduces accuracy in every tested model. Of the **802** correct defaults it overturns, **704** had a correct candidate that beat the designated foil.

| Model | Probe AUC | Fixed | Spoiled | Probe net | Sum log-prob. net |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 0.889 | 78 | 107 | −29 | +44 |
| Llama-3.2-3B | 0.953 | 133 | 192 | −59 | +25 |
| Llama-3.1-8B | 0.971 | 115 | 170 | −55 | +30 |
| Qwen3-4B | 0.938 | 122 | 131 | −9 | +6 |
| Qwen3-8B | 0.937 | 93 | 202 | −109 | +11 |
| **All five** | — | **541** | **802** | **−261** | **+116** |

Counts compare complete answers with greedy decoding on 1,500 TriviaQA questions per model. Only 1,546 of the 4,116 greedy errors had a correct candidate available. Summed log probability improves exact match, with 96 of its 116 net gains coming from shorter replacements.

### What changes when the pool grows?

We keep the original answer, add alternatives in order of decreasing mean token log probability and hold the probe scores fixed. This exploratory analysis reuses the 1,000 confirmation questions per model from the results above, giving 5,000 responses.

| Candidates | Fixed | Spoiled | Net vs. greedy |
| ---: | ---: | ---: | ---: |
| 2 | 110 | 63 | +47 |
| 5 | 285 | 176 | **+109** |
| 10 | 344 | 275 | +69 |
| Full pool | 344 | 508 | **−164** |

Expanding from five candidates to the full pool adds **59 corrections and 332 losses**. The same probe improves accuracy with five candidates and reduces it with the full pool in all five models.

<details>
<summary>Exploratory result · When should the system keep its original answer?</summary>

We combine the probe and summed log probability, then require a challenger to clear a margin before replacing the original answer. We tune the weight and margin on 500 validation questions per model and report the 1,000 confirmation questions per model below. These questions also contributed to the pooled analysis above.

| Full-pool rule | Fixed | Spoiled | Net |
| :--- | ---: | ---: | ---: |
| Probe | 344 | 508 | −164 |
| Summed log probability | 89 | 20 | +69 |
| Combined score | 298 | 184 | +114 |
| Combined score with a margin | 120 | 19 | +101 |

The margin protects more correct defaults but passes up some repairs. An equally tuned likelihood-only policy would help isolate how much the hidden states add.

</details>

## Full reproduction

For the five-model run, use a fresh checkout with CUDA, local checkpoints, the DoLa implementation and a TeX installation. The [setup and stage guide](docs/reproduction.md) lists the exact inputs, commands and outputs.

```bash
# Print all stages without loading a model or downloading data.
python scripts/reproduce.py full --dry-run

# After setting up the dependencies and checkpoints
python -m pip install -e '.[publication,test]'
python scripts/reproduce.py full --models-dir "$HOME/models"
```

| Stage | Entry point | Output |
| :--- | :--- | :--- |
| Freeze questions | `full --stage prepare` | TriviaQA and PopQA splits, probe training questions |
| Validate implementation | `full --stage d0` | 24 question checks and a batch comparison |
| Run five models | `full --stage infer` | Branches, fitted readouts, traces, probes, hidden states and DoLa |
| Vary the foil | `full --stage foils` | Shared and raw readouts on fixed Qwen3-4B questions |
| Aggregate results | `full --stage analyze` | Reports, tables, figures and numerical archive |

Append the stage arguments to `python scripts/reproduce.py`. The frozen protocols specify the [TriviaQA](configs/flip_protocol_20261203.json), [PopQA](configs/flip_popqa_protocol_20261203.json) and [answer selection](configs/flip_supp_protocol_20261203.json) experiments.

For the [three-model peak experiment](docs/popqa_decoys.md#run-from-model-checkpoints), keep the PopQA inputs and traces from the five-model run. Switch to the separate Transformers 4.57.1 environment in the guide. Preview the commands, then run them with a fresh output directory.

```bash
python scripts/reproduce.py peaks --models-dir "$HOME/models" --dry-run
python scripts/reproduce.py peaks --models-dir "$HOME/models" --out outputs/popqa_decoys_new
```
