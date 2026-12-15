![Midlayer Recall — When a wrong answer leads, too](assets/midlayer-recall.png)

# A mid-layer lead can overstate factual recall

Ask Qwen3-8B where Chang Beer comes from and it picks *China*. Start the answer with `Th` and it completes *Thailand* with near certainty. Start with `Viet` and it completes *Vietnam* just as confidently. Either clue makes it easy to finish a country name. Only one leads to the right country.

Go back one step, before the model sees either clue. A readout of its middle layers ranks `Th` above the first token of *China*. It looks as though the model recalled the fact and then abandoned it. But if *China* gains ground late, several alternatives could have ranked above it earlier.

**How often does a plausible wrong answer take the same lead?** On eligible Qwen3-8B errors in TriviaQA, the correct token leads **39.5%** of the time. A wrong alternative leads **36.1%** of the time.

## A lead needs a baseline

We take the most likely starting token for each English letter and digit and let the model finish each answer. We study questions where the model's greedy answer is wrong, yet a correct answer with a different first token appears in this pool. We also need a **foil**, a plausible mistake on the same question. Among wrong answers that start differently from both the greedy answer and every correct answer, we choose the one with the highest mean token log probability.

At the last position of the original prompt, a ridge readout converts intermediate states to token scores. A token *leads* if its average score across the middle layers exceeds that of the eventual greedy winner. In the Chang Beer example, `Th` leads and `Viet` trails. Across questions, we count how often each alternative leads.

![Qwen3-8B correct and foil lead rates are 39.5% and 36.1% on TriviaQA, versus 46.7% and 21.7% on PopQA. The lavender segment counts shared leads.](assets/paired-leads.svg)

On **TriviaQA**, the correct token leads on 116 of 294 eligible errors. The foil shares 64 of those leads. That leaves 52 questions where only the correct token leads and 42 where only the foil leads. When both lead or neither does, the question contributes zero. The **excess lead rate** is therefore (52 − 42) / 294, or **3.4 percentage points**.

On **PopQA**, the gap reaches **25.0 points**. About two thirds of the increase comes from the foil leading less often. Two checks show how much the gap depends on the readout and the rival we choose.

- With the raw logit lens, the Qwen3-8B PopQA gap falls to **8.2 points**.
- Holding 175 Qwen3-4B PopQA errors and a shared readout fixed, we get **22.9 points** with the original foil and **8.0** when we match the foil to the correct token by final first-token score.

We interpret a gap only when the readout also distinguishes correct tokens from foils on questions the model gets right. Six of ten model–dataset pairs pass this check with the fitted readout. Only the two Qwen3 models show large PopQA gaps. A gap measures what the readout can distinguish, leaving open which errors later layers caused.

## Beating one answer can still leave you second

Once the model has written a candidate, a probe can use its hidden state at the last answer token to score that candidate. Suppose the probe ranks *Thailand* above *China*. It can still pick *Vietnam*.

We hold the scores fixed and change only the competition. First we compare the best correct answer to the greedy error. Then we let every other answer in the same pool compete.

![Across five models on TriviaQA, a correct answer beats the greedy error 1,024 times and beats every wrong answer 541 times. Other rivals erase 483 wins.](assets/answer-competition.svg)

Across five models on TriviaQA, **483 of 1,024 wins disappear** when the other candidates enter. On Qwen3-8B the probe achieves a candidate-level AUC of 0.937. Always taking its top answer fixes 93 errors but replaces 202 correct answers with wrong ones.

### When to keep the original answer

A selector can also leave the greedy answer alone. In an exploratory analysis, we combine the probe score with summed answer log probability and switch only when a challenger clears a margin. We choose the weight and margin on 500 validation questions per model, aiming to correct as many errors as possible within the loss budget of summed log probability.

| Full-pool rule | Errors fixed | Correct answers lost | Net correct |
| --- | ---: | ---: | ---: |
| Highest probe score | **344** | 508 | −164 |
| Summed log probability | 89 | 20 | +69 |
| Combined score | 298 | 184 | **+114** |
| Combined score with a switch margin | 120 | **19** | +101 |

The table pools the 1,000 confirmation questions per model across five models. The charts above use validation and confirmation together. Compared with summed log probability, the switch rule fixes **31 more errors** at a similar cost. Dropping the margin gives the highest net gain, but spoils 184 correct answers instead of 19.

The same lesson applies at both stages. To interpret a lead, check how a plausible rival fares on the same question. To act on a score, let every rival compete and count the correct answers the change would displace.

## Reproduce the results

### Verify the scores and rebuild both charts on CPU

Start with Python 3.10 or later. The [numerical release](https://github.com/MarrytheToilet/midlayer-recall/releases/tag/numerics-v1) contains per-question margins, candidate scores and a checker. After downloading the archive and installing NumPy and SciPy, the remaining steps run offline without model weights.

```bash
git clone https://github.com/MarrytheToilet/midlayer-recall.git
cd midlayer-recall
python -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.24' 'scipy>=1.10'

mkdir -p outputs
curl -sSfL --retry 3 -o outputs/numerics-v1.zip \
  https://github.com/MarrytheToilet/midlayer-recall/releases/download/numerics-v1/midlayer-recall-numerics-v1.zip
echo '3fec8b944034acf93215748088ed6d37919aff940ce1818d57e71628055d913d  outputs/numerics-v1.zip' | sha256sum -c -
python -m zipfile -e outputs/numerics-v1.zip outputs/numerics-v1

(cd outputs/numerics-v1 && python verify.py)
python scripts/plot_readme.py outputs/numerics-v1 --output outputs/charts
```

The checker ends with `All numerical checks passed.` It recomputes the paired comparisons, checks the alternative foils and refits all 20 switching settings on validation before scoring confirmation. The plotting script prints the counts behind the examples and table, and writes both SVGs to `outputs/charts/`.

<details>
<summary><strong>Regenerate the model outputs with CUDA</strong></summary>

Run the following from the repository root in a fresh checkout. The example uses Qwen3-8B for inference in FP32. Place the checkpoint with its tokenizer under `$HOME/models/Qwen3-8B`. The original data preparation also uses the Qwen2.5-7B-Instruct and Qwen2.5-0.5B-Instruct tokenizers in the corresponding directories. The preparation scripts download pinned dataset versions and refuse to overwrite frozen splits.

```bash
python -m pip install -e '.[publication,test]'
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1
python -m pytest -q

models="$HOME/models"
python scripts/prepare_data.py --download \
  --revision 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f \
  --model "$models/Qwen2.5-7B-Instruct" --output data/triviaqa
python scripts/prepare_popqa_pairs.py --model "$models/Qwen2.5-0.5B-Instruct"
python scripts/prepare_flip_supp_data.py
```

Generate the branches, fit each readout on 500 discovery questions and trace the held-out questions. The two analysis commands report the excess as a fraction in the `H6.excess` field. Multiply by 100 for percentage points.

```bash
model=Qwen3-8B
trivia=configs/flip_protocol_20261203.json
pop=configs/flip_popqa_protocol_20261203.json
splits=discovery,validation,confirmation

python scripts/run_flip.py --protocol "$trivia" --model "$models/$model" \
  --output "outputs/flip/$model" --splits "$splits"
python scripts/run_flip.py --protocol "$pop" --model "$models/$model" \
  --output "outputs/flip_popqa/$model" --splits "$splits"

python scripts/analyze_flip_confirm.py --protocol "$trivia" \
  --runs "outputs/flip/$model" --split validation,confirmation \
  --output "outputs/$model-trivia.json"
python scripts/analyze_flip_popqa.py --protocol "$pop" \
  --runs "outputs/flip_popqa/$model" --split validation,confirmation \
  --output "outputs/$model-pop.json"
```

For the answer probe, generate a separate training pool on 2,000 additional TriviaQA questions. The probe reuses the evaluation pools from the first experiment.

```bash
probe="outputs/flip_supp/$model"
python scripts/run_flip.py --protocol configs/flip_supp_protocol_20261203.json \
  --model "$models/$model" --output "$probe" --stages pools --pool-splits probe_train
python scripts/run_flip_probe.py --model "$models/$model" \
  --train "$probe" --test "outputs/flip/$model"
```

The probe writes `probe_results.json` and `probe_test_scores.npz` under `$probe`. To cover all five models, repeat the inference and probe steps with the other checkpoint names in the [experiment protocol](configs/flip_protocol_20261203.json). Reuse the same frozen question splits.

</details>
