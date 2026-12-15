# Midlayer Recall

When a language model gives a wrong answer, a middle layer may still rank the correct first token above the eventual winner. How often would a plausible **wrong** answer to the same question also take the lead?

This repository implements a paired comparison on TriviaQA and PopQA. It also measures how often a probe that recognizes a correct answer can select it from an entire pool of alternatives.

[Numerical checks](docs/numerics.md) · [Robustness checks](docs/robustness.md) · [研究设计（中文）](RESEARCH_PLAN.md)

## The paired comparison

For each eligible error, hold the question and the greedy winner fixed. Compare the correct first token and a rival first token from a high-scoring incorrect answer (the *foil*) against that winner. Both comparisons use the last prompt position before generation.

| Correct token leads | Foil leads | Contribution to the paired excess |
| --- | --- | ---: |
| Yes | No | +1 |
| No | Yes | −1 |
| Yes | Yes | 0 |
| No | No | 0 |

The mean contribution gives the excess lead rate. Its magnitude depends on the readout, the choice of foil and which answers the branches can reach. For answer selection, count both corrected errors and formerly correct answers displaced by each selector.

## Verify the results without a GPU

Download the [numerical archive](https://github.com/MarrytheToilet/midlayer-recall/releases/download/numerics-v1/midlayer-recall-numerics-v1.zip) and unpack it in a fresh directory. The archive includes the checker, paired margins and candidate scores. Once NumPy and SciPy are installed, verification runs offline.

```bash
unzip midlayer-recall-numerics-v1.zip -d numerics
cd numerics
python -m pip install 'numpy>=1.24' 'scipy>=1.10'
python verify.py
```

The final line should read `All numerical checks passed.` See the [file guide](docs/numerics.md) for the array layout, thresholds and split definitions.

## Set up the full experiments

Use Python 3.10 or later. Run these commands at the repository root.

```bash
python -m pip install -e '.[publication,test]'
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

The tests use synthetic fixtures and small local models. Full inference runs require CUDA, local model checkpoints and access to the benchmark data.

## Reproduce a TriviaQA run

On a fresh checkout, set the tokenizer and model paths to your local checkpoints. The preparation step uses the pinned TriviaQA revision and the tokenizer used for the D0 checks. It refuses to overwrite a frozen manifest.

```bash
python scripts/prepare_data.py --download \
  --revision 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f \
  --model "$HOME/models/Qwen2.5-7B-Instruct" --output data/triviaqa

model=Qwen3-4B
protocol=configs/flip_protocol_20261203.json
run="outputs/flip/$model"
python scripts/run_flip.py --protocol "$protocol" \
  --model "$HOME/models/$model" --output "$run" \
  --stages pools,fit,trace --splits discovery,validation,confirmation
python scripts/analyze_flip_confirm.py --protocol "$protocol" \
  --runs "$run" --split validation,confirmation
```

Fit the readout on discovery questions only. The primary analysis pools validation and confirmation. The exploratory switching rule uses validation for tuning and confirmation for evaluation.

## Protocols and code

| Study | Specification | Entry points |
| --- | --- | --- |
| TriviaQA | [Primary protocol](configs/flip_protocol_20261203.json) | [Trace first tokens](scripts/run_flip.py) · [Analyze paired scores](scripts/analyze_flip_confirm.py) |
| PopQA | [Replication protocol](configs/flip_popqa_protocol_20261203.json) | [Prepare PopQA](scripts/prepare_popqa_pairs.py) · [Freeze supplementary splits](scripts/prepare_flip_supp_data.py) · [Analyze results](scripts/analyze_flip_popqa.py) |
| Answer selection | [Supplementary protocol](configs/flip_supp_protocol_20261203.json) | [Fit probes](scripts/run_flip_probe.py) · [Evaluate switching](scripts/audit_flip_switch.py) |
| Sensitivity | [Analysis design](docs/robustness.md) | [Vary the foil](scripts/audit_flip_foils.py) · [Check answer boundaries](scripts/audit_flip_choices.py) |

Model weights, raw questions, generated answers, hidden states and machine-specific configuration stay local. Use the original model and dataset providers for access.
