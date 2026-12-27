# Reproduce the results

Run the commands from the repository root in Bash. Use **quick** for paired leads and answer selection, and **peaks** for the PopQA distractor experiment. Both commands can check the published scores offline. To generate new scores, run **full** first and then [run the peak experiment from checkpoints](popqa_decoys.md#run-from-model-checkpoints).

## Check the released scores on CPU

Extract the full repository ZIP, including both [score archives](../scores/). Leave the inner ZIPs intact. From the repository root, use Python 3.10 or newer in a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.24' 'scipy>=1.10'
python scripts/reproduce.py quick
python scripts/reproduce.py peaks
```

After dependency installation, even the first run works offline. The `peaks` command checks [the main PopQA comparisons and rival strength](popqa_decoys.md#recompute-from-the-saved-counts) and writes them to `outputs/quick/peaks/`.

The `quick` command reads `scores/midlayer-recall-numerics-v1.zip` from the checkout. If that file is missing, it also checks for a copy cached by older versions in `outputs/`. To override both paths or choose a different output directory, run

```bash
python scripts/reproduce.py quick \
    --archive /path/to/midlayer-recall-numerics-v1.zip \
    --out outputs/quick
```

For `quick`, every path checks SHA-256 `3fec8b944034acf93215748088ed6d37919aff940ce1818d57e71628055d913d`. If verification fails, restore the original score ZIP. Repacking the files changes the digest. The runner reads `numeric/` and `checks/` from the archive and executes the scripts in this checkout.

Look for `All numerical checks passed.` in the log. The two SVGs in `outputs/quick/` visualize the paired counts and the effect of adding rivals. The CSV reports candidate AUC and answer-level gains and losses relative to greedy decoding. Compare the outputs with the [README results](../README.md#what-the-readout-reveals).

## Run from checkpoints

Start in a fresh checkout. The preparation stage protects frozen datasets from replacement. Later stages write to fixed locations, so keep separate checkouts for runs you want to compare. To inspect every command without downloading data, loading models or writing files, run

```bash
python scripts/reproduce.py full --dry-run
```

### 1. Set up the environment

Use Linux with a CUDA-capable installation of PyTorch. The model runs use FP32 and load one checkpoint at a time. Allow space for the 8B weights, activations, decoding cache and fitted readouts. The CPU option below applies only to D0.

The figure renderer uses `pdflatex`, TikZ, Times and the LaTeX standalone class. On Debian or Ubuntu, install the TeX dependencies with

```bash
sudo apt-get install texlive-latex-extra texlive-pictures texlive-fonts-recommended
```

In the Python environment with PyTorch installed, run

```bash
python -m pip install -e '.[publication,test]'
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
python -m pytest -q
```

### 2. Prepare model files and DoLa

The two Llama checkpoints require access through your Hugging Face account. Once access is granted, sign in with `hf auth login`. Skip downloads for checkpoints you already have. Each directory must retain the checkpoint name shown below.

```bash
models="$HOME/models"
mkdir -p "$models"
for id in Qwen/Qwen2.5-0.5B-Instruct \
          meta-llama/Llama-3.2-3B-Instruct \
          meta-llama/Llama-3.1-8B-Instruct \
          Qwen/Qwen3-4B Qwen/Qwen3-8B
do
    hf download "$id" --local-dir "$models/$(basename "$id")"
done

# The split builder uses this tokenizer only.
hf download Qwen/Qwen2.5-7B-Instruct \
    --include 'tokenizer*' '*.json' '*.jinja' 'merges.txt' \
    --local-dir "$models/Qwen2.5-7B-Instruct"

hf download transformers-community/dola custom_generate/generate.py \
    --local-dir outputs/dola
```

Review the downloaded Python file before running inference. The DoLa comparison imports it directly. To use a reviewed local copy, pass `--dola-impl /path/to/generate.py` to `full` or the `infer` stage.

The dataset builders use these revisions.

| Dataset | Split or file | Revision |
| :--- | :--- | :--- |
| `mandarjoshi/trivia_qa` | `rc.wikipedia.nocontext` validation | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` |
| `akariasai/PopQA` | `test.tsv` | `098765c79ea10a2cb19c828324e33281b8336ec0` |

The numerical release does not pin every upstream checkpoint and DoLa revision. Record the model and tokenizer revisions, the DoLa file hash and your environment with each run. To repeat a download at a known revision, add `--revision <commit>` to the relevant `hf download` command.

```bash
mkdir -p outputs/reproduction
git rev-parse HEAD > outputs/reproduction/code-revision.txt
python -m pip freeze > outputs/reproduction/environment.txt
sha256sum outputs/dola/custom_generate/generate.py > outputs/reproduction/dola.sha256
```

### 3. Run all stages or resume a stage

For one uninterrupted run, use

```bash
python scripts/reproduce.py full --models-dir "$HOME/models"
```

For staged execution, use the following commands in order. Each command runs only the named stage. The default model root is `$HOME/models`. If you use a different root, pass `--models-dir` to each stage that loads a model or tokenizer.

```bash
python scripts/reproduce.py full --stage prepare
python scripts/reproduce.py full --stage d0
python scripts/reproduce.py full --stage infer
python scripts/reproduce.py full --stage foils
python scripts/reproduce.py full --stage analyze
```

| Stage | Inputs and checks | Outputs |
| :--- | :--- | :--- |
| `prepare` | Download and freeze questions before scoring. Reserve separate probe training questions. | `data/triviaqa/`, `data/popqa/frozen_v2/`, `data/flip_supp/` |
| `d0` | Inspect tokenization and validate 24 questions on Qwen2.5-0.5B, including a batch comparison. | `outputs/preflight.json`, `outputs/reproduction/d0/` |
| `infer` | Generate branches, fit readouts on discovery questions and trace the held-out splits. Train and score answer probes, extract states and run DoLa. | One folder per model under `outputs/flip/`, `outputs/flip_popqa/` and `outputs/flip_supp/` |
| `foils` | Vary the wrong alternative and readout on fixed Qwen3-4B questions. | `outputs/flip_camera_revision/robustness/`, including `shared_fit.csv`, `full_items.csv` and `full_foils.csv` |
| `analyze` | Aggregate all five models, vary depth bands, tune the switching rule on validation and evaluate on confirmation. | Reports, figures and a new numerical archive |

For CPU validation, use `python scripts/reproduce.py full --stage d0 --d0-device cpu`. Inspect the checks before starting inference. If preparation already completed, keep the frozen inputs and start at the next unfinished stage.

To run one model at a time, replace the single `infer` command with one invocation per checkpoint. For example,

```bash
python scripts/reproduce.py full --stage infer --model Qwen3-8B
```

Use `python scripts/reproduce.py full --help` for the supported names. The final analysis needs results for all five models. To rebuild the reports from existing runs, retain the frozen data, all three model output trees and the foil CSVs, then run `full --stage analyze`. The numerical ZIP alone lacks the underlying traces and hidden states.

### 4. Check the outputs

- `reports/flip_confirm.json` and `outputs/reproduction/popqa.json` contain the benchmark estimates. `outputs/reproduction/sensitivity.json` records the depth checks.
- `outputs/reproduction/tables/`, `generated/` and `figures/` under the same output root contain the generated tables, values and figures. The README uses static PNG exports for the overview, depth profiles and hidden states. The presentation of the regenerated figures can differ.
- `outputs/reproduction/paired-leads.svg`, `answer-competition.svg` and `selectors.csv` summarize your new scores. Compare them to `outputs/quick/` from the published release.
- `outputs/flip_camera_revision/midlayer-recall-numerics-v1.zip` contains the locally rebuilt numerical supplement. Each analysis replaces this file and leaves the published copy in `scores/` untouched.

A new run may differ with checkpoint revisions, tokenizer versions, hardware and library versions. Use `quick` and `peaks` without a model directory to check the published numerical targets.
