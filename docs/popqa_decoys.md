# How rival selection affects the PopQA peak test

We implemented the first-token readability test described by [Ruscio and Thompson, §4 and Appendix B](https://arxiv.org/html/2603.13911v2). On each question a reader assigns each token its **own** maximum score between 40% and 90% of depth, inclusive. The gold start has to beat every sampled rival strictly. A tie fails. Three-reader consensus requires the raw lens, an affine ridge lens and a contrastive probe to pass on the **same** rival set.

This is an independent implementation. We chose the demonstration IDs, sets of random draws and probe initialization. The checkpoints and split implementation can also differ from the published study. We test readout sensitivity only. The paper's editing experiments are outside this comparison.

## Recompute from the saved counts

Keep [popqa-peaks-v1.zip](../scores/popqa-peaks-v1.zip) intact. This 18 KiB archive covers the main three-example, raw-readout test with eight rivals. It contains one row of counts per eligible model–question pair and two small reference tables. Full score arrays, training outputs and secondary analyses stay out of the download.

From the repository root with Python 3.10 or newer, run

```bash
python -m pip install 'numpy>=1.24'
python scripts/reproduce.py peaks
```

The CPU check verifies SHA-256 `23d1a20911830ac55fca0fd00c15c1527a8954558a03ecd04fbf65f2c2e23936` and reads `counts.csv` offline. For each pool, the row gives the pool size and the number of starts the target beats by peak score, by final score, and by peak score within the top eight and within one fixed draw. This preserves the pairing for all 1,201 records across the three models.

The runner recomputes two tables, checks them against the full run and writes them to `outputs/quick/peaks/`.

- `comparisons.csv` gives the two pass rates and their paired difference in percentage points, including bootstrap intervals. Compare `uniform` with `top_final`. Use `seeded` for the integer counts of pass-to-fail and fail-to-pass changes.
- `strength.csv` gives the probability in percent that at least one sampled rival matches or beats the target at the final layer. It is the complement of the probability that the target beats all eight by final score.

Reconstructing individual rival identities, changing the readout or matching new rival sets requires the model run below.

## Run from model checkpoints

Use the full checkout with its [prepared PopQA inputs and archived pools](reproduction.md). Point `--models-dir` at the parent directory of the local Hugging Face checkpoints `Qwen3-4B`, `Qwen3-8B` and `Llama-3.1-8B-Instruct`. The reference experiment uses `data/popqa/test.tsv` from [akariasai/PopQA](https://huggingface.co/datasets/akariasai/PopQA) at revision `098765c79ea10a2cb19c828324e33281b8336ec0`. The reader verifies the TSV digest. D0 uses the discovery file in `data/flip_supp/`. The chat replay also uses that directory's validation and confirmation files, `data/popqa/frozen_v2/discovery_questions.jsonl`, and each model's validation and confirmation pools and traces in `outputs/flip_popqa/`. These inputs and the weights reside outside the score bundle.

The run used one A800 80 GB, Python 3.12.3, PyTorch 2.12.1+cu130, Transformers 4.57.1 and NumPy 2.4.6. Use a **separate environment** because the five-model pipeline uses a different Transformers version. Install a CUDA build of PyTorch in that environment before running the commands below. Run from the repository root. The command sets the Python import path for each stage.

```bash
python -m pip install 'transformers==4.57.1' accelerate numpy scipy
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python scripts/reproduce.py peaks --models-dir "$HOME/models" --dry-run
python scripts/reproduce.py peaks --models-dir "$HOME/models" --out outputs/popqa_decoys_new
```

The runner requires a new or empty output directory. It checks 24 discovery examples per model before generating branches, scoring the three-example prompts and replaying the chat traces. It then runs the primary analysis, fits the probes and computes the follow-up. Use `PYTHONPATH=src python scripts/popqa_peak_counts.py outputs/popqa_decoys_new --pack outputs/my-run.zip` to package the main counts from your run. The offline checker expects the published archive digest.

Run the unit checks with `PYTHONPATH=src python -m pytest -q tests/test_popqa_decoys.py tests/test_reproduce.py` after installing pytest. Output metadata records versions, input and code hashes, shard sizes, fit diagnostics and reconstruction errors.

## Reading the full model outputs

- `populations.csv` reports denominators. In **reference**, shuffle the TSV with Python seed 0, evaluate the first 500 records, set aside the next 1,500 for fitting and use demonstrations 2775680, 3076209 and 5660510. For each prompt, tokenize the first alias after a space. Keep failures where that token loses to the highest-scoring content token (contains an ASCII letter or digit). A full generated answer may still be accepted. The gate requires over 70% of accepted generations to begin with a recognized alias token. The native columns allow the winner and use up to eight same-relation starts after excluding the item's alias starts.
- In **chat**, reuse the original validation and confirmation traces, prompts, targets and generated branches. Only the 7,531 frozen discovery questions supply other-question starts. The ridge fit uses 450 discovery prompts with 50 for validation. This checks transfer to the existing error sample. The two analyses can overlap in questions. Keep them separate.
- `comparisons.csv` and `paired_records.csv` implement the [initial plan](../configs/popqa_decoys_20261227.json). The paired analysis excludes the winner and all recognized correct starts on both sides. Each record must have eight distinct eligible first-token IDs in each pool for every value of k. The relation bank contains other questions' canonical starts with the same property. The same-question bank contains starts from wrong completions under the specified matching rule, one branch for each English letter or digit. A shared token need not identify the same full entity. For the raw prompts, branch completion uses a 16-token cap and stops at a line break or EOS.
- `uniform` integrates all equally likely sets without replacement. If the target beats b of n rivals, its pass probability is C(b,k)/C(n,k). The gap is the mean of the within-record differences, relation minus same, in percentage points. The 95% intervals resample records 10,000 times with both pools kept together. They are descriptive, conditional on the fitted readers and pools. The per-record probabilities already integrate rival draws. Each model is analyzed separately.
- `seeded` gives integer discordant counts for one nested draw (20261227). Uniform counts are expectations. For independent draws with pass probabilities p and q, expected turnover is p(1−q) + q(1−p). Repeating a draw from the same bank also produces turnover. `extra_turnover` subtracts the average of the two repeat baselines, yielding the mean squared difference in pass probabilities, scaled by 100. Raw turnover includes sampling noise.
- `top_final` takes the k highest final first-token scores in each bank. This equalizes the ranking rule only. `top_branch` changes both source and sampling by using the highest mean sequence log probabilities only on the same-question side. `allow_winner` restores winner eligibility in both paired pools.
- `followup.csv`, `seeded_decisions.csv` and `final_scores.csv` cover the **exploratory** [follow-up](../configs/popqa_decoys_followup_20261227.json) on the same reference records. The rank-128 probe uses 1,346 eligible training items and 150 validation items. Three color questions have no eligible training rival, and one target lacks an ASCII content start. For each seed the random-label control shares the candidates, initial weights, batches and validation split. Seeds 0, 1 and 2 train independently. Seed −1 denotes readers without a probe. Consensus intersects the per-rival wins before computing the draw probability.
- In `original_0.5`, `disjoint_0.5` and `matched_0.5`, keep the same records throughout. Start with both original pools, remove shared IDs, then match disjoint starts one to one in descending order within 0.5 natural log units. At least eight pairs are required. As a further check, `nearest_0.5` minimizes absolute distance at the same maximum pair count. Repeat at 0.25 and 1.0. Both matching rules use final scores only.
- Two extra exploratory rows test concentration of shared starts. `relation_vs_intersection` draws from the full relation pool versus the subset also generated as wrong starts on this prompt. `original_on_intersection_subset` restores the ordinary same-question comparison on exactly those items. Both require eight shared IDs. These rows and the minimum-distance assignment were added after inspecting overlap. The follow-up reuses the evaluation questions and cannot serve as fresh confirmation.
- `relation_sensitivity.csv` omits each observed relation once from the eight-rival raw peak contrast. This post hoc check keeps scores and pools fixed. It tests whether one relation dominates the overall estimate. Individual relation rows can be very small.
