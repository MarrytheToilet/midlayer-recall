"""Fixed-pool candidate analysis; labels are used only after pool construction."""

from collections import Counter, defaultdict
import re

import numpy as np

from trace_qa.protocol import answer_metrics, normalize_trivia_answer as normalize_answer, select_candidate

CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
FILTER_VERSION = "research_plan_v20261030"
PREFIX = re.compile(r"^\s*(?:the answer is\b|i think\b|i don['’]t know\b|i['’]m not sure\b|i cannot\b|sorry\b)", re.I)


def clean_exclusion_reasons(candidate, accepted_answers):
    text = candidate["text"]
    reasons = []
    if len(candidate["answer_token_ids"]) > 20:
        reasons.append("answer_over_20_tokens")
    if len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", text)) >= 2:
        reasons.append("multiline_list")
    if ";" in text or "；" in text:
        reasons.append("semicolon_separated")
    if PREFIX.search(text):
        reasons.append("explanation_or_refusal_prefix")
    normalized = normalize_answer(text)
    for alias in accepted_answers:
        phrase = normalize_answer(alias)
        if phrase and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", normalized):
            reasons.append("contains_accepted_answer_phrase")
            break
    return reasons


def evaluate_pool(candidates, accepted_answers, gold_diagnostic=None):
    """Evaluate a complete label-free pool; original greedy is always index zero."""
    for candidate in candidates:
        candidate.update(answer_metrics(candidate["text"], accepted_answers)
                         if candidate["answer_token_ids"] else {"em": 0, "f1": 0.0})
    selected = {"greedy": {"index": 0, "fallback": False}}
    for method in ("ll_sum", "ll_mean", "suffix_ll_mean"):
        index, fallback = select_candidate(candidates, method)
        selected[method] = {"index": index, "fallback": fallback}
    for value in selected.values():
        winner = candidates[value["index"]]
        value.update(em=winner["em"], f1=winner["f1"])
    correct = [i for i, candidate in enumerate(candidates) if candidate["em"] and candidate["scorable"]]
    best_correct = max(correct, key=lambda i: candidates[i]["ll_mean"]) if correct else None
    native = candidates[0]
    margin = (native["ll_mean"] - candidates[best_correct]["ll_mean"]
              if best_correct is not None and native["scorable"] else None)
    hard = not native["em"] and best_correct is not None and margin is not None and margin >= 0
    exclusions = clean_exclusion_reasons(native, accepted_answers)
    if gold_diagnostic is not None:
        gold_diagnostic.update(answer_metrics(gold_diagnostic["text"], accepted_answers)
                               if gold_diagnostic["answer_token_ids"] else {"em": 0, "f1": 0.0})
    return {"selection": selected, "covered": bool(correct), "H": bool(hard),
            "H_clean": bool(hard and not exclusions), "H_clean_exclusion_reasons": exclusions,
            "best_correct_index": best_correct, "native_minus_best_correct_ll_mean": margin,
            "ll_wrong_outside_H": bool(correct and not selected["ll_mean"]["em"] and not hard),
            "unique_raw_candidates": len(candidates),
            "unique_normalized_answers": len({normalize_answer(c["text"]) for c in candidates})}


def generate_pool(runner, prompt_ids, budget):
    """No canonical answer or accepted aliases are accessible to this function."""
    cues = runner.char36_cues(prompt_ids)
    if set(cues) != set(CHARACTERS):
        raise RuntimeError("Tokenizer does not provide all 36 Char36 groups")
    candidates, indices = [], {}
    generated_tokens, forward_calls, pool_length_stops = 0, 0, 0
    branches = [("greedy", None, None), *[("char36", char, cues[char]) for char in CHARACTERS]]
    for kind, char, cue in branches:
        result = runner.generate(prompt_ids, budget, forced_cue=cue)
        if cue is not None and (not result.answer_token_ids or result.answer_token_ids[0] != cue):
            raise RuntimeError("A Char36 branch did not preserve its forced first token")
        raw = result.asdict()
        key = tuple(result.answer_token_ids)
        source = {"kind": kind, "character": char, "cue_token_id": cue}
        if key in indices:
            candidates[indices[key]]["sources"].append(source)
        else:
            indices[key] = len(candidates)
            candidates.append({**raw, "text": runner.tokenizer.decode(result.answer_token_ids, skip_special_tokens=True),
                               "sources": [source]})
        choices = len(result.answer_token_ids) + int(result.stop_reason == "eos")
        generated_tokens += choices - int(cue is not None)
        forward_calls += choices
        pool_length_stops += int(result.stop_reason == "length_limit")
    return candidates, cues, {"pool_generation_calls": len(branches),
                             "pool_prefill_tokens": len(prompt_ids) * len(branches),
                             "pool_new_generated_tokens_including_eos": generated_tokens,
                             "pool_forward_calls": forward_calls,
                             "pool_length_limit_branches": pool_length_stops}


def run_question(runner, row, budget=50, audit_scores=False):
    text, prompt = runner.prompt(row["question"])
    # Construct and score the entire ordinary candidate pool before accessing labels.
    candidates, cues, cost = generate_pool(runner, prompt, budget)
    canonical = runner.canonical_tokens(text, prompt, row["canonical_answer"])
    gold = None
    if canonical["prefix_stable"] and canonical["cue_token_id"] is not None:
        diagnostic = runner.generate(prompt, budget, forced_cue=canonical["cue_token_id"])
        gold = {**diagnostic.asdict(), "text": runner.tokenizer.decode(diagnostic.answer_token_ids, skip_special_tokens=True),
                "cue_token_id": canonical["cue_token_id"], "in_candidate_pool": False,
                "recovery_eligible": len(canonical["answer_token_ids"]) > 1}
        cost["gold_cue_prefill_tokens"] = len(prompt)
        cost["gold_cue_new_generated_tokens_including_eos"] = len(diagnostic.answer_token_ids) + int(diagnostic.stop_reason == "eos") - 1
    audit = None
    if audit_scores:
        # Sample different provenance paths, including an arbitrary Char36 forced cue.
        selected = list(dict.fromkeys([0, min(1, len(candidates) - 1)]))
        comparisons = []
        for index in selected:
            candidate = candidates[index]
            native = runner.teacher_logprobs(prompt, candidate["answer_token_ids"])
            delta = max((abs(a - b) for a, b in zip(native, candidate["token_logprobs"])), default=0.0)
            comparisons.append({"candidate_index": index, "max_abs_logprob_delta": delta,
                                "passed": len(native) == len(candidate["token_logprobs"]) and delta <= 1e-4})
        audit = {"comparisons": comparisons, "passed": all(c["passed"] for c in comparisons)}
        if not audit["passed"]:
            raise RuntimeError("Candidate generation scores disagree with independent native teacher forcing")
    evaluation = evaluate_pool(candidates, row["accepted_answers"], gold)
    return {"question_id": row["question_id"], "question": row["question"], "group_id": row["group_id"],
            "split": row["split"], "dataset_revision": row.get("dataset_revision"),
            "canonical_answer": row["canonical_answer"], "accepted_answers": row["accepted_answers"],
            "prompt_token_ids": prompt, "canonical_tokenization": canonical,
            "char36_cues": cues, "candidates": candidates, "gold_cue_diagnostic": gold,
            "evaluation": evaluation, "score_audit": audit, "cost": cost, "excluded": False}


def summarize(records, seed=20261030, bootstrap_samples=2000):
    valid = [record for record in records if not record.get("excluded")]
    if not valid:
        return {"questions_completed": len(records), "questions_evaluated": 0}
    methods = ("greedy", "ll_sum", "ll_mean", "suffix_ll_mean", "oracle", "gold_cue")
    groups = defaultdict(list)
    for record in valid:
        groups[record["group_id"]].append(record)
    values = []
    for record in valid:
        evaluation = record["evaluation"]
        gold = record["gold_cue_diagnostic"]
        values.append([*(evaluation["selection"][m]["em"] for m in methods[:4]),
                       int(evaluation["covered"]), gold["em"] if gold else np.nan])
    values = np.asarray(values, dtype=float)
    group_sums, group_denominators = [], []
    cursor = {record["question_id"]: i for i, record in enumerate(valid)}
    for members in groups.values():
        rows = values[[cursor[record["question_id"]] for record in members]]
        group_sums.append(np.nansum(rows, axis=0))
        group_denominators.append(np.sum(~np.isnan(rows), axis=0))
    sums, denominators = np.asarray(group_sums), np.asarray(group_denominators)
    weights = np.random.default_rng(seed).multinomial(len(groups), np.ones(len(groups)) / len(groups), size=bootstrap_samples)
    boot_numerator, boot_denominator = weights @ sums, weights @ denominators
    draws = np.divide(boot_numerator, boot_denominator, out=np.full_like(boot_numerator, np.nan), where=boot_denominator != 0)
    metrics = {}
    for column, method in enumerate(methods):
        observed = values[:, column]
        observed = observed[~np.isnan(observed)]
        if not len(observed):
            metrics[method] = {"correct": 0, "denominator": 0, "accuracy": None, "ci95": None}
            continue
        metrics[method] = {"correct": int(observed.sum()), "denominator": len(observed),
                           "accuracy": float(observed.mean()),
                           "ci95": np.nanquantile(draws[:, column], [0.025, 0.975]).tolist(),
                           "bootstrap_degenerate": bool(np.nanmax(draws[:, column]) == np.nanmin(draws[:, column]))}
        if method in methods[:4]:
            metrics[method]["mean_f1"] = float(np.mean([r["evaluation"]["selection"][method]["f1"] for r in valid]))
        elif method == "gold_cue":
            metrics[method]["mean_f1"] = float(np.mean([r["gold_cue_diagnostic"]["f1"] for r in valid if r["gold_cue_diagnostic"]]))
        if method in methods[1:4]:
            metrics[method]["paired_vs_greedy"] = {
                "gains": int(np.sum((values[:, column] == 1) & (values[:, 0] == 0))),
                "losses": int(np.sum((values[:, column] == 0) & (values[:, 0] == 1))),
                "accuracy_difference": float((values[:, column] - values[:, 0]).mean()),
                "ci95": np.quantile(draws[:, column] - draws[:, 0], [0.025, 0.975]).tolist()}
    candidates = [candidate for record in valid for candidate in record["candidates"]]
    scorable = [candidate for candidate in candidates if candidate["scorable"]]
    hard = [r for r in valid if r["evaluation"]["H"]]
    eligible_gold = [r for r in valid if r["gold_cue_diagnostic"] and r["gold_cue_diagnostic"]["recovery_eligible"]]
    pure_suffix = [r for r in valid if any(c["scorable"] for c in r["candidates"])
                   and all(c["suffix_length"] > 0 for c in r["candidates"] if c["scorable"])]
    return {"questions_completed": len(records), "questions_evaluated": len(valid),
            "excluded_questions": len(records) - len(valid), "metrics": metrics,
            "counts": {"C": sum(r["evaluation"]["covered"] for r in valid),
                       "covered_greedy_wrong": sum(r["evaluation"]["covered"] and not r["evaluation"]["selection"]["greedy"]["em"] for r in valid),
                       "H": len(hard), "H_clean": sum(r["evaluation"]["H_clean"] for r in valid),
                       "ll_wrong_outside_H": sum(r["evaluation"]["ll_wrong_outside_H"] for r in valid)},
            "H_clean_exclusion_counts": dict(Counter(reason for r in hard for reason in r["evaluation"]["H_clean_exclusion_reasons"])),
            "candidate_statistics": {"mean_raw_candidates": float(np.mean([r["evaluation"]["unique_raw_candidates"] for r in valid])),
                                     "mean_normalized_answers": float(np.mean([r["evaluation"]["unique_normalized_answers"] for r in valid])),
                                     "mean_scorable_answer_tokens": float(np.mean([len(c["answer_token_ids"]) for c in scorable])) if scorable else None,
                                     "single_token_fraction": sum(c["suffix_length"] == 0 for c in scorable) / len(scorable) if scorable else None,
                                     "empty_candidate_count": len(candidates) - len(scorable)},
            "suffix_fallback_questions": sum(r["evaluation"]["selection"]["suffix_ll_mean"]["fallback"] for r in valid),
            "pure_suffix_subset_questions": len(pure_suffix),
            "pure_suffix_subset": {method: {"correct": sum(r["evaluation"]["selection"][method]["em"] for r in pure_suffix),
                                             "denominator": len(pure_suffix)}
                                   for method in ("greedy", "ll_mean", "suffix_ll_mean")},
            "cross_tab": dict(Counter(
                f"greedy={r['evaluation']['selection']['greedy']['em']},gold={r['gold_cue_diagnostic']['em'] if r['gold_cue_diagnostic'] else 'NA'},"
                f"covered={int(r['evaluation']['covered'])},ll={r['evaluation']['selection']['ll_mean']['em']}" for r in valid)),
            "gold_recovery": {"eligible_questions": len(eligible_gold),
                              "greedy_wrong_gold_correct": sum(not r["evaluation"]["selection"]["greedy"]["em"] and r["gold_cue_diagnostic"]["em"] for r in eligible_gold)},
            "bootstrap": {"method": "paired cluster percentile", "cluster": "normalized canonical answer string",
                          "clusters": len(groups), "samples": bootstrap_samples, "seed": seed,
                          "note": "Degenerate intervals at zero or one are not population guarantees; discovery estimates are exploratory."},
            "filter_version": FILTER_VERSION,
            "wall_seconds": sum(r.get("wall_seconds", 0) for r in records),
            "cost": {key: sum(r.get("cost", {}).get(key, 0) for r in valid)
                     for key in ("pool_generation_calls", "pool_prefill_tokens", "pool_new_generated_tokens_including_eos", "pool_length_limit_branches")}}
