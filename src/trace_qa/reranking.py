"""Label-free scoring of frozen pools and explicit development-only selection."""


def rank_variants(pool, scores, components, betas):
    """Return indices and method specifications; never read answer labels."""
    valid = [i for i, candidate in enumerate(pool) if candidate["scorable"]]
    if not valid:
        return {"greedy": 0}, {"greedy": {"family": "greedy", "beta": 0}}
    values, specs = {}, {}

    def add(name, family, numbers, beta=0, component=None):
        values[name] = max(valid, key=lambda i: numbers[i])
        specs[name] = {"family": family, "beta": beta, "component": component}

    natural_mean = [s["natural"]["ll_mean"] for s in scores]
    natural_sum = [s["natural"]["ll_sum_with_stop"] for s in scores]
    full_pmi = [(s["natural"]["ll_mean"] - s["foil"]["ll_mean"]) if pool[i]["scorable"] else 0
                for i, s in enumerate(scores)]
    suffix_pmi = [(s["natural"]["suffix_ll_mean"] - s["foil"]["suffix_ll_mean"])
                  if pool[i]["suffix_length"] else 0 for i, s in enumerate(scores)]
    full_pmi_sum = [(s["natural"]["ll_sum_with_stop"] - s["foil"]["ll_sum_with_stop"])
                    if pool[i]["scorable"] else 0 for i, s in enumerate(scores)]
    values["greedy"], specs["greedy"] = 0, {"family": "greedy", "beta": 0, "component": None}
    add("mean_LL", "mean_LL", natural_mean)
    add("stop_sum", "stop_sum", natural_sum)
    add("full_PMI", "full_PMI", full_pmi)
    for component in components:
        add(f"pure_E/{component}", "pure_E",
            [s["components"][component]["true"]["E"] if pool[i]["scorable"] else 0
             for i, s in enumerate(scores)], beta=1, component=component)
    for base, numbers in (("mean_LL", natural_mean), ("stop_sum", natural_sum)):
        for kind in ("full_PMI", "suffix_PMI"):
            prior = full_pmi if kind == "full_PMI" else suffix_pmi
            if base == "stop_sum":
                prior = full_pmi_sum if kind == "full_PMI" else [v * c["suffix_length"] for v, c in zip(prior, pool)]
            for beta in betas:
                name = f"{base}+{kind}/beta={beta:g}"
                add(name, f"{base}+{kind}",
                    [numbers[i] + beta * prior[i] if i in valid else 0 for i in range(len(pool))], beta)
        for component in components:
            for kind in ("local_E", "random_E", "specific_E", "tail_E"):
                effects = []
                for i, score in enumerate(scores):
                    if not pool[i]["scorable"]:
                        effects.append(0)
                        continue
                    effect = score["components"][component]
                    value = {"local_E": effect["true"]["E"], "random_E": effect["random"]["E"],
                             "specific_E": effect["true"]["E"] - effect["random"]["E"],
                             "tail_E": effect["true"]["E_tail"]}[kind]
                    effects.append(value * pool[i]["suffix_length"] if base == "stop_sum" else value)
                for beta in betas:
                    name = f"{base}+{kind}/{component}/beta={beta:g}"
                    add(name, f"{base}+{kind}",
                        [numbers[i] + beta * effects[i] if i in valid else 0 for i in range(len(pool))], beta, component)
    return values, specs


def derive_rankings(records, sources, components, betas):
    """Recompute slim selectors from saved vectors; evaluation labels are attached last."""
    result = []
    for row in records:
        pool = sources[row["question_id"]]["candidates"]
        indices, specs = rank_variants(pool, row["scores"], components, betas)
        for name, selector in row["selectors"].items():
            if indices[name] != selector["index"]:
                raise RuntimeError(f"Saved and recomputed ranking disagree: {row['question_id']}, {name}")
        selectors = {name: {"index": i, "em": pool[i]["em"], "f1": pool[i]["f1"]} for name, i in indices.items()}
        result.append({"question_id": row["question_id"], "group_id": row["group_id"],
                       "selectors": selectors, "method_specifications": specs})
    return result


def freeze_selection(records, specifications):
    """Tune each family on development labels, preferring fewer changes on ties."""
    families = {}
    for name, spec in specifications.items():
        families.setdefault(spec["family"], []).append(name)
    selected = {}
    for family, names in families.items():
        def order(name):
            correct = sum(r["selectors"][name]["em"] for r in records)
            changes = sum(r["selectors"][name]["index"] != 0 for r in records)
            return -correct, changes, specifications[name]["beta"], name
        name = min(names, key=order)
        selected[family] = {"method": name, **specifications[name],
                            "development_correct": sum(r["selectors"][name]["em"] for r in records),
                            "development_questions": len(records)}
    return selected
