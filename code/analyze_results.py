#!/usr/bin/env python3
"""Analyze validation and result-set adjudication outputs.

This script is meant to run from the reconstructed full research repository.
It needs restricted unsanitized validation/result-set files that are not
redistributed in the public reproducibility package. The public package ships
the generated aggregate outputs under results/analysis/ for inspection.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "classical_error_survey" / "analysis"
LABELS = ["VALID_VARIATION", "MINOR_ERROR", "MAJOR_ERROR"]
PRIMARY_JUDGES = {
    "deepseek/deepseek-v4-pro": "DeepSeek",
    "moonshotai/kimi-k2.6": "Kimi",
    "qwen/qwen3.6-max-preview": "Qwen",
}
TRANSLATORS = {
    "openai/gpt-5.5": "GPT-5.5",
    "anthropic/claude-sonnet-4.6": "Claude Sonnet 4.6",
    "google/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "x-ai/grok-4.3": "Grok 4.3",
}
EVAL_STEMS = {
    "openai/gpt-5.5": "openai-gpt-5.5_reasoning-none",
    "anthropic/claude-sonnet-4.6": "anthropic-claude-sonnet-4.6_reasoning-none",
    "google/gemini-3.1-pro-preview": "google-gemini-3.1-pro-preview_reasoning-none",
    "x-ai/grok-4.3": "x-ai-grok-4.3_reasoning-none",
}

REQUIRED_FULL_REPO_PATHS = [
    Path("classical_error_survey/validation_set/author_validation_set_300_blinded.json"),
    Path("classical_error_survey/validation_set/author_validation_set_300_manifest.json"),
    Path("classical_error_survey/result_set/result_set_gt_1_5_blinded.json"),
    Path("classical_error_survey/result_set/result_set_gt_1_5_manifest.json"),
    Path("classical_error_survey/validation_set/judge_outputs/deepseek-deepseek-v4-pro_validation_300.json"),
    Path("classical_error_survey/validation_set/judge_outputs/moonshotai-kimi-k2.6_validation_300.json"),
    Path("classical_error_survey/validation_set/judge_outputs/qwen-qwen3.6-max-preview_validation_300.json"),
    Path("classical_error_survey/result_set/judge_outputs/deepseek-deepseek-v4-pro_result_set_gt_1_5.json"),
    Path("classical_error_survey/result_set/judge_outputs/moonshotai-kimi-k2.6_result_set_gt_1_5.json"),
    Path("classical_error_survey/result_set/judge_outputs/qwen-qwen3.6-max-preview_result_set_gt_1_5.json"),
]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def require_full_repo_inputs() -> None:
    missing = [path for path in REQUIRED_FULL_REPO_PATHS if not (REPO_ROOT / path).exists()]
    if not missing:
        return
    missing_list = "\n".join(f"  - {path}" for path in missing[:8])
    extra = "" if len(missing) <= 8 else f"\n  ... and {len(missing) - 8} more"
    raise SystemExit(
        "analyze_results.py requires the reconstructed full research repository, "
        "including restricted unsanitized adjudication files that are not shipped "
        "in the public reproducibility package.\n\n"
        "Missing required inputs:\n"
        f"{missing_list}{extra}\n\n"
        "If you are using the public package only, inspect the precomputed outputs "
        "in results/analysis/results_summary.json and results/analysis/results_tables.md."
    )


def drift_band(value: float) -> str:
    if value < 1.0:
        return "0.0-1.0"
    if value < 1.5:
        return "1.0-1.5"
    if value <= 2.0:
        return "1.5-2.0"
    if value <= 3.0:
        return "2.0-3.0"
    return ">3.0"


def pct(n: int | float, d: int | float) -> float:
    return 100 * n / d if d else 0.0


def pct_ci(k: int, n: int) -> dict:
    low, high = wilson(k, n)
    return {
        "count": k,
        "n": n,
        "pct": pct(k, n),
        "ci_low_pct": 100 * low,
        "ci_high_pct": 100 * high,
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return center - half, center + half


def is_error(label: str) -> bool:
    return label in {"MINOR_ERROR", "MAJOR_ERROR"}


def majority_label(labels: list[str]) -> str:
    counts = Counter(labels)
    top, n = counts.most_common(1)[0]
    if n >= 2:
        return top
    if sum(label == "MAJOR_ERROR" for label in labels) >= 2:
        return "MAJOR_ERROR"
    if sum(is_error(label) for label in labels) >= 2:
        return "MINOR_ERROR"
    if sum(label == "VALID_VARIATION" for label in labels) >= 2:
        return "VALID_VARIATION"
    return "UNCERTAIN"


def majority_category(judgments: list[dict], aggregate_label: str) -> str:
    if aggregate_label not in {"MINOR_ERROR", "MAJOR_ERROR"}:
        return "NONE"
    categories = [
        judgment.get("error_category", "NONE")
        for judgment in judgments
        if judgment.get("label") in {"MINOR_ERROR", "MAJOR_ERROR"}
        and judgment.get("error_category")
        and judgment.get("error_category") != "NONE"
    ]
    if not categories:
        return "OTHER"
    return Counter(categories).most_common(1)[0][0]


def summarize_labels(labels: list[str]) -> dict:
    counts = Counter(labels)
    total = len(labels)
    return {
        "n": total,
        "valid": counts["VALID_VARIATION"],
        "minor": counts["MINOR_ERROR"],
        "major": counts["MAJOR_ERROR"],
        "uncertain": counts["UNCERTAIN"],
        "valid_pct": pct(counts["VALID_VARIATION"], total),
        "minor_pct": pct(counts["MINOR_ERROR"], total),
        "major_pct": pct(counts["MAJOR_ERROR"], total),
        "major_ci": pct_ci(counts["MAJOR_ERROR"], total),
        "any_error": counts["MINOR_ERROR"] + counts["MAJOR_ERROR"],
        "any_error_pct": pct(counts["MINOR_ERROR"] + counts["MAJOR_ERROR"], total),
        "any_error_ci": pct_ci(counts["MINOR_ERROR"] + counts["MAJOR_ERROR"], total),
    }


def bin_metrics(pred: list[str], truth: list[str], positive) -> dict:
    tp = sum(positive(p) and positive(t) for p, t in zip(pred, truth))
    fp = sum(positive(p) and not positive(t) for p, t in zip(pred, truth))
    fn = sum(not positive(p) and positive(t) for p, t in zip(pred, truth))
    tn = sum(not positive(p) and not positive(t) for p, t in zip(pred, truth))
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    return num / (den_x * den_y) if den_x and den_y else 0.0


def cohen_kappa(left: list[str], right: list[str], labels: list[str]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum((left_counts[label] / n) * (right_counts[label] / n) for label in labels)
    return (observed - expected) / (1 - expected) if expected != 1 else 0.0


def load_primary_judges(folder: Path, suffix: str) -> dict[str, dict]:
    judges = {}
    for path in folder.glob(f"*_{suffix}.json"):
        data = load_json(path)
        model = data["metadata"]["judge_model"]
        if model in PRIMARY_JUDGES:
            judges[PRIMARY_JUDGES[model]] = {item["item_id"]: item for item in data["items"]}
    missing = set(PRIMARY_JUDGES.values()) - set(judges)
    if missing:
        raise RuntimeError(f"Missing judge outputs in {folder}: {sorted(missing)}")
    return judges


def aggregate_judges(judges: dict[str, dict], item_id: str) -> dict:
    judgments = [judges[judge][item_id]["judge_adjudication"] for judge in sorted(judges)]
    label = majority_label([judgment["label"] for judgment in judgments])
    return {
        "label": label,
        "error_category": majority_category(judgments, label),
        "judge_labels": {judge: judges[judge][item_id]["judge_adjudication"]["label"] for judge in sorted(judges)},
    }


def automatic_metrics() -> dict:
    rows = {}
    for model, stem in EVAL_STEMS.items():
        data = load_json(REPO_ROOT / "results" / "evaluations" / f"{stem}_eval.json")
        agg = data["aggregate_scores"]

        def mean(key: str) -> float:
            value = agg[key]
            return value["mean"] if isinstance(value, dict) else value

        drift_values = [
            scores["normalized_drift"]
            for scores in data["per_passage_scores"].values()
        ]
        band_counts = Counter(drift_band(value) for value in drift_values)
        rows[model] = {
            "label": TRANSLATORS[model],
            "sim_best": mean("sim_best"),
            "normalized_drift": mean("normalized_drift"),
            "length_ratio": mean("length_ratio"),
            "comet_avg": mean("comet_avg"),
            "gt_1_5": sum(value > 1.5 for value in drift_values),
            "gt_2_0": sum(value > 2.0 for value in drift_values),
            "band_counts": dict(band_counts),
        }
    return rows


def validation_analysis() -> dict:
    author_data = load_json(REPO_ROOT / "classical_error_survey" / "validation_set" / "author_validation_set_300_blinded.json")
    manifest_data = load_json(REPO_ROOT / "classical_error_survey" / "validation_set" / "author_validation_set_300_manifest.json")
    author_items = {item["item_id"]: item for item in author_data["items"]}
    manifest_by_id = {item["item_id"]: item for item in manifest_data["items"]}
    judges = load_primary_judges(
        REPO_ROOT / "classical_error_survey" / "validation_set" / "judge_outputs",
        "validation_300",
    )
    ids = sorted(author_items)
    truth = [author_items[item_id]["author_adjudication"]["label"] for item_id in ids]
    panel = [aggregate_judges(judges, item_id)["label"] for item_id in ids]
    by_band = {}
    for band in ["0.0-1.0", "1.0-1.5", "1.5-2.0", ">2.0"]:
        band_ids = [item_id for item_id in ids if author_items[item_id]["metric_metadata"]["drift_band"] == band]
        by_band[band] = {
            "author": summarize_labels([author_items[item_id]["author_adjudication"]["label"] for item_id in band_ids]),
            "panel": summarize_labels([aggregate_judges(judges, item_id)["label"] for item_id in band_ids]),
        }

    by_model_band = defaultdict(dict)
    for model in TRANSLATORS:
        for band in ["0.0-1.0", "1.0-1.5", "1.5-2.0", ">2.0"]:
            band_ids = [
                item_id
                for item_id in ids
                if manifest_by_id[item_id]["model"] == model
                and author_items[item_id]["metric_metadata"]["drift_band"] == band
            ]
            by_model_band[model][band] = summarize_labels(
                [author_items[item_id]["author_adjudication"]["label"] for item_id in band_ids]
            )

    judge_metrics = {}
    for judge_name, judge_items in judges.items():
        pred = [judge_items[item_id]["judge_adjudication"]["label"] for item_id in ids]
        judge_metrics[judge_name] = {
            "label_counts": summarize_labels(pred),
            "exact_agreement": sum(p == t for p, t in zip(pred, truth)) / len(truth),
            "major": bin_metrics(pred, truth, lambda label: label == "MAJOR_ERROR"),
            "any_error": bin_metrics(pred, truth, is_error),
        }

    pairwise = {}
    pairwise_kappa = {}
    judge_names = sorted(judges)
    for i, left in enumerate(judge_names):
        for right in judge_names[i + 1 :]:
            left_labels = [judges[left][item_id]["judge_adjudication"]["label"] for item_id in ids]
            right_labels = [judges[right][item_id]["judge_adjudication"]["label"] for item_id in ids]
            agreement = sum(
                left_label == right_label
                for left_label, right_label in zip(left_labels, right_labels)
            ) / len(ids)
            pairwise[f"{left}/{right}"] = agreement
            pairwise_kappa[f"{left}/{right}"] = cohen_kappa(left_labels, right_labels, LABELS)

    confusion = {
        truth_label: {
            pred_label: sum(
                t == truth_label and p == pred_label
                for t, p in zip(truth, panel)
            )
            for pred_label in LABELS
        }
        for truth_label in LABELS
    }

    below_threshold_ids = [
        item_id
        for item_id in ids
        if author_items[item_id]["metric_metadata"]["drift_band"] in {"0.0-1.0", "1.0-1.5"}
    ]
    below_threshold_major = sum(
        author_items[item_id]["author_adjudication"]["label"] == "MAJOR_ERROR"
        for item_id in below_threshold_ids
    )

    return {
        "author_counts": summarize_labels(truth),
        "panel_counts": summarize_labels(panel),
        "by_band": by_band,
        "by_model_band": by_model_band,
        "confusion_matrix": confusion,
        "below_threshold_major": pct_ci(below_threshold_major, len(below_threshold_ids)),
        "judge_metrics": judge_metrics,
        "panel_metrics": {
            "exact_agreement": sum(p == t for p, t in zip(panel, truth)) / len(truth),
            "major": bin_metrics(panel, truth, lambda label: label == "MAJOR_ERROR"),
            "any_error": bin_metrics(panel, truth, is_error),
        },
        "panel_kappa": {
            "three_class": cohen_kappa(truth, panel, LABELS),
            "any_error_binary": cohen_kappa(
                ["ERROR" if is_error(label) else "VALID" for label in truth],
                ["ERROR" if is_error(label) else "VALID" for label in panel],
                ["VALID", "ERROR"],
            ),
            "major_binary": cohen_kappa(
                ["MAJOR" if label == "MAJOR_ERROR" else "NOT_MAJOR" for label in truth],
                ["MAJOR" if label == "MAJOR_ERROR" else "NOT_MAJOR" for label in panel],
                ["NOT_MAJOR", "MAJOR"],
            ),
        },
        "pairwise_agreement": pairwise,
        "pairwise_kappa": pairwise_kappa,
    }


def result_set_analysis() -> dict:
    result_data = load_json(REPO_ROOT / "classical_error_survey" / "result_set" / "result_set_gt_1_5_blinded.json")
    manifest = load_json(REPO_ROOT / "classical_error_survey" / "result_set" / "result_set_gt_1_5_manifest.json")
    manifest_by_id = {item["item_id"]: item for item in manifest["items"]}
    judges = load_primary_judges(
        REPO_ROOT / "classical_error_survey" / "result_set" / "judge_outputs",
        "result_set_gt_1_5",
    )

    items = result_data["items"]
    aggregate = {}
    for item in items:
        aggregate[item["item_id"]] = aggregate_judges(judges, item["item_id"])

    judge_names = sorted(judges)
    pairwise = {}
    for i, left in enumerate(judge_names):
        for right in judge_names[i + 1 :]:
            agreement = sum(
                judges[left][item["item_id"]]["judge_adjudication"]["label"]
                == judges[right][item["item_id"]]["judge_adjudication"]["label"]
                for item in items
            ) / len(items)
            pairwise[f"{left}/{right}"] = agreement

    split_panels = Counter()
    for item in items:
        labels = tuple(sorted(aggregate[item["item_id"]]["judge_labels"].values()))
        if len(set(labels)) == 3:
            split_panels[labels] += 1

    by_band = {}
    for band in ["1.5-2.0", "2.0-3.0", ">3.0"]:
        band_ids = [item["item_id"] for item in items if item["metric_metadata"]["drift_band"] == band]
        by_band[band] = summarize_labels([aggregate[item_id]["label"] for item_id in band_ids])

    by_model = {}
    by_model_band = defaultdict(dict)
    by_model_with_ci = {}
    for model in TRANSLATORS:
        model_ids = [item_id for item_id, m in manifest_by_id.items() if m["model"] == model]
        by_model[model] = summarize_labels([aggregate[item_id]["label"] for item_id in model_ids])
        by_model_with_ci[model] = {
            **by_model[model],
            "major_ci": pct_ci(by_model[model]["major"], by_model[model]["n"]),
            "any_error_ci": pct_ci(by_model[model]["any_error"], by_model[model]["n"]),
        }
        for band in ["1.5-2.0", "2.0-3.0", ">3.0"]:
            band_ids = [
                item_id for item_id in model_ids
                if manifest_by_id[item_id]["drift_band"] == band
            ]
            by_model_band[model][band] = summarize_labels([aggregate[item_id]["label"] for item_id in band_ids])

    category_counts = {
        "minor": Counter(),
        "major": Counter(),
        "any_error": Counter(),
    }
    category_by_model = {
        model: {"minor": Counter(), "major": Counter(), "any_error": Counter()}
        for model in TRANSLATORS
    }
    for item_id, agg in aggregate.items():
        label = agg["label"]
        category = agg["error_category"]
        model = manifest_by_id[item_id]["model"]
        if label == "MINOR_ERROR":
            category_counts["minor"][category] += 1
            category_counts["any_error"][category] += 1
            category_by_model[model]["minor"][category] += 1
            category_by_model[model]["any_error"][category] += 1
        elif label == "MAJOR_ERROR":
            category_counts["major"][category] += 1
            category_counts["any_error"][category] += 1
            category_by_model[model]["major"][category] += 1
            category_by_model[model]["any_error"][category] += 1

    # Shared high-drift failures by Pali passage ID.
    passage_to_models = defaultdict(lambda: {"major": set(), "any_error": set()})
    for item_id, m in manifest_by_id.items():
        label = aggregate[item_id]["label"]
        if label == "MAJOR_ERROR":
            passage_to_models[m["passage_id"]]["major"].add(m["model"])
            passage_to_models[m["passage_id"]]["any_error"].add(m["model"])
        elif label == "MINOR_ERROR":
            passage_to_models[m["passage_id"]]["any_error"].add(m["model"])

    shared = {
        "major_by_model_count": Counter(len(v["major"]) for v in passage_to_models.values() if v["major"]),
        "any_error_by_model_count": Counter(len(v["any_error"]) for v in passage_to_models.values() if v["any_error"]),
        "major_passage_count": sum(1 for v in passage_to_models.values() if v["major"]),
        "any_error_passage_count": sum(1 for v in passage_to_models.values() if v["any_error"]),
    }
    major_passages = {passage_id for passage_id, v in passage_to_models.items() if v["major"]}
    judged_pairs = {
        (m["passage_id"], m["model"])
        for m in manifest_by_id.values()
    }
    missing_shared_failure_pairs = [
        (passage_id, model)
        for passage_id in major_passages
        for model in TRANSLATORS
        if (passage_id, model) not in judged_pairs
    ]

    shared_major_leaderboard = []
    for passage_id, _ in sorted(
        passage_to_models.items(),
        key=lambda kv: (
            len(kv[1]["major"]),
            max(
                (
                    manifest_by_id[item_id]["normalized_drift"]
                    for item_id, manifest_item in manifest_by_id.items()
                    if manifest_item["passage_id"] == kv[0]
                    and aggregate[item_id]["label"] == "MAJOR_ERROR"
                ),
                default=0,
            ),
        ),
        reverse=True,
    ):
        major_item_ids = [
            item_id
            for item_id, manifest_item in manifest_by_id.items()
            if manifest_item["passage_id"] == passage_id
            and aggregate[item_id]["label"] == "MAJOR_ERROR"
        ]
        if len(major_item_ids) < 2:
            continue
        exemplar = next(item for item in items if item["item_id"] == major_item_ids[0])
        model_details = []
        outcome_counts = Counter({"not_adjudicated": 0})
        outcomes_by_model = {}
        for model in TRANSLATORS:
            model_item_ids = [
                item_id
                for item_id, manifest_item in manifest_by_id.items()
                if manifest_item["passage_id"] == passage_id
                and manifest_item["model"] == model
            ]
            if not model_item_ids:
                outcome_counts["not_adjudicated"] += 1
                outcomes_by_model[TRANSLATORS[model]] = "not_adjudicated"
                continue
            label = aggregate[model_item_ids[0]]["label"]
            outcome_counts[label] += 1
            outcomes_by_model[TRANSLATORS[model]] = label
        for item_id in sorted(major_item_ids, key=lambda x: manifest_by_id[x]["model"]):
            manifest_item = manifest_by_id[item_id]
            model_details.append(
                {
                    "model": manifest_item["model"],
                    "model_label": TRANSLATORS[manifest_item["model"]],
                    "item_id": item_id,
                    "normalized_drift": manifest_item["normalized_drift"],
                    "drift_band": manifest_item["drift_band"],
                    "error_category": aggregate[item_id]["error_category"],
                }
            )
        shared_major_leaderboard.append(
            {
                "passage_id": passage_id,
                "major_model_count": len(model_details),
                "outcome_counts": dict(outcome_counts),
                "outcomes_by_model": outcomes_by_model,
                "pali_excerpt": exemplar["pali"][:240],
                "models": model_details,
            }
        )

    # Direct high-drift rates as a fraction of all 1,700 benchmark items.
    direct_high_drift_by_model = {}
    for model, summary in by_model.items():
        direct_high_drift_by_model[model] = {
            "label": TRANSLATORS[model],
            "high_drift_n": summary["n"],
            "minor_per_1700": summary["minor"] / 1700,
            "major_per_1700": summary["major"] / 1700,
            "any_error_per_1700": summary["any_error"] / 1700,
            "minor_per_1700_ci": pct_ci(summary["minor"], 1700),
            "major_per_1700_ci": pct_ci(summary["major"], 1700),
            "any_error_per_1700_ci": pct_ci(summary["any_error"], 1700),
        }

    ellipsis_sensitivity = {}
    ellipsis_category = "UNRESOLVED_SOURCE_ELLIPSIS"
    all_labels = [aggregate[item["item_id"]]["label"] for item in items]
    all_non_ellipsis_labels = []
    for item in items:
        agg = aggregate[item["item_id"]]
        if agg["label"] in {"MINOR_ERROR", "MAJOR_ERROR"} and agg["error_category"] == ellipsis_category:
            all_non_ellipsis_labels.append("VALID_VARIATION")
        else:
            all_non_ellipsis_labels.append(agg["label"])
    ellipsis_sensitivity["overall"] = {
        "as_labeled": summarize_labels(all_labels),
        "excluding_unresolved_ellipsis_as_error": summarize_labels(all_non_ellipsis_labels),
        "minor_ellipsis_count": category_counts["minor"][ellipsis_category],
        "major_ellipsis_count": category_counts["major"][ellipsis_category],
    }
    ellipsis_sensitivity["by_model"] = {}
    for model in TRANSLATORS:
        model_item_ids = [item_id for item_id, m in manifest_by_id.items() if m["model"] == model]
        model_labels = [aggregate[item_id]["label"] for item_id in model_item_ids]
        model_non_ellipsis = []
        for item_id in model_item_ids:
            agg = aggregate[item_id]
            if agg["label"] in {"MINOR_ERROR", "MAJOR_ERROR"} and agg["error_category"] == ellipsis_category:
                model_non_ellipsis.append("VALID_VARIATION")
            else:
                model_non_ellipsis.append(agg["label"])
        ellipsis_sensitivity["by_model"][model] = {
            "as_labeled": summarize_labels(model_labels),
            "excluding_unresolved_ellipsis_as_error": summarize_labels(model_non_ellipsis),
        }

    metric_names = [
        "normalized_drift",
        "sim_best",
        "sim_centroid",
        "human_variance",
        "ai_drift",
        "length_ratio",
        "chrf",
        "bleu",
        "comet_avg",
        "comet_best",
    ]
    metric_correlations = {}
    for metric in metric_names:
        xs = [float(item["metric_metadata"][metric]) for item in items if metric in item["metric_metadata"]]
        ys = [
            1.0 if aggregate[item["item_id"]]["label"] == "MAJOR_ERROR" else 0.0
            for item in items
            if metric in item["metric_metadata"]
        ]
        metric_correlations[metric] = pearson(xs, ys)

    return {
        "metadata": result_data["metadata"],
        "by_band": by_band,
        "by_model": by_model,
        "by_model_with_ci": by_model_with_ci,
        "by_model_band": by_model_band,
        "pairwise_agreement": pairwise,
        "split_panels": {
            "all_three_unique": sum(split_panels.values()),
            "patterns": {" / ".join(labels): count for labels, count in split_panels.items()},
        },
        "category_counts": {k: dict(v) for k, v in category_counts.items()},
        "category_by_model": {
            model: {kind: dict(counter) for kind, counter in kinds.items()}
            for model, kinds in category_by_model.items()
        },
        "ellipsis_sensitivity": ellipsis_sensitivity,
        "metric_correlations_with_major_error": metric_correlations,
        "shared_failures": {
            "major_by_model_count": dict(shared["major_by_model_count"]),
            "any_error_by_model_count": dict(shared["any_error_by_model_count"]),
            "major_passage_count": shared["major_passage_count"],
            "any_error_passage_count": shared["any_error_passage_count"],
            "major_passages_total_model_pairs": len(major_passages) * len(TRANSLATORS),
            "major_passages_judged_model_pairs": len(major_passages) * len(TRANSLATORS) - len(missing_shared_failure_pairs),
            "major_passages_below_threshold_not_judged_pairs": len(missing_shared_failure_pairs),
        },
        "shared_major_leaderboard": shared_major_leaderboard,
        "direct_high_drift_by_model": direct_high_drift_by_model,
    }


def make_markdown(summary: dict) -> str:
    def ci_text(ci: dict) -> str:
        return f"{ci['pct']:.1f}% [{ci['ci_low_pct']:.1f}, {ci['ci_high_pct']:.1f}]"

    lines = ["# Analysis Tables", ""]
    lines.append("## Automatic Metrics")
    lines.append("**Analysis Table 1.** Automatic translation metrics and outlier counts for the primary translators.")
    lines.append("")
    lines.append("| Model | sim_best | Mean drift | Length ratio | COMET | >1.5 | >2.0 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for model, row in summary["automatic_metrics"].items():
        lines.append(
            f"| {row['label']} | {row['sim_best']:.3f} | {row['normalized_drift']:.3f} | "
            f"{row['length_ratio']:.3f} | {row['comet_avg']:.3f} | {row['gt_1_5']} | {row['gt_2_0']} |"
        )

    lines += ["", "## Author Validation By Band"]
    lines.append("**Analysis Table 2.** Author-validation labels by normalized drift band.")
    lines.append("")
    lines.append("| Band | n | Valid | Minor | Major | Major 95% CI | Any Error |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for band, data in summary["validation"]["by_band"].items():
        row = data["author"]
        lines.append(
            f"| {band} | {row['n']} | {row['valid_pct']:.1f}% | {row['minor_pct']:.1f}% | "
            f"{row['major_pct']:.1f}% | [{row['major_ci']['ci_low_pct']:.1f}, {row['major_ci']['ci_high_pct']:.1f}] | "
            f"{row['any_error_pct']:.1f}% |"
        )

    lines += ["", "## Full Result Set By Band"]
    lines.append("**Analysis Table 3.** Majority-panel adjudication outcomes for high-drift instances by drift band.")
    lines.append("")
    lines.append("| Band | n | Valid | Minor | Major | Major 95% CI | Any Error |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for band, row in summary["result_set"]["by_band"].items():
        lines.append(
            f"| {band} | {row['n']} | {row['valid_pct']:.1f}% | {row['minor_pct']:.1f}% | "
            f"{row['major_pct']:.1f}% | [{row['major_ci']['ci_low_pct']:.1f}, {row['major_ci']['ci_high_pct']:.1f}] | "
            f"{row['any_error_pct']:.1f}% |"
        )

    lines += ["", "## Full Result Set By Model"]
    lines.append("**Analysis Table 4.** Majority-panel adjudication outcomes for high-drift instances by translator.")
    lines.append("")
    lines.append("| Model | n | Valid | Minor | Major | Major 95% CI | Any Error |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for model, row in summary["result_set"]["by_model_with_ci"].items():
        lines.append(
            f"| {TRANSLATORS[model]} | {row['n']} | {row['valid_pct']:.1f}% | {row['minor_pct']:.1f}% | "
            f"{row['major_pct']:.1f}% | [{row['major_ci']['ci_low_pct']:.1f}, {row['major_ci']['ci_high_pct']:.1f}] | "
            f"{row['any_error_pct']:.1f}% |"
        )

    lines += ["", "## Full Result Set Pairwise Judge Agreement"]
    lines.append("**Analysis Table 5.** Pairwise exact agreement among primary judges on the full high-drift result set.")
    lines.append("")
    lines.append("| Judge pair | Agreement |")
    lines.append("|---|---:|")
    for pair, agreement in summary["result_set"]["pairwise_agreement"].items():
        lines.append(f"| {pair} | {100 * agreement:.1f}% |")

    lines += ["", "## Split Panel Sensitivity"]
    lines.append("**Analysis Table 6.** Three-way split panels in the full high-drift result set.")
    lines.append("")
    split = summary["result_set"]["split_panels"]
    lines.append(f"All-three-unique panels: {split['all_three_unique']} of {summary['result_set']['metadata']['item_count']}.")
    lines.append("")
    lines.append("| Pattern | Count |")
    lines.append("|---|---:|")
    for pattern, count in split["patterns"].items():
        lines.append(f"| {pattern} | {count} |")

    lines += ["", "## Ellipsis Sensitivity"]
    lines.append("**Analysis Table 7.** High-drift result-set error rates with unresolved-ellipsis errors removed.")
    lines.append("")
    ellipsis = summary["result_set"]["ellipsis_sensitivity"]["overall"]
    lines.append("| Scenario | n | Minor | Major | Any Error |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, row in [
        ("As labeled", ellipsis["as_labeled"]),
        ("Excluding UNRESOLVED_SOURCE_ELLIPSIS as error", ellipsis["excluding_unresolved_ellipsis_as_error"]),
    ]:
        lines.append(
            f"| {label} | {row['n']} | {row['minor_pct']:.1f}% | {row['major_pct']:.1f}% | {row['any_error_pct']:.1f}% |"
        )

    lines += ["", "## Shared Major-Error Leaderboard"]
    lines.append("**Analysis Table 8.** Shared-major-error passages ranked by the number of translator models with a major error.")
    lines.append("")
    lines.append("| Passage | Outcome profile | Major-error models | Categories |")
    lines.append("|---|---|---:|---|")
    for row in summary["result_set"]["shared_major_leaderboard"]:
        models = ", ".join(model["model_label"] for model in row["models"])
        categories = ", ".join(
            f"{model['model_label']}: {model['error_category']}"
            for model in row["models"]
        )
        counts = row["outcome_counts"]
        profile = (
            f"{counts.get('MAJOR_ERROR', 0)} major, "
            f"{counts.get('MINOR_ERROR', 0)} minor, "
            f"{counts.get('VALID_VARIATION', 0)} valid, "
            f"{counts.get('not_adjudicated', 0)} below threshold / not judged"
        )
        lines.append(f"| {row['passage_id']} | {profile} | {row['major_model_count']} ({models}) | {categories} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    require_full_repo_inputs()
    summary = {
        "automatic_metrics": automatic_metrics(),
        "validation": validation_analysis(),
        "result_set": result_set_analysis(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(OUT_DIR / "results_summary.json", summary)
    (OUT_DIR / "results_tables.md").write_text(make_markdown(summary), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'results_summary.json'}")
    print(f"Wrote {OUT_DIR / 'results_tables.md'}")


if __name__ == "__main__":
    main()
