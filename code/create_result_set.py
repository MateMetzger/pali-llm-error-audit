#!/usr/bin/env python3
"""Create the >1.5 outlier adjudication result set."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

from create_author_validation_set import LABELING_INSTRUCTIONS
from run_validation_judge import sanitize_model_name


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "classical_error_survey" / "result_set"
JUDGE_OUTPUT_DIR = OUTPUT_DIR / "judge_outputs"
VALIDATION_JUDGE_DIR = REPO_ROOT / "classical_error_survey" / "validation_set" / "judge_outputs"
THRESHOLD = 1.5

TRANSLATOR_MODELS = [
    {
        "model": "openai/gpt-5.5",
        "stem": "openai-gpt-5.5_reasoning-none",
    },
    {
        "model": "anthropic/claude-sonnet-4.6",
        "stem": "anthropic-claude-sonnet-4.6_reasoning-none",
    },
    {
        "model": "google/gemini-3.1-pro-preview",
        "stem": "google-gemini-3.1-pro-preview_reasoning-none",
    },
    {
        "model": "x-ai/grok-4.3",
        "stem": "x-ai-grok-4.3_reasoning-none",
    },
]

JUDGE_MODELS = [
    "deepseek/deepseek-v4-pro",
    "moonshotai/kimi-k2.6",
    "qwen/qwen3.6-max-preview",
]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def drift_band(normalized_drift: float) -> str:
    if normalized_drift < 1.0:
        return "0.0-1.0"
    if normalized_drift < 1.5:
        return "1.0-1.5"
    if normalized_drift <= 2.0:
        return "1.5-2.0"
    if normalized_drift <= 3.0:
        return "2.0-3.0"
    return ">3.0"


def make_empty_judgment() -> dict:
    return {
        "label": "",
        "error_category": "",
        "severity": "",
        "confidence": "",
        "is_major_error": None,
        "is_valid_variation": None,
        "cause_summary": "",
        "evidence": "",
        "problem_phrase": "",
        "suggested_correction": "",
    }


def metric_metadata(scores: dict) -> dict:
    return {
        "normalized_drift": scores["normalized_drift"],
        "drift_band": drift_band(scores["normalized_drift"]),
        "sim_best": scores["sim_best"],
        "sim_centroid": scores["sim_centroid"],
        "sim_sujato": scores["sim_sujato"],
        "sim_thanissaro": scores["sim_thanissaro"],
        "sim_bodhi": scores["sim_bodhi"],
        "closest_translator": scores["closest_translator"],
        "human_variance": scores["human_variance"],
        "ai_drift": scores["ai_drift"],
        "chrf": scores["chrf"],
        "bleu": scores["bleu"],
        "length_ratio": scores["length_ratio"],
        "comet_avg": scores["comet_avg"],
        "comet_best": scores["comet_best"],
    }


def load_validation_reuse(judge_model: str) -> dict[tuple[str, str], dict]:
    path = VALIDATION_JUDGE_DIR / f"{sanitize_model_name(judge_model)}_validation_300.json"
    if not path.exists():
        return {}

    validation_judgments = load_json(path)
    manifest = load_json(
        REPO_ROOT
        / "classical_error_survey"
        / "validation_set"
        / "author_validation_set_300_manifest.json"
    )
    manifest_by_item = {item["item_id"]: item for item in manifest["items"]}
    reusable = {}
    for item in validation_judgments.get("items", []):
        judgment = item.get("judge_adjudication", {})
        if not judgment.get("label"):
            continue
        manifest_item = manifest_by_item[item["item_id"]]
        key = (manifest_item["model"], manifest_item["passage_id"])
        reusable[key] = {
            "judge_adjudication": judgment,
            "judged_at": item.get("judged_at"),
            "usage": item.get("usage", {}),
            "reused_from_validation": True,
            "validation_item_id": item["item_id"],
        }
    return reusable


def recompute_usage_totals(output: dict) -> None:
    totals = {
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_reasoning_tokens": 0,
        "total_tokens": 0,
    }
    for item in output.get("items", []):
        usage = item.get("usage") or {}
        totals["total_prompt_tokens"] += usage.get("prompt_tokens", 0)
        totals["total_completion_tokens"] += usage.get("completion_tokens", 0)
        totals["total_reasoning_tokens"] += usage.get("reasoning_tokens", 0)
        totals["total_tokens"] += usage.get("total_tokens", 0)
    output["usage"] = totals


def main() -> None:
    test_set = load_json(REPO_ROOT / "data" / "test_set.json")
    items = []
    manifest_items = []
    by_model = {}
    by_band = {}

    for model_info in TRANSLATOR_MODELS:
        model = model_info["model"]
        stem = model_info["stem"]
        translations = load_json(REPO_ROOT / "results" / "translations" / f"{stem}.json")
        evaluation = load_json(REPO_ROOT / "results" / "evaluations" / f"{stem}_eval.json")
        translation_map = translations["translations"]
        model_count = 0

        for passage_id, scores in evaluation["per_passage_scores"].items():
            if scores["normalized_drift"] <= THRESHOLD:
                continue

            source = test_set[passage_id]
            metadata = metric_metadata(scores)
            item_id = f"RS-{len(items) + 1:04d}"
            item = {
                "item_id": item_id,
                "passage_id": passage_id,
                "metric_metadata": metadata,
                "pali": source["pali"],
                "references": {
                    "sujato": source["sujato"],
                    "thanissaro": source["thanissaro"],
                    "bodhi": source["bodhi"],
                },
                "candidate_translation": translation_map[passage_id],
                "judge_adjudication": make_empty_judgment(),
            }
            items.append(item)
            manifest_items.append(
                {
                    "item_id": item_id,
                    "model": model,
                    "stem": stem,
                    "passage_id": passage_id,
                    "normalized_drift": scores["normalized_drift"],
                    "drift_band": metadata["drift_band"],
                }
            )
            model_count += 1
            by_band[metadata["drift_band"]] = by_band.get(metadata["drift_band"], 0) + 1
        by_model[model] = model_count

    metadata = {
        "created_at": datetime.now().isoformat(),
        "purpose": "Blinded >1.5 normalized-drift adjudication set for Classical Translation Error Survey",
        "threshold": THRESHOLD,
        "unit": "(translator model, Pali passage, reference translations, candidate model translation)",
        "item_count": len(items),
        "translator_models": [m["model"] for m in TRANSLATOR_MODELS],
        "judge_models": JUDGE_MODELS,
        "by_model": by_model,
        "by_drift_band": by_band,
        "visible_fields": [
            "item_id",
            "passage_id",
            "metric_metadata",
            "pali",
            "references",
            "candidate_translation",
            "judge_adjudication",
        ],
        "hidden_fields": ["model", "stem"],
        "labeling_instructions": LABELING_INSTRUCTIONS,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base_data = {"metadata": metadata, "items": items}
    save_json(OUTPUT_DIR / "result_set_gt_1_5_blinded.json", base_data)
    save_json(OUTPUT_DIR / "result_set_gt_1_5_manifest.json", {"metadata": metadata, "items": manifest_items})

    item_key_by_id = {
        item["item_id"]: (manifest_item["model"], manifest_item["passage_id"])
        for item, manifest_item in zip(items, manifest_items)
    }

    for judge_model in JUDGE_MODELS:
        judge_data = copy.deepcopy(base_data)
        judge_data["metadata"] = {
            **judge_data["metadata"],
            "judge_model": judge_model,
            "reused_from_validation_count": 0,
            "needs_api_count": len(items),
            "source_validation_output": str(
                VALIDATION_JUDGE_DIR / f"{sanitize_model_name(judge_model)}_validation_300.json"
            ),
        }
        reusable = load_validation_reuse(judge_model)
        for item in judge_data["items"]:
            reused = reusable.get(item_key_by_id[item["item_id"]])
            if not reused:
                continue
            item["judge_adjudication"] = reused["judge_adjudication"]
            item["judged_at"] = reused["judged_at"]
            item["usage"] = reused["usage"]
            item["reused_from_validation"] = True
            item["validation_item_id"] = reused["validation_item_id"]

        reused_count = sum(1 for item in judge_data["items"] if item.get("reused_from_validation"))
        judge_data["metadata"]["reused_from_validation_count"] = reused_count
        judge_data["metadata"]["needs_api_count"] = len(items) - reused_count
        recompute_usage_totals(judge_data)
        save_json(
            JUDGE_OUTPUT_DIR / f"{sanitize_model_name(judge_model)}_result_set_gt_1_5.json",
            judge_data,
        )

    print(f"Wrote {len(items)} result-set items to {OUTPUT_DIR / 'result_set_gt_1_5_blinded.json'}")
    print(f"Wrote manifest to {OUTPUT_DIR / 'result_set_gt_1_5_manifest.json'}")
    for judge_model in JUDGE_MODELS:
        path = JUDGE_OUTPUT_DIR / f"{sanitize_model_name(judge_model)}_result_set_gt_1_5.json"
        data = load_json(path)
        print(
            f"{judge_model}: reused {data['metadata']['reused_from_validation_count']}, "
            f"needs API {data['metadata']['needs_api_count']} -> {path}"
        )


if __name__ == "__main__":
    main()
