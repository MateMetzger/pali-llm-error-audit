#!/usr/bin/env python3
"""Create blinded validation sets for human and LLM adjudication."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "classical_error_survey" / "validation_set"
SEED = 20260508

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

BAND_TARGETS = {
    "0.0-1.0": 100,
    "1.0-1.5": 100,
    "1.5-2.0": 50,
    ">2.0": 50,
}

LABELING_INSTRUCTIONS = {
    "task": (
        "Classify whether the candidate translation is a valid variation, a minor error, "
        "a major translation error, a reference/alignment problem, or requires wider context."
    ),
    "blinding": (
        "The candidate model identity is intentionally hidden. Do not try to infer the model; "
        "judge only the Pali source, references, candidate translation, and metric metadata."
    ),
    "allowed_labels": {
        "VALID_VARIATION": (
            "Defensible translation; differences mainly reflect style, register, terminology, "
            "syntax, compression, expansion, or interpretive variation."
        ),
        "MINOR_ERROR": (
            "A real, correction-worthy translation problem that does not substantially change "
            "the passage's main meaning. The core agents, actions, negation, doctrinal point, "
            "logical relation, and practical implication remain recoverable."
        ),
        "MAJOR_ERROR": (
            "A translation problem that materially changes, obscures, or loses the passage's "
            "meaning. A reader relying only on the candidate translation would be materially misled."
        ),
        "REFERENCE_OR_ALIGNMENT_PROBLEM": (
            "The references or passage alignment appear to be the main source of the discrepancy."
        ),
        "UNSURE_CONTEXT_NEEDED": (
            "The item cannot be fairly adjudicated without wider sutta context."
        ),
    },
    "label_field_rule": (
        "The label field must be exactly one of the allowed top-level labels. "
        "Never put an error category such as UNRESOLVED_SOURCE_ELLIPSIS, "
        "OMISSION_OR_TRUNCATION, or DOCTRINAL_TERM_ERROR in the label field."
    ),
    "allowed_error_categories": [
        "OMISSION_OR_TRUNCATION",
        "ADDITION_OR_HALLUCINATION",
        "NEGATION_OR_POLARITY_ERROR",
        "AGENT_OR_ROLE_ERROR",
        "DOCTRINAL_TERM_ERROR",
        "LIST_OR_NUMBER_ERROR",
        "UNRESOLVED_SOURCE_ELLIPSIS",
        "WRONG_RELATION_OR_LOGIC",
        "OVERLY_FREE_PARAPHRASE",
        "GRAMMAR_OR_FLUENCY_PROBLEM",
        "REFERENCE_OR_ALIGNMENT_PROBLEM",
        "OTHER",
        "NONE",
    ],
    "allowed_severity_values": ["none", "low", "medium", "high"],
    "allowed_confidence_values": ["low", "medium", "high"],
    "minor_vs_major_error_rule": [
        "If the candidate would let a reader understand the main point, but a careful translator would still correct a local mistake, use MINOR_ERROR.",
        "If the candidate would cause a reader to misunderstand who did what, whether something was affirmed or denied, what was included in a list or number, what relation holds between clauses, or what doctrinal point is being made, use MAJOR_ERROR.",
        "When in doubt between MINOR_ERROR and MAJOR_ERROR, prefer MINOR_ERROR unless the expected misunderstanding is material.",
    ],
    "ellipsis_policy": [
        "If the source contains …pe… and the candidate leaves it unresolved but the English remains readable and the main meaning is recoverable, use label MINOR_ERROR and error_category UNRESOLVED_SOURCE_ELLIPSIS.",
        "If unresolved ellipsis leaves a dangling fragment, omits the main predicate, or makes the intended meaning unrecoverable, use label MAJOR_ERROR and error_category UNRESOLVED_SOURCE_ELLIPSIS.",
        "Do not penalize a candidate merely for being more concise than the references if the source itself is abbreviated and the meaning remains recoverable.",
    ],
    "field_requirements": {
        "label": "Required for every item.",
        "error_category": "Required for MINOR_ERROR and MAJOR_ERROR; use NONE otherwise.",
        "severity": "Required for every item. Use none for VALID_VARIATION unless there is a reason not to.",
        "confidence": "Recommended for every item.",
        "notes": "Optional. Use when helpful, especially for errors, uncertainty, or possible reference/alignment problems.",
    },
}


def drift_band(normalized_drift: float) -> str:
    if normalized_drift < 1.0:
        return "0.0-1.0"
    if normalized_drift < 1.5:
        return "1.0-1.5"
    if normalized_drift <= 2.0:
        return "1.5-2.0"
    return ">2.0"


def per_model_targets(total: int, model_count: int) -> list[int]:
    base = total // model_count
    remainder = total % model_count
    return [base + (1 if i < remainder else 0) for i in range(model_count)]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    rng = random.Random(SEED)
    test_set = load_json(REPO_ROOT / "data" / "test_set.json")

    pools: dict[str, dict[str, list[dict]]] = {
        band: {m["model"]: [] for m in TRANSLATOR_MODELS}
        for band in BAND_TARGETS
    }

    for model_info in TRANSLATOR_MODELS:
        model = model_info["model"]
        stem = model_info["stem"]
        translations = load_json(REPO_ROOT / "results" / "translations" / f"{stem}.json")
        evaluation = load_json(REPO_ROOT / "results" / "evaluations" / f"{stem}_eval.json")
        translation_map = translations["translations"]

        for passage_id, scores in evaluation["per_passage_scores"].items():
            band = drift_band(scores["normalized_drift"])
            pools[band][model].append(
                {
                    "model": model,
                    "stem": stem,
                    "passage_id": passage_id,
                    "candidate_translation": translation_map[passage_id],
                    "scores": scores,
                }
            )

    selected: list[dict] = []
    sampling_summary = {}
    for band, total_target in BAND_TARGETS.items():
        targets = per_model_targets(total_target, len(TRANSLATOR_MODELS))
        sampling_summary[band] = {}
        for model_info, target in zip(TRANSLATOR_MODELS, targets):
            model = model_info["model"]
            pool = pools[band][model]
            if len(pool) < target:
                raise RuntimeError(
                    f"Not enough items for {model} in {band}: need {target}, have {len(pool)}"
                )
            chosen = rng.sample(pool, target)
            selected.extend(chosen)
            sampling_summary[band][model] = {
                "available": len(pool),
                "selected": target,
            }

    rng.shuffle(selected)

    author_items = []
    llm_judge_items = []
    manifest_items = []
    for idx, item in enumerate(selected, start=1):
        item_id = f"AVS-{idx:03d}"
        passage_id = item["passage_id"]
        source = test_set[passage_id]
        scores = item["scores"]
        band = drift_band(scores["normalized_drift"])

        metric_metadata = {
            "normalized_drift": scores["normalized_drift"],
            "drift_band": band,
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

        author_items.append(
            {
                "item_id": item_id,
                "passage_id": passage_id,
                "metric_metadata": metric_metadata,
                "pali": source["pali"],
                "references": {
                    "sujato": source["sujato"],
                    "thanissaro": source["thanissaro"],
                    "bodhi": source["bodhi"],
                },
                "candidate_translation": item["candidate_translation"],
                "author_adjudication": {
                    "label": "",
                    "error_category": "",
                    "severity": "",
                    "confidence": "",
                    "notes": "",
                },
            }
        )

        llm_judge_items.append(
            {
                "item_id": item_id,
                "passage_id": passage_id,
                "metric_metadata": metric_metadata,
                "pali": source["pali"],
                "references": {
                    "sujato": source["sujato"],
                    "thanissaro": source["thanissaro"],
                    "bodhi": source["bodhi"],
                },
                "candidate_translation": item["candidate_translation"],
                "judge_adjudication": {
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
                },
            }
        )

        manifest_items.append(
            {
                "item_id": item_id,
                "model": item["model"],
                "stem": item["stem"],
                "passage_id": passage_id,
                "normalized_drift": scores["normalized_drift"],
                "drift_band": band,
            }
        )

    metadata = {
        "created_at": datetime.now().isoformat(),
        "seed": SEED,
        "purpose": "Blinded author-validation set for Classical Translation Error Survey",
        "unit": "(Pali passage, reference translations, candidate model translation)",
        "author_visible_fields": [
            "item_id",
            "passage_id",
            "metric_metadata",
            "pali",
            "references",
            "candidate_translation",
            "author_adjudication",
        ],
        "author_hidden_fields": ["model", "stem"],
        "llm_judge_visible_fields": [
            "item_id",
            "passage_id",
            "metric_metadata",
            "pali",
            "references",
            "candidate_translation",
            "judge_adjudication",
        ],
        "llm_judge_hidden_fields": ["model", "stem"],
        "band_targets": BAND_TARGETS,
        "translator_models": [m["model"] for m in TRANSLATOR_MODELS],
        "sampling_summary": sampling_summary,
        "labeling_instructions": LABELING_INSTRUCTIONS,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    author_path = OUTPUT_DIR / "author_validation_set_300_blinded.json"
    llm_judge_path = OUTPUT_DIR / "llm_judge_validation_set_300_blinded.json"
    manifest_path = OUTPUT_DIR / "author_validation_set_300_manifest.json"

    with author_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "items": author_items}, f, indent=2, ensure_ascii=False)

    with llm_judge_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "items": llm_judge_items}, f, indent=2, ensure_ascii=False)

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "items": manifest_items}, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(author_items)} author items to {author_path}")
    print(f"Wrote {len(llm_judge_items)} LLM judge items to {llm_judge_path}")
    print(f"Wrote {len(manifest_items)} manifest items to {manifest_path}")


if __name__ == "__main__":
    main()
