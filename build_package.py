#!/usr/bin/env python3
"""Build the public reproducibility package for the Pali LLM error-audit paper.

The package intentionally excludes full Pali source passages, aligned human
reference translations, and review files containing quoted passage text.
"""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if SCRIPT_DIR.name == "reproducibility_package":
    PROJECT_DIR = SCRIPT_DIR.parent
    REPO_ROOT = PROJECT_DIR.parent
    PKG = SCRIPT_DIR
    SOURCE_SCRIPT = PROJECT_DIR / "build_reproducibility_package.py"
else:
    PROJECT_DIR = SCRIPT_DIR
    REPO_ROOT = PROJECT_DIR.parent
    PKG = PROJECT_DIR / "reproducibility_package"
    SOURCE_SCRIPT = Path(__file__).resolve()

TRANSLATION_STEMS = [
    "openai-gpt-5.5_reasoning-none",
    "anthropic-claude-sonnet-4.6_reasoning-none",
    "google-gemini-3.1-pro-preview_reasoning-none",
    "x-ai-grok-4.3_reasoning-none",
]

PRIMARY_JUDGE_FILES = [
    "deepseek-deepseek-v4-pro",
    "moonshotai-kimi-k2.6",
    "qwen-qwen3.6-max-preview",
]

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def sanitized_metric_metadata(metric_metadata: dict) -> dict:
    return {
        key: metric_metadata.get(key)
        for key in [
            "normalized_drift",
            "drift_band",
            "sim_best",
            "sim_centroid",
            "sim_sujato",
            "sim_thanissaro",
            "sim_bodhi",
            "closest_translator",
            "human_variance",
            "ai_drift",
            "chrf",
            "bleu",
            "length_ratio",
            "comet_avg",
            "comet_best",
        ]
    }


def sanitized_adjudication(adjudication: dict | None) -> dict:
    adjudication = adjudication or {}
    return {
        "label": adjudication.get("label", ""),
        "error_category": adjudication.get("error_category", ""),
        "severity": adjudication.get("severity", ""),
        "confidence": adjudication.get("confidence", ""),
        "is_major_error": adjudication.get("is_major_error"),
        "is_valid_variation": adjudication.get("is_valid_variation"),
    }


def sanitized_metadata(metadata: dict, *, strip_labeling_instructions: bool = False) -> dict:
    """Remove local filesystem paths from public package metadata."""
    metadata = dict(metadata or {})
    for key in [
        "input_file",
        "output_file",
        "source_validation_output",
        "source_result_set",
        "source_manifest",
    ]:
        metadata.pop(key, None)
    if strip_labeling_instructions:
        metadata.pop("labeling_instructions", None)
        metadata.pop("visible_fields", None)
        metadata.pop("hidden_fields", None)
        metadata["sanitized_note"] = (
            "This public file is a sanitized item/metric manifest. It excludes Pali text, "
            "human references, candidate translations, and empty adjudication-entry templates. "
            "Primary judge labels are in results/adjudication/validation_judges/ and "
            "results/adjudication/result_set_judges/. Aggregated panel labels and tables are "
            "in results/analysis/."
        )
    return metadata


def sanitize_item(item: dict, manifest_by_item: dict | None = None, adjudication_key: str = "judge_adjudication") -> dict:
    manifest = (manifest_by_item or {}).get(item["item_id"], {})
    out = {
        "item_id": item["item_id"],
        "passage_id": item["passage_id"],
        "translator_model": manifest.get("model"),
        "translator_stem": manifest.get("stem"),
        "metric_metadata": sanitized_metric_metadata(item.get("metric_metadata", {})),
    }
    if adjudication_key == "author_adjudication" and "author_adjudication" in item:
        adjudication = sanitized_adjudication(item["author_adjudication"])
        if adjudication.get("label"):
            out["author_adjudication"] = adjudication
    if adjudication_key == "judge_adjudication" and "judge_adjudication" in item:
        adjudication = sanitized_adjudication(item[adjudication_key])
        if adjudication.get("label"):
            out["judge_adjudication"] = adjudication
    for key in ["judged_at", "usage", "reused_from_validation", "validation_item_id"]:
        if key in item:
            out[key] = item[key]
    return out


def sanitize_adjudication_file(src: Path, dst: Path, manifest_path: Path | None = None, adjudication_key: str = "judge_adjudication") -> None:
    data = read_json(src)
    manifest_by_item = {}
    if manifest_path and manifest_path.exists():
        manifest = read_json(manifest_path)
        manifest_by_item = {item["item_id"]: item for item in manifest.get("items", [])}
    sanitized = {
        "metadata": sanitized_metadata(
            data.get("metadata", {}),
            strip_labeling_instructions=adjudication_key != "author_adjudication" and not src.name.endswith("_validation_300.json") and "judge_outputs" not in src.as_posix(),
        ),
        "items": [
            sanitize_item(item, manifest_by_item=manifest_by_item, adjudication_key=adjudication_key)
            for item in data.get("items", [])
        ],
    }
    if "usage" in data:
        sanitized["usage"] = data["usage"]
    write_json(dst, sanitized)


def sanitize_manifest(src: Path, dst: Path) -> None:
    data = read_json(src)
    allowed_item_keys = [
        "item_id",
        "model",
        "stem",
        "passage_id",
        "normalized_drift",
        "drift_band",
    ]
    sanitized = {
        "metadata": sanitized_metadata(data.get("metadata", {})),
        "items": [
            {key: item.get(key) for key in allowed_item_keys if key in item}
            for item in data.get("items", [])
        ],
    }
    write_json(dst, sanitized)


def build_passage_manifest() -> None:
    test_set = read_json(REPO_ROOT / "data" / "test_set.json")
    rows = []
    for passage_id, item in sorted(test_set.items()):
        collection = "".join(ch for ch in passage_id.split(":", 1)[0] if ch.isalpha()).upper()
        sutta_id = passage_id.split(":", 1)[0]
        rows.append(
            {
                "passage_id": passage_id,
                "collection": collection,
                "sutta_id": sutta_id,
                "pali_chars": len(item.get("pali", "")),
                "sujato_chars": len(item.get("sujato", "")),
                "thanissaro_chars": len(item.get("thanissaro", "")),
                "bodhi_chars": len(item.get("bodhi", "")),
            }
        )
    path = PKG / "metadata" / "passage_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_docs() -> None:
    write_text(
        PKG / "README.md",
        """# Pali LLM Error Audit Reproducibility Package

This folder contains shareable artifacts for the paper:

**From Outliers to Errors: Auditing Pali-to-English LLM Translations with Multi-Reference Adjudication**

Planned public repository: <https://github.com/MateMetzger/pali-llm-error-audit>

The package is designed for public release while avoiding redistribution of copyright-sensitive Pali source text and human reference translations. It supports inspection of reported results, reuse of the adjudication and analysis code, and local reconstruction by researchers with lawful access to the source translations.

## Included

- `code/`: scripts used to create validation/result sets, run LLM judges, and analyze results.
- `metadata/`: corpus-construction metadata, reference embedding metadata, and a passage manifest with identifiers and text-length metadata only.
- `results/evaluations/`: per-passage metric outputs for the four primary translators, excluding source and reference text.
- `results/translations/`: model-generated translation outputs for the four primary translators.
- `results/analysis/`: aggregate result summaries and paper tables.
- `results/adjudication/`: sanitized author, validation-judge, and result-set adjudication outputs. These include labels, categories, severities, confidence values, metrics, model IDs, and token usage, but exclude Pali text, human references, candidate translations, and free-text evidence.
- `package_manifest.json`: machine-readable list of included files and intentionally excluded materials.
- `build_package.py`: script for rebuilding this package from the full local research repository.

## Where to Find Labels

- `results/adjudication/result_set_gt_1_5_sanitized.json` is a sanitized item/metric manifest for the 1,203 high-drift instances. It is not an aggregated panel-label file.
- Individual primary judge labels for those instances are in `results/adjudication/result_set_judges/`.
- Aggregate majority-panel labels, rates, confusion matrices, and paper tables are in `results/analysis/results_summary.json` and `results/analysis/results_tables.md`.
- The corresponding validation-set files follow the same pattern: item metadata in `author_validation_set_300_sanitized.json`, individual judge labels in `validation_judges/`, and aggregate summaries in `results/analysis/`.

## Excluded

- Full aligned benchmark files containing Pali source passages and aligned human reference translations.
- Raw source files and aligned reference files.
- Reference embeddings derived from human translations.
- Unsanitized validation, result-set, or judge-output files containing Pali, human references, model translations, or quoted evidence.
- Outlier-review files quoting full passages.

See `DATA_AVAILABILITY.md` for licensing rationale and reconstruction guidance.
""",
    )

    write_text(
        PKG / "DATA_AVAILABILITY.md",
        """# Data Availability

This reproducibility package is designed to make the Pali LLM error-audit study inspectable and reusable without redistributing copyright-sensitive reference translations.

## Publicly Shareable Materials

The package includes code, model identifiers, corpus-construction metadata, passage and segment identifiers where available, text-length metadata, metric outputs, sanitized adjudication metadata, aggregate tables, and model-generated translation outputs where legally permissible. The translation, alignment, and judge prompts are implemented directly in the included code.

## Restricted or Withheld Materials

The full aligned benchmark used internally contains Pali source text and aligned English translations by Bhikkhu Sujato, Bhikkhu Thanissaro, and Bhikkhu Bodhi. These materials are available from the cited providers, but they are not redistributed here because their licenses differ and aligned full-text extraction may raise derivative-work questions.

- Sujato translations on SuttaCentral are released under Creative Commons Zero (CC0), subject to SuttaCentral's stated terms and metadata practices.
- Thanissaro translations used here are available through dhammatalks.org / Access to Insight under Creative Commons Attribution-NonCommercial 4.0.
- Bodhi translations used here are published by Wisdom Publications under Creative Commons Attribution-NonCommercial-NoDerivs 3.0 Unported. The NoDerivs condition is the main reason this package does not redistribute aligned full-text reference data.

For that reason, full benchmark files, raw source files, aligned human-reference files, reference embeddings, and unsanitized review/adjudication files containing full text are excluded. The exclusion is applied uniformly to all human translations rather than treating the three translators differently.

## Reconstruction

Researchers with lawful access to the source translations can reconstruct the full benchmark locally by obtaining the source texts from the cited providers, running the alignment and filtering pipeline described in the article, regenerating reference embeddings, and applying the provided analysis scripts to the released model outputs and sanitized adjudication metadata.
""",
    )

    write_text(
        PKG / "REPRODUCING.md",
        """# Reproducing the Analysis

From the full private/local research repository, rebuild this package with:

```bash
python3 classical_error_survey/build_reproducibility_package.py
```

From a reconstructed full repository containing the restricted source/reference files, regenerate the paper tables with:

```bash
python3 classical_error_survey/analyze_results.py
```

The copied script at `code/analyze_results.py` is included for transparency and reuse, but it expects the same reconstructed full-repository layout and will not run against the public package alone. The public package itself contains sanitized analysis outputs under `results/analysis/`, so readers can inspect the reported aggregate tables without reconstructing the restricted full benchmark.
""",
    )

    write_text(
        PKG / "CITATION.cff",
        """cff-version: 1.2.0
title: "Pali LLM Error Audit Reproducibility Package"
message: "If you use this package, cite the associated article and repository release."
type: dataset
authors:
  - family-names: Metzger
    given-names: Máté
  - family-names: Phophichit
    given-names: Nadnapang
  - family-names: Dhammahaso
    given-names: Hansa
repository-code: "https://github.com/MateMetzger/pali-llm-error-audit"
license: "MIT"
""",
    )

    write_text(
        PKG / "LICENSE",
        """MIT License

Copyright (c) 2026 Máté Metzger, Nadnapang Phophichit, and Hansa Dhammahaso

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

This license applies only to the original code and shareable metadata in this
package. It does not grant rights to redistribute third-party Pali source texts
or human reference translations from SuttaCentral, dhammatalks.org, Wisdom
Publications, or any other source.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
""",
    )


def build_package() -> None:
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)

    build_docs()

    copy_file(SOURCE_SCRIPT, PKG / "build_package.py")

    for script in [
        "analyze_results.py",
        "create_author_validation_set.py",
        "create_result_set.py",
        "run_validation_judge.py",
    ]:
        copy_file(PROJECT_DIR / script, PKG / "code" / script)
    for rel in [
        "scripts/benchmark_translate.py",
        "scripts/benchmark_embed_references.py",
        "scripts/benchmark_evaluate.py",
        "pipeline/align.py",
        "pipeline/verify_alignment.py",
        "pipeline/filter_corpus_v2.py",
    ]:
        copy_file(REPO_ROOT / rel, PKG / "code" / rel)

    copy_file(REPO_ROOT / "data" / "metadata.json", PKG / "metadata" / "metadata.json")
    copy_file(REPO_ROOT / "data" / "reference_embeddings_meta.json", PKG / "metadata" / "reference_embeddings_meta.json")
    build_passage_manifest()

    for stem in TRANSLATION_STEMS:
        copy_file(
            REPO_ROOT / "results" / "evaluations" / f"{stem}_eval.json",
            PKG / "results" / "evaluations" / f"{stem}_eval.json",
        )
        copy_file(
            REPO_ROOT / "results" / "translations" / f"{stem}.json",
            PKG / "results" / "translations" / f"{stem}.json",
        )

    copy_file(PROJECT_DIR / "analysis" / "results_summary.json", PKG / "results" / "analysis" / "results_summary.json")
    copy_file(PROJECT_DIR / "analysis" / "results_tables.md", PKG / "results" / "analysis" / "results_tables.md")

    sanitize_manifest(
        PROJECT_DIR / "validation_set" / "author_validation_set_300_manifest.json",
        PKG / "results" / "adjudication" / "author_validation_set_300_manifest.json",
    )
    sanitize_manifest(
        PROJECT_DIR / "result_set" / "result_set_gt_1_5_manifest.json",
        PKG / "results" / "adjudication" / "result_set_gt_1_5_manifest.json",
    )

    sanitize_adjudication_file(
        PROJECT_DIR / "validation_set" / "author_validation_set_300_blinded.json",
        PKG / "results" / "adjudication" / "author_validation_set_300_sanitized.json",
        PROJECT_DIR / "validation_set" / "author_validation_set_300_manifest.json",
        adjudication_key="author_adjudication",
    )
    sanitize_adjudication_file(
        PROJECT_DIR / "result_set" / "result_set_gt_1_5_blinded.json",
        PKG / "results" / "adjudication" / "result_set_gt_1_5_sanitized.json",
        PROJECT_DIR / "result_set" / "result_set_gt_1_5_manifest.json",
    )

    for judge in PRIMARY_JUDGE_FILES:
        src = PROJECT_DIR / "validation_set" / "judge_outputs" / f"{judge}_validation_300.json"
        if src.exists():
            sanitize_adjudication_file(
                src,
                PKG / "results" / "adjudication" / "validation_judges" / f"{judge}_validation_300_sanitized.json",
                PROJECT_DIR / "validation_set" / "author_validation_set_300_manifest.json",
            )

    for judge in PRIMARY_JUDGE_FILES:
        src = PROJECT_DIR / "result_set" / "judge_outputs" / f"{judge}_result_set_gt_1_5.json"
        sanitize_adjudication_file(
            src,
            PKG / "results" / "adjudication" / "result_set_judges" / f"{judge}_result_set_gt_1_5_sanitized.json",
            PROJECT_DIR / "result_set" / "result_set_gt_1_5_manifest.json",
        )

    excluded = [
        "data/test_set.json: contains full Pali passages and aligned human reference translations",
        "data/reference_embeddings.npz: embeddings derived from full human reference translations",
        "classical_error_survey/validation_set/*_blinded.json: unsanitized files contain Pali, references, and candidate translations",
        "classical_error_survey/result_set/*_blinded.json: unsanitized files contain Pali, references, and candidate translations",
        "classical_error_survey/**/judge_outputs/*.json: unsanitized judge outputs contain Pali, references, candidate translations, and free-text evidence",
        "results/outlier_reviews/*.json: contains full Pali, human references, and model output snippets",
        "source and aligned reference files: raw copyright-sensitive source materials",
        "suttacentral_data/: raw upstream source repository rather than a sanitized package artifact",
    ]

    files = []
    for path in sorted(PKG.rglob("*")):
        if path.is_file():
            files.append(
                {
                    "path": path.relative_to(PKG).as_posix(),
                    "bytes": path.stat().st_size,
                }
            )

    write_json(
        PKG / "package_manifest.json",
        {
            "name": "Pali LLM error audit reproducibility package",
            "description": "Copyright-conscious reproducibility artifacts for the Pali LLM translation error-audit paper.",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "planned_public_repository": "https://github.com/MateMetzger/pali-llm-error-audit",
            "excluded": excluded,
            "files": files,
        },
    )


if __name__ == "__main__":
    build_package()
    print(f"Built {PKG}")
