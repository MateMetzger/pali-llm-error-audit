# Pali LLM Error Audit Reproducibility Package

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
