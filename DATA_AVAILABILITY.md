# Data Availability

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
