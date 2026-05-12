# Analysis Tables

## Automatic Metrics
**Analysis Table 1.** Automatic translation metrics and outlier counts for the primary translators.

| Model | sim_best | Mean drift | Length ratio | COMET | >1.5 | >2.0 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-5.5 | 0.937 | 1.107 | 1.088 | 0.719 | 224 | 84 |
| Claude Sonnet 4.6 | 0.936 | 1.172 | 1.102 | 0.716 | 302 | 112 |
| Gemini 3.1 Pro | 0.947 | 1.151 | 0.942 | 0.728 | 257 | 80 |
| Grok 4.3 | 0.928 | 1.389 | 1.056 | 0.700 | 420 | 201 |

## Author Validation By Band
**Analysis Table 2.** Author-validation labels by normalized drift band.

| Band | n | Valid | Minor | Major | Major 95% CI | Any Error |
|---|---:|---:|---:|---:|---:|---:|
| 0.0-1.0 | 100 | 85.0% | 14.0% | 1.0% | [0.2, 5.4] | 15.0% |
| 1.0-1.5 | 100 | 77.0% | 21.0% | 2.0% | [0.6, 7.0] | 23.0% |
| 1.5-2.0 | 50 | 74.0% | 24.0% | 2.0% | [0.4, 10.5] | 26.0% |
| >2.0 | 50 | 56.0% | 22.0% | 22.0% | [12.8, 35.2] | 44.0% |

## Full Result Set By Band
**Analysis Table 3.** Majority-panel adjudication outcomes for high-drift instances by drift band.

| Band | n | Valid | Minor | Major | Major 95% CI | Any Error |
|---|---:|---:|---:|---:|---:|---:|
| 1.5-2.0 | 726 | 79.9% | 12.3% | 7.9% | [6.1, 10.0] | 20.1% |
| 2.0-3.0 | 353 | 68.6% | 17.8% | 13.6% | [10.4, 17.6] | 31.4% |
| >3.0 | 124 | 34.7% | 13.7% | 51.6% | [42.9, 60.2] | 65.3% |

## Full Result Set By Model
**Analysis Table 4.** Majority-panel adjudication outcomes for high-drift instances by translator.

| Model | n | Valid | Minor | Major | Major 95% CI | Any Error |
|---|---:|---:|---:|---:|---:|---:|
| GPT-5.5 | 224 | 87.9% | 8.0% | 4.0% | [2.1, 7.5] | 12.1% |
| Claude Sonnet 4.6 | 302 | 77.5% | 13.9% | 8.6% | [5.9, 12.3] | 22.5% |
| Gemini 3.1 Pro | 257 | 79.0% | 14.0% | 7.0% | [4.5, 10.8] | 21.0% |
| Grok 4.3 | 420 | 55.0% | 17.4% | 27.6% | [23.6, 32.1] | 45.0% |

## Full Result Set Pairwise Judge Agreement
**Analysis Table 5.** Pairwise exact agreement among primary judges on the full high-drift result set.

| Judge pair | Agreement |
|---|---:|
| DeepSeek/Kimi | 75.6% |
| DeepSeek/Qwen | 74.7% |
| Kimi/Qwen | 81.5% |

## Split Panel Sensitivity
**Analysis Table 6.** Three-way split panels in the full high-drift result set.

All-three-unique panels: 30 of 1203.

| Pattern | Count |
|---|---:|
| MAJOR_ERROR / MINOR_ERROR / VALID_VARIATION | 30 |

## Ellipsis Sensitivity
**Analysis Table 7.** High-drift result-set error rates with unresolved-ellipsis errors removed.

| Scenario | n | Minor | Major | Any Error |
|---|---:|---:|---:|---:|
| As labeled | 1203 | 14.0% | 14.0% | 28.1% |
| Excluding UNRESOLVED_SOURCE_ELLIPSIS as error | 1203 | 9.1% | 13.1% | 22.2% |

## Shared Major-Error Leaderboard
**Analysis Table 8.** Shared-major-error passages ranked by the number of translator models with a major error.

| Passage | Outcome profile | Major-error models | Categories |
|---|---|---:|---|
| sn4.24:10 | 3 major, 0 minor, 0 valid, 1 below threshold / not judged | 3 (Claude Sonnet 4.6, GPT-5.5, Grok 4.3) | Claude Sonnet 4.6: AGENT_OR_ROLE_ERROR, GPT-5.5: AGENT_OR_ROLE_ERROR, Grok 4.3: ADDITION_OR_HALLUCINATION |
| sn11.24:4 | 2 major, 0 minor, 1 valid, 1 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: ADDITION_OR_HALLUCINATION, Grok 4.3: ADDITION_OR_HALLUCINATION |
| an4.24:5 | 2 major, 2 minor, 0 valid, 0 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: UNRESOLVED_SOURCE_ELLIPSIS, Grok 4.3: UNRESOLVED_SOURCE_ELLIPSIS |
| sn11.22:5 | 2 major, 0 minor, 2 valid, 0 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: DOCTRINAL_TERM_ERROR, Grok 4.3: DOCTRINAL_TERM_ERROR |
| an3.62:9 | 2 major, 0 minor, 1 valid, 1 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: LIST_OR_NUMBER_ERROR, Grok 4.3: NEGATION_OR_POLARITY_ERROR |
| an3.62:1 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: DOCTRINAL_TERM_ERROR, Grok 4.3: DOCTRINAL_TERM_ERROR |
| sn46.53:5 | 2 major, 0 minor, 2 valid, 0 below threshold / not judged | 2 (GPT-5.5, Grok 4.3) | GPT-5.5: ADDITION_OR_HALLUCINATION, Grok 4.3: ADDITION_OR_HALLUCINATION |
| sn11.15:1 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: DOCTRINAL_TERM_ERROR, Grok 4.3: DOCTRINAL_TERM_ERROR |
| sn22.96:3 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Claude Sonnet 4.6, Gemini 3.1 Pro) | Claude Sonnet 4.6: DOCTRINAL_TERM_ERROR, Gemini 3.1 Pro: ADDITION_OR_HALLUCINATION |
| sn4.25:2 | 2 major, 1 minor, 0 valid, 1 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: AGENT_OR_ROLE_ERROR, Grok 4.3: AGENT_OR_ROLE_ERROR |
| sn5.3:5 | 2 major, 0 minor, 2 valid, 0 below threshold / not judged | 2 (GPT-5.5, Grok 4.3) | GPT-5.5: DOCTRINAL_TERM_ERROR, Grok 4.3: WRONG_RELATION_OR_LOGIC |
| mn22:9 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Claude Sonnet 4.6, GPT-5.5) | Claude Sonnet 4.6: DOCTRINAL_TERM_ERROR, GPT-5.5: DOCTRINAL_TERM_ERROR |
| an3.1:3 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: DOCTRINAL_TERM_ERROR, Grok 4.3: AGENT_OR_ROLE_ERROR |
| sn4.25:20 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Gemini 3.1 Pro, Grok 4.3) | Gemini 3.1 Pro: ADDITION_OR_HALLUCINATION, Grok 4.3: AGENT_OR_ROLE_ERROR |
| an3.62:5 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: DOCTRINAL_TERM_ERROR, Grok 4.3: NEGATION_OR_POLARITY_ERROR |
| sn22.83:3 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (GPT-5.5, Grok 4.3) | GPT-5.5: DOCTRINAL_TERM_ERROR, Grok 4.3: DOCTRINAL_TERM_ERROR |
| an3.62:6 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Claude Sonnet 4.6, Grok 4.3) | Claude Sonnet 4.6: NEGATION_OR_POLARITY_ERROR, Grok 4.3: DOCTRINAL_TERM_ERROR |
| sn22.84:5 | 2 major, 0 minor, 0 valid, 2 below threshold / not judged | 2 (Gemini 3.1 Pro, Grok 4.3) | Gemini 3.1 Pro: AGENT_OR_ROLE_ERROR, Grok 4.3: AGENT_OR_ROLE_ERROR |
