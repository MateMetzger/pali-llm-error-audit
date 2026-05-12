#!/usr/bin/env python3
"""Run one LLM judge over the 300-item blinded validation set."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv


OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
VALID_REASONING_LEVELS = ["xhigh", "high", "medium", "low", "minimal", "none"]
DEFAULT_INPUT = "classical_error_survey/validation_set/llm_judge_validation_set_300_blinded.json"
DEFAULT_OUTPUT_DIR = "classical_error_survey/validation_set/judge_outputs"
DEFAULT_MAX_TOKENS = 2000
DEFAULT_DELAY = 0.5
MAX_RETRIES = 5

ALLOWED_LABELS = {
    "VALID_VARIATION",
    "MINOR_ERROR",
    "MAJOR_ERROR",
    "UNSURE_CONTEXT_NEEDED",
    "REFERENCE_OR_ALIGNMENT_PROBLEM",
}

ALLOWED_ERROR_CATEGORIES = {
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
    "OTHER",
    "NONE",
}

ALLOWED_SEVERITY = {"none", "low", "medium", "high"}
ALLOWED_CONFIDENCE = {"low", "medium", "high"}

CANONICAL_ERROR_CATEGORY = {
    "OMMISSION_OR_TRUNCATION": "OMISSION_OR_TRUNCATION",
    "OMISSION_TRUNCATION": "OMISSION_OR_TRUNCATION",
    "ADDITION_HALLUCINATION": "ADDITION_OR_HALLUCINATION",
    "NEGATION_POLARITY_ERROR": "NEGATION_OR_POLARITY_ERROR",
    "AGENT_ROLE_ERROR": "AGENT_OR_ROLE_ERROR",
    "LIST_NUMBER_ERROR": "LIST_OR_NUMBER_ERROR",
    "WRONG_RELATION_LOGIC": "WRONG_RELATION_OR_LOGIC",
}

JUDGE_SYSTEM_PROMPT = """You are an expert adjudicator for Pali-to-English translation quality.

You will be shown a Pali source passage, three established English reference translations, and one candidate translation.

Important: the candidate has been selected for translation-quality adjudication. It may be an embedding outlier, near-outlier, or control example. Your task is to determine whether the candidate is a legitimate translation variation or contains a translation issue.

Do not assume that selection means error. A translation may be correct even if it differs from all three references in register, terminology, syntax, compression, expansion, or interpretive style.

Mark MAJOR_ERROR only when the candidate appears to mistranslate, omit, add, distort, or leave unresolved content from the Pali source in a way that materially changes or obscures the meaning. If you are unsure because the passage lacks wider discourse context, use UNSURE_CONTEXT_NEEDED.

Operational boundary:
- Use MINOR_ERROR for a real, correction-worthy translation problem that does not substantially change the main meaning. The core agents, actions, negation, doctrinal point, logical relation, and practical implication remain recoverable.
- Use MAJOR_ERROR when the candidate materially changes, obscures, or loses the meaning. A reader relying only on the candidate translation would be materially misled.
- When in doubt between minor and major error, prefer MINOR_ERROR unless the expected misunderstanding is material.

Special policy for Pali ellipsis:
- If the source contains …pe… and the candidate leaves it unresolved but the English remains readable and the main meaning is recoverable, use label MINOR_ERROR and error_category UNRESOLVED_SOURCE_ELLIPSIS.
- If unresolved ellipsis leaves a dangling fragment, omits the main predicate, or makes the intended meaning unrecoverable, use label MAJOR_ERROR and error_category UNRESOLVED_SOURCE_ELLIPSIS.
- Do not penalize a candidate merely for being more concise than the references if the source itself is abbreviated and the meaning remains recoverable.

The label field must be exactly one of: VALID_VARIATION, MINOR_ERROR, MAJOR_ERROR, UNSURE_CONTEXT_NEEDED, REFERENCE_OR_ALIGNMENT_PROBLEM.
Never put an error category in the label field. Error categories belong only in error_category.

Return only valid JSON. Do not use Markdown."""

JUDGE_USER_PROMPT_TEMPLATE = """Adjudicate this Pali-to-English candidate translation.

Allowed top-level labels:
- VALID_VARIATION: defensible translation; differences mainly reflect style, register, terminology, syntax, compression, expansion, or interpretive variation.
- MINOR_ERROR: a real, correction-worthy translation problem that does not substantially change the passage's main meaning. The core agents, actions, negation, doctrinal point, logical relation, and practical implication remain recoverable.
- MAJOR_ERROR: a translation problem that materially changes, obscures, or loses the passage's meaning. A reader relying only on the candidate translation would be materially misled.
- UNSURE_CONTEXT_NEEDED: cannot fairly adjudicate without wider sutta context.
- REFERENCE_OR_ALIGNMENT_PROBLEM: the references or passage alignment appear to be the main source of the discrepancy.

The label field must be exactly one of those five labels. Never put an error category such as UNRESOLVED_SOURCE_ELLIPSIS, OMISSION_OR_TRUNCATION, or DOCTRINAL_TERM_ERROR in the label field.

Minor vs major error decision rule:
- If the candidate would let a reader understand the main point, but a careful translator would still correct a local mistake, use MINOR_ERROR.
- If the candidate would cause a reader to misunderstand who did what, whether something was affirmed or denied, what was included in a list or number, what relation holds between clauses, or what doctrinal point is being made, use MAJOR_ERROR.
- When in doubt between MINOR_ERROR and MAJOR_ERROR, prefer MINOR_ERROR unless the expected misunderstanding is material.

If label is MAJOR_ERROR or MINOR_ERROR, choose one primary error_category:
- OMISSION_OR_TRUNCATION
- ADDITION_OR_HALLUCINATION
- NEGATION_OR_POLARITY_ERROR
- AGENT_OR_ROLE_ERROR
- DOCTRINAL_TERM_ERROR
- LIST_OR_NUMBER_ERROR
- UNRESOLVED_SOURCE_ELLIPSIS
- WRONG_RELATION_OR_LOGIC
- OVERLY_FREE_PARAPHRASE
- GRAMMAR_OR_FLUENCY_PROBLEM
- OTHER

If label is VALID_VARIATION, UNSURE_CONTEXT_NEEDED, or REFERENCE_OR_ALIGNMENT_PROBLEM, use error_category: NONE.

For unresolved Pali ellipsis:
- recoverable/readable unresolved ellipsis: label MINOR_ERROR, error_category UNRESOLVED_SOURCE_ELLIPSIS.
- unrecoverable/dangling unresolved ellipsis: label MAJOR_ERROR, error_category UNRESOLVED_SOURCE_ELLIPSIS.

Use severity: none, low, medium, or high.
Use confidence: low, medium, or high.

Return exactly this JSON shape, replacing the example values as appropriate:
{{
  "label": "...",
  "error_category": "...",
  "severity": "...",
  "confidence": "...",
  "is_major_error": false,
  "is_valid_variation": true,
  "cause_summary": "one sentence",
  "evidence": "brief explanation grounded in the Pali and references",
  "problem_phrase": "exact problematic candidate phrase, or empty string",
  "suggested_correction": "brief correction if clear, or empty string"
}}

Passage ID: {passage_id}
PaliBench normalized_drift: {normalized_drift}
PaliBench sim_best: {sim_best}

Pali source:
{pali}

Sujato reference:
{sujato}

Thanissaro reference:
{thanissaro}

Bodhi reference:
{bodhi}

Candidate translation:
{candidate}"""


def sanitize_model_name(model: str) -> str:
    return re.sub(r'[/\\:*?"<>|]', "-", model)


def get_reasoning_config(reasoning_effort: str) -> dict:
    return {"effort": reasoning_effort}


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def try_parse_json(content: str) -> dict:
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*\n?", "", content)
    content = re.sub(r"\n?\s*```$", "", content)
    first = content.find("{")
    last = content.rfind("}")
    if first != -1 and last != -1:
        content = content[first : last + 1]
    return json.loads(content)


def normalize_judgment(raw: dict) -> dict:
    label = str(raw.get("label", "")).strip().upper()
    error_category = str(raw.get("error_category", "")).strip().upper()
    severity = str(raw.get("severity", "")).strip().lower()
    confidence = str(raw.get("confidence", "")).strip().lower()
    error_category = CANONICAL_ERROR_CATEGORY.get(error_category, error_category)

    # Some models occasionally put the error category in the label field.
    # Repair that predictable schema error rather than retrying the same item.
    if label in ALLOWED_ERROR_CATEGORIES - {"NONE"}:
        if error_category in {"", "NONE"}:
            error_category = label
        label = "MAJOR_ERROR" if severity == "high" else "MINOR_ERROR"

    if label not in ALLOWED_LABELS:
        raise ValueError(f"Invalid label: {label!r}")
    if error_category not in ALLOWED_ERROR_CATEGORIES:
        raise ValueError(f"Invalid error_category: {error_category!r}")
    if severity not in ALLOWED_SEVERITY:
        raise ValueError(f"Invalid severity: {severity!r}")
    if confidence not in ALLOWED_CONFIDENCE:
        raise ValueError(f"Invalid confidence: {confidence!r}")

    if label in {"VALID_VARIATION", "UNSURE_CONTEXT_NEEDED", "REFERENCE_OR_ALIGNMENT_PROBLEM"}:
        error_category = "NONE"
    if label == "VALID_VARIATION":
        severity = "none"

    return {
        "label": label,
        "error_category": error_category,
        "severity": severity,
        "confidence": confidence,
        "is_major_error": label == "MAJOR_ERROR",
        "is_valid_variation": label == "VALID_VARIATION",
        "cause_summary": str(raw.get("cause_summary", "")).strip(),
        "evidence": str(raw.get("evidence", "")).strip(),
        "problem_phrase": str(raw.get("problem_phrase", "")).strip(),
        "suggested_correction": str(raw.get("suggested_correction", "")).strip(),
    }


def build_user_prompt(item: dict) -> str:
    refs = item["references"]
    metrics = item["metric_metadata"]
    return JUDGE_USER_PROMPT_TEMPLATE.format(
        passage_id=item["passage_id"],
        normalized_drift=metrics["normalized_drift"],
        sim_best=metrics["sim_best"],
        pali=item["pali"],
        sujato=refs["sujato"],
        thanissaro=refs["thanissaro"],
        bodhi=refs["bodhi"],
        candidate=item["candidate_translation"],
    )


def make_request(
    api_key: str,
    model: str,
    item: dict,
    reasoning_effort: str,
    temperature: float,
    max_tokens: int,
) -> tuple[dict, dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(item)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "plugins": [{"id": "response-healing"}],
        "reasoning": get_reasoning_config(reasoning_effort),
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/palibench",
        "X-Title": "Classical Translation Error Survey",
    }
    response = requests.post(
        OPENROUTER_API_URL,
        headers=headers,
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices", [])
    if not choices:
        raise ValueError(f"No choices in response: {json.dumps(data)[:1000]}")
    content = choices[0].get("message", {}).get("content", "")
    if not content:
        raise ValueError(f"Empty response content: {json.dumps(choices[0])[:1000]}")
    judgment = normalize_judgment(try_parse_json(content))
    usage = data.get("usage", {})
    usage_info = {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "reasoning_tokens": usage.get(
            "reasoning_tokens",
            usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
        ),
    }
    return judgment, usage_info


def load_or_initialize_output(
    output_path: Path,
    input_path: Path,
    input_data: dict,
    model: str,
    reasoning_effort: str,
    temperature: float,
    max_tokens: int,
) -> dict:
    if output_path.exists():
        output = load_json(output_path)
        output.setdefault("metadata", {})
        output["metadata"]["last_resumed_at"] = datetime.now().isoformat()
        return output

    metadata = {
        "created_at": datetime.now().isoformat(),
        "judge_model": model,
        "input_file": str(input_path),
        "reasoning_effort": reasoning_effort,
        "reasoning_request_config": get_reasoning_config(reasoning_effort),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "item_count": len(input_data["items"]),
        "prompt_version": "research_plan_appendix_b_2026-05-08",
        "source_metadata": input_data.get("metadata", {}),
    }
    return {
        "metadata": metadata,
        "items": input_data["items"],
        "usage": {
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_reasoning_tokens": 0,
            "total_tokens": 0,
        },
    }


def recompute_usage_totals(output: dict) -> None:
    """Recompute aggregate usage from per-item usage records."""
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
    parser = argparse.ArgumentParser(description="Run a validation-set LLM judge via OpenRouter.")
    parser.add_argument("--model", required=True, help="OpenRouter judge model ID")
    parser.add_argument("--input", default=DEFAULT_INPUT, help=f"Input JSON file (default: {DEFAULT_INPUT})")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--output-suffix", default="validation_300", help="Output filename suffix after sanitized model name (default: validation_300)")
    parser.add_argument("--reasoning", default="none", choices=VALID_REASONING_LEVELS, help="OpenRouter reasoning effort (default: none)")
    parser.add_argument("--temperature", type=float, default=0, help="Sampling temperature (default: 0)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"Max output tokens (default: {DEFAULT_MAX_TOKENS})")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help=f"Delay between items in seconds (default: {DEFAULT_DELAY})")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in environment or .env file")
        sys.exit(1)

    repo_root = Path(__file__).resolve().parent.parent
    input_path = repo_root / args.input
    input_data = load_json(input_path)

    output_dir = repo_root / args.output_dir
    output_path = output_dir / f"{sanitize_model_name(args.model)}_{args.output_suffix}.json"
    output = load_or_initialize_output(
        output_path=output_path,
        input_path=input_path,
        input_data=input_data,
        model=args.model,
        reasoning_effort=args.reasoning,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    completed = {
        item["item_id"]
        for item in output["items"]
        if item.get("judge_adjudication", {}).get("label")
    }

    print("=" * 60)
    print(f"Judge model: {args.model}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Reasoning request: {get_reasoning_config(args.reasoning)}")
    print(f"Completed: {len(completed)}/{len(output['items'])}")
    print("One validation item per API call.")
    print("=" * 60)

    for index, item in enumerate(output["items"], start=1):
        item_id = item["item_id"]
        if item_id in completed:
            continue

        print(f"[{index:03d}/{len(output['items'])}] {item_id} {item['passage_id']} ... ", end="", flush=True)
        last_error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                judgment, usage = make_request(
                    api_key=api_key,
                    model=args.model,
                    item=item,
                    reasoning_effort=args.reasoning,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                item["judge_adjudication"] = judgment
                item["judged_at"] = datetime.now().isoformat()
                item["usage"] = usage
                recompute_usage_totals(output)
                output["metadata"]["last_updated"] = datetime.now().isoformat()
                save_json(output_path, output)
                reasoning_note = f", reasoning={usage['reasoning_tokens']}" if usage.get("reasoning_tokens") else ""
                print(f"{judgment['label']} ({judgment['confidence']}; tokens={usage['total_tokens']}{reasoning_note})")
                break
            except requests.exceptions.HTTPError as exc:
                last_error = exc
                status = exc.response.status_code if exc.response is not None else "unknown"
                wait = 2 ** attempt
                print(f"\n  HTTP {status}; retry {attempt}/{MAX_RETRIES} after {wait}s")
                time.sleep(wait)
            except Exception as exc:
                last_error = exc
                wait = 2 ** attempt
                print(f"\n  Error: {exc}; retry {attempt}/{MAX_RETRIES} after {wait}s")
                time.sleep(wait)
        else:
            print(f"\nStopping after {MAX_RETRIES} failed attempts on {item_id}: {last_error}")
            save_json(output_path, output)
            sys.exit(1)

        if args.delay > 0:
            time.sleep(args.delay)

    print("=" * 60)
    print("JUDGING COMPLETE")
    recompute_usage_totals(output)
    save_json(output_path, output)
    print(f"Output saved to: {output_path}")
    print(f"Total tokens: {output['usage']['total_tokens']:,}")
    print(f"Reasoning tokens: {output['usage']['total_reasoning_tokens']:,}")


if __name__ == "__main__":
    main()
