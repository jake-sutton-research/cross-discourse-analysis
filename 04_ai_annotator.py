#!/usr/bin/env python3
"""
AI-assisted thesis annotator using the OpenAI Responses API.

Input: master_corpus.csv or master_corpus.jsonl
Output: annotations.csv, annotations.jsonl, and failed_records.jsonl

All 15 research labels are binary multi-label fields.
AI annotations are provisional and require human review.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

# ============================================================
# LABEL DEFINITIONS
# ============================================================

LABELS = {
    "anthro_cognitive": "AI is represented as understanding, knowing, thinking, reasoning, learning or remembering in a human-like sense.",
    "anthro_emotional": "AI is attributed feelings or emotional experience, rather than merely producing emotionally worded output.",
    "anthro_intentional": "AI is represented as having intentions, plans, goals or motivations of its own. A programmed objective alone is not sufficient.",
    "anthro_social": "AI is represented through human-like social roles, relationships or interactional positioning (for example friend, companion or colleague).",

    "agency_human_directed": "AI acts under explicit human instruction, supervision or control.",
    "agency_delegated": "A person or organisation assigns a task or decision to AI to perform on their behalf.",
    "agency_collaborative": "Humans and AI are represented as working together or jointly contributing to a task or outcome.",
    "agency_autonomous": "AI is represented as independently initiating, selecting or determining actions or outcomes, with meaningful independence in the described context.",
    "agency_distributed": "Agency is represented as emerging across a network or interaction of human, institutional and technological actors rather than located in one actor.",

    "responsibility_human": "An individual human is explicitly or clearly held accountable for an action, decision or consequence.",
    "responsibility_institutional": "A public body, government department, university or other institution is held accountable.",
    "responsibility_corporate": "A private company or commercial provider is held accountable.",
    "responsibility_ai": "The AI system itself is explicitly represented as accountable, blameworthy or responsible for an action or consequence. Performing an action alone does not qualify.",
    "responsibility_shared": "Accountability is explicitly shared between two or more actors.",
    "responsibility_unspecified": "The paragraph discusses responsibility, accountability, blame or answerability, but does not identify who is accountable.",
}


# ============================================================
# STRUCTURED OUTPUT SCHEMA
# ============================================================

def build_schema() -> dict:

    properties: Dict[str, Any] = {}
    required = []

    for label in LABELS:
        properties[label] = {
            "type": "boolean",
            "description": LABELS[label]
        }
        required.append(label)

    properties.update({

        "dimension_rationale": {
            "type": "object",
            "properties": {
                "anthropomorphism": {"type": "string"},
                "agency": {"type": "string"},
                "responsibility": {"type": "string"}
            },
            "required": [
                "anthropomorphism",
                "agency",
                "responsibility"
            ],
            "additionalProperties": False
        },

        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "enum": list(LABELS)
                    },
                    "quote": {"type": "string"},
                    "explanation": {"type": "string"}
                },
                "required": [
                    "label",
                    "quote",
                    "explanation"
                ],
                "additionalProperties": False
            }
        },

        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"]
        },

        "needs_human_review": {
            "type": "boolean"
        },

        "review_note": {
            "type": "string"
        }

    })

    required += [
        "dimension_rationale",
        "evidence",
        "confidence",
        "needs_human_review",
        "review_note"
    ]

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False
    }


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """You are a careful research-assistance annotator for a thesis comparing public
(Reddit) and institutional discourse about artificial intelligence.

Task: classify ONLY the target paragraph using the supplied 15 binary labels.
The surrounding source metadata is descriptive context, not evidence for a label.
Do not infer a label from keywords alone. Interpret meaning, attribution, negation,
metaphor and context. The paragraph may receive multiple labels within and across
dimensions. A false label means the paragraph does not provide sufficient evidence.

CRITICAL CODING RULES:

1. Anthropomorphism is about human-like qualities attributed to AI. Describing
   computation, prediction, generation or data processing is not automatically
   anthropomorphic. Distinguish the AI from a human being discussed in the text.

2. Cognitive means human-like understanding, knowing, thinking, reasoning,
   learning or remembering attributed to AI. Do not label merely because a system
   calculates or processes data.

3. Emotional requires attribution of an emotional state or experience to AI.
   An AI producing empathetic wording is not, by itself, evidence that it feels.

4. Intentional requires attributed intentions, plans or motivations of its own.
   A system following a programmed objective is not automatically intentional.

5. Social requires a human-like social role or relationship, not merely that a
   user interacts with software.

6. Agency labels describe the organisation of action, not moral accountability.
   Human-directed, delegated, collaborative, autonomous and distributed may
   co-occur only when the paragraph supports each one. Delegated is an assigned
   task; autonomous requires meaningful independent action in context.

7. Responsibility is a separate dimension. An AI performing an action does NOT
   mean AI is responsible. Identify the actor explicitly held accountable.
   Use shared only where shared accountability is represented. Use unspecified
   only when responsibility/accountability/blame is discussed but its bearer is
   not identified. If responsibility is not discussed, all responsibility labels
   should be false.

8. Negated or rejected attributions are not positive attributions. For example,
   “the AI does not understand” is not cognitive anthropomorphism. If the text
   discusses a disputed attribution, explain the ambiguity and request review.

9. Use only evidence from the target paragraph. Evidence quotes must be exact,
   short excerpts copied from the target paragraph. If no positive label applies,
   return an empty evidence array.

10. Adjacent paragraphs, when supplied, are context only and may help resolve
    references or attribution. Apply labels to the target paragraph, not to
    content that appears only in the context paragraphs. Evidence quotes must
    still come from the target paragraph.

11. Do not guess from the source type, organisation, subreddit, author, or URL.

12. This is an assistive annotation, not ground truth. Set needs_human_review
    true when ambiguous, metaphorical, context-dependent, negated, ironic,
    contradictory, or otherwise uncertain. Even high-confidence records require
    human review before thesis use.

13. Return every label as a boolean and follow the required JSON schema exactly.
"""


# ============================================================
# INPUT HANDLING
# ============================================================

def read_input(path: Path) -> List[dict]:

    if path.suffix.lower() == ".jsonl":

        rows = []

        with path.open(encoding="utf-8") as f:

            for line_no, line in enumerate(f, 1):

                if line.strip():

                    try:
                        rows.append(json.loads(line))

                    except json.JSONDecodeError as exc:

                        print(
                            f"Skipping malformed JSONL line "
                            f"{line_no}: {exc}",
                            file=sys.stderr
                        )

        return rows

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def to_bool(value: Any) -> bool:

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "1", "true", "yes", "y"
    }


def load_existing(path: Path) -> set[str]:

    done = set()

    if not path.exists():
        return done

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        for row in csv.DictReader(f):

            if row.get("unit_id"):
                done.add(row["unit_id"])

    return done


# ============================================================
# SINGLE PARAGRAPH ANNOTATION
# ============================================================

def annotate_one(
    client: OpenAI,
    model: str,
    row: dict,
    max_retries: int
) -> dict:

    text = str(row.get("text", "")).strip()

    if not text:
        raise ValueError("Empty target text")

    user_payload = {

        "target_paragraph": text,

        "adjacent_context_for_interpretation_only": {

            "previous_paragraph": row.get(
                "context_before", ""
            ),

            "next_paragraph": row.get(
                "context_after", ""
            )

        },

        "source_metadata_for_context_only": {

            "source_type": row.get("source_type", ""),
            "platform": row.get("platform", ""),
            "subreddit": row.get("subreddit", ""),
            "organisation": row.get("organisation", ""),
            "source_category": row.get("source_category", ""),
            "title": row.get("title", ""),
            "published_date": row.get("published_date", ""),

        },

        "label_definitions": LABELS

    }

    for attempt in range(max_retries + 1):

        try:

            response = client.responses.create(

                model=model,

                input=[

                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },

                    {
                        "role": "user",
                        "content": json.dumps(
                            user_payload,
                            ensure_ascii=False
                        )
                    }

                ],

                text={

                    "format": {

                        "type": "json_schema",

                        "name": "thesis_paragraph_annotation",

                        "strict": True,

                        "schema": build_schema()

                    }

                }

            )

            raw = response.output_text

            if not raw:

                raise RuntimeError(
                    "API returned no output_text "
                    "(possible refusal or incomplete response)"
                )

            result = json.loads(raw)

            return result

        except Exception:

            if attempt >= max_retries:
                raise

            delay = min(
                60,
                (2 ** attempt) + random.random()
            )

            time.sleep(delay)


# ============================================================
# FLATTEN ANNOTATION INTO OUTPUT FORMAT
# ============================================================

def flatten(
    row: dict,
    result: dict,
    model: str
) -> dict:

    out = {

        "unit_id": row.get("unit_id", ""),
        "document_id": row.get("document_id", ""),
        "source_type": row.get("source_type", ""),
        "platform": row.get("platform", ""),
        "subreddit": row.get("subreddit", ""),
        "organisation": row.get("organisation", ""),
        "source_category": row.get("source_category", ""),
        "published_date": row.get("published_date", ""),
        "url": row.get("url", ""),
        "unit_type": row.get("unit_type", ""),
        "context_before": row.get("context_before", ""),
        "text": row.get("text", ""),
        "context_after": row.get("context_after", ""),

    }

    for label in LABELS:

        out[label] = int(bool(result[label]))

    out["anthropomorphism_rationale"] = (
        result["dimension_rationale"]["anthropomorphism"]
    )

    out["agency_rationale"] = (
        result["dimension_rationale"]["agency"]
    )

    out["responsibility_rationale"] = (
        result["dimension_rationale"]["responsibility"]
    )

    out["evidence_json"] = json.dumps(
        result["evidence"],
        ensure_ascii=False
    )

    out["confidence"] = result["confidence"]

    out["needs_human_review"] = int(
        bool(result["needs_human_review"])
    )

    out["human_review_status"] = "pending"
    out["human_reviewer"] = ""
    out["human_corrections_notes"] = ""

    out["annotation_model"] = model

    out["annotation_timestamp_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )

    return out


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Annotate corpus paragraphs using the OpenAI API."
    )

    parser.add_argument(
        "--input",
        default="processed_data/master_corpus.csv"
    )

    parser.add_argument(
        "--output-dir",
        default="annotation"
    )

    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-6-luna")
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Annotate only first N pending units; 0 means all."
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=4
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Maximum number of concurrent annotation requests."
    )

    parser.add_argument(
        "--min-words",
        type=int,
        default=1
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    if args.max_retries < 0:
        raise SystemExit("--max-retries cannot be negative")

    if args.min_words < 0:
        raise SystemExit("--min-words cannot be negative")

    if not os.getenv("OPENAI_API_KEY"):

        raise SystemExit(
            "Set OPENAI_API_KEY in your environment before running. "
            "Do not put the key in this script."
        )

    input_path = Path(args.input)

    if not input_path.exists():

        raise SystemExit(
            f"Input not found: {input_path}. "
            "Run 03_build_master_corpus.py first."
        )

    # --------------------------------------------------------
    # OUTPUT PATHS
    # --------------------------------------------------------

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = output_dir / "annotations.csv"
    jsonl_path = output_dir / "annotations.jsonl"
    failed_path = output_dir / "failed_records.jsonl"

    # --------------------------------------------------------
    # LOAD AND FILTER INPUT
    # --------------------------------------------------------

    rows = read_input(input_path)

    done = load_existing(csv_path)

    pending = [

        r for r in rows

        if r.get("unit_id")
        and r.get("unit_id") not in done

        and len(
            str(r.get("text", "")).split()
        ) >= args.min_words

    ]

    if args.limit > 0:
        pending = pending[:args.limit]

    print(
        f"Input units: {len(rows)} | "
        f"Already annotated: {len(done)} | "
        f"To annotate: {len(pending)}"
    )

    print(
        f"Model: {args.model} | "
        f"Concurrent workers: {args.workers}"
    )

    if not pending:

        print("No pending records to annotate.")
        return

    # --------------------------------------------------------
    # INITIALISE CLIENT
    # --------------------------------------------------------

    client = OpenAI()

    # --------------------------------------------------------
    # OUTPUT FIELDS
    # --------------------------------------------------------

    output_fields = [

        "unit_id",
        "document_id",
        "source_type",
        "platform",
        "subreddit",
        "organisation",
        "source_category",
        "published_date",
        "url",
        "unit_type",

        "context_before",
        "text",
        "context_after",

        *LABELS.keys(),

        "anthropomorphism_rationale",
        "agency_rationale",
        "responsibility_rationale",

        "evidence_json",
        "confidence",
        "needs_human_review",

        "human_review_status",
        "human_reviewer",
        "human_corrections_notes",

        "annotation_model",
        "annotation_timestamp_utc"

    ]

    # --------------------------------------------------------
    # OPEN OUTPUT FILES
    # --------------------------------------------------------

    csv_exists = (
        csv_path.exists()
        and csv_path.stat().st_size > 0
    )

    with (

        csv_path.open(
            "a",
            newline="",
            encoding="utf-8-sig"
        ) as cf,

        jsonl_path.open(
            "a",
            encoding="utf-8"
        ) as jf,

        failed_path.open(
            "a",
            encoding="utf-8"
        ) as ff

    ):

        writer = csv.DictWriter(
            cf,
            fieldnames=output_fields
        )

        if not csv_exists:

            writer.writeheader()
            cf.flush()

        # ----------------------------------------------------
        # CONCURRENT PROCESSING
        # ----------------------------------------------------

        print(
            f"\nStarting {len(pending)} annotation requests "
            f"using {args.workers} concurrent workers...\n"
        )

        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:

            # Submit all annotation tasks.
            future_to_row = {

                executor.submit(
                    annotate_one,
                    client,
                    args.model,
                    row,
                    args.max_retries
                ): row

                for row in pending

            }

            completed = 0

            # Process each result as soon as it finishes.
            for future in as_completed(future_to_row):

                row = future_to_row[future]

                completed += 1

                try:

                    result = future.result()

                    out = flatten(
                        row,
                        result,
                        args.model
                    )

                    # Write CSV.
                    writer.writerow(out)
                    cf.flush()

                    # Write JSONL.
                    jf.write(
                        json.dumps(
                            out,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    jf.flush()

                    print(
                        f"[{completed}/{len(pending)}] "
                        f"annotated {row['unit_id']} "
                        f"({result['confidence']})"
                    )

                except Exception as exc:

                    # Preserve failed records for later inspection.
                    failure = {

                        "unit_id": row.get("unit_id", ""),

                        "error": repr(exc),

                        "timestamp_utc": (
                            datetime.now(timezone.utc).isoformat()
                        )

                    }

                    ff.write(
                        json.dumps(
                            failure,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    ff.flush()

                    print(
                        f"[{completed}/{len(pending)}] "
                        f"FAILED {row.get('unit_id')}: {exc}",
                        file=sys.stderr
                    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\nFinished.")

    print(
        f"Review proposed annotations in: {csv_path}"
    )

    print(
        f"JSONL output: {jsonl_path}"
    )

    print(
        f"Failed records: {failed_path}"
    )

    print(
        "\nAll AI labels are provisional. "
        "Do not use them as final gold-standard labels "
        "without human review."
    )


if __name__ == "__main__":
    main()
