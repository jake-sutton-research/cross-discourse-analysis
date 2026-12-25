
#!/usr/bin/env python3
"""
Build a sentence-based master corpus from Reddit and institutional
collector output formats.

PUBLIC / REDDIT DATA
--------------------
Each Reddit comment is retained as one complete unit.

INSTITUTIONAL DATA
------------------
Institutional documents are split into sentence-based chunks
using spaCy's trained dependency parser.

Chunking rules:
- Target minimum: 35 words.
- Target maximum: 225 words.
- Chunks end at sentence boundaries.
- Sentences are never deliberately split.
- Oversized sentences are retained intact and flagged.
- Short final remainders are merged into the preceding chunk
  where possible without exceeding 225 words.
- If merging is impossible, short chunks are retained and flagged.
- Newlines and line wrapping do not automatically create boundaries.
- Explicit headings and bullet points are retained.
- Final fragments without punctuation are retained.

PROCESSING
----------
- spaCy processes institutional documents in batches using nlp.pipe().
- The spaCy model is loaded once.
- Original source files are preserved.
- Metadata is retained.
- Stable unit IDs are generated.
- Duplicate units are removed.
- Context before and after each chunk is retained.

OUTPUT
------
processed_data/
    master_corpus.csv
    master_corpus.jsonl
    corpus_audit.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import spacy


# =============================================================
# CONFIGURATION
# =============================================================

MIN_WORDS = 35
MAX_WORDS = 225

SPACY_MODEL = "en_core_web_sm"

BATCH_SIZE = 64

UNIT_TYPE_PUBLIC = "reddit_comment"
UNIT_TYPE_INSTITUTIONAL = "institutional_chunk"


META_RE = re.compile(
    r"^([A-Z][A-Z0-9_]*)\s*:\s*(.*)$"
)

SEPARATOR_RE = re.compile(
    r"^-{3,}\s*(COMMENT TEXT|DOCUMENT TEXT)\s*-{3,}$",
    re.I
)

MARKDOWN_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,6}\s+"
)

BULLET_RE = re.compile(
    r"^\s*(?:[-*+•▪◦]|\d+[.)])\s+"
)

ENDING_PUNCTUATION_RE = re.compile(
    r'[.!?]["\'”’)\]]*$'
)


FIELDS = [
    "unit_id",
    "document_id",
    "source_type",
    "platform",
    "subreddit",
    "organisation",
    "source_category",
    "document_type",
    "title",
    "author",
    "published_date",
    "collected_at",
    "url",
    "unit_type",
    "unit_index",
    "word_count",
    "context_before",
    "text",
    "context_after",
    "source_file"
]


# =============================================================
# SPACY MODEL
# =============================================================

def load_spacy_model():

    """
    Load spaCy once.

    The trained dependency parser is used for sentence
    boundary detection.
    """

    try:

        nlp = spacy.load(SPACY_MODEL)

    except OSError as exc:

        raise RuntimeError(
            f"spaCy model '{SPACY_MODEL}' is not installed.\n\n"
            "Install using:\n"
            "pip install spacy\n"
            "python -m spacy download en_core_web_sm"
        ) from exc

    if not nlp.has_pipe("parser"):

        raise RuntimeError(
            "The selected spaCy model does not contain "
            "a dependency parser."
        )

    return nlp


# =============================================================
# TEXT NORMALISATION
# =============================================================

def normalise_whitespace(text: str) -> str:

    """
    Normalise Windows, Unix and legacy Mac line endings.

    Collapse tabs, newlines and consecutive whitespace.

    This function does not remove words or punctuation.
    """

    if not text:
        return ""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = text.replace("\n", " ")
    text = text.replace("\t", " ")

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def is_heading_or_bullet(
    line: str,
    previous_blank: bool
) -> bool:

    """
    Identify explicit structural headings and bullet points.

    Recognised:
    - Markdown headings.
    - Bullet points.
    - Numbered list items.
    - Short uppercase headings.
    - Short standalone headings preceded by a blank line.
    """

    stripped = line.strip()

    if not stripped:
        return False

    if MARKDOWN_HEADING_RE.match(stripped):
        return True

    if BULLET_RE.match(stripped):
        return True

    words = stripped.split()

    if len(words) > 15:
        return False

    # Short uppercase headings.
    letters = [
        char for char in stripped
        if char.isalpha()
    ]

    if letters and all(
        char.isupper()
        for char in letters
    ):
        return True

    # Short standalone headings preceded by a blank line.
    if (
        previous_blank
        and len(words) <= 10
        and not ENDING_PUNCTUATION_RE.search(stripped)
    ):
        return True

    return False


def prepare_institutional_segments(
    text: str
) -> List[str]:

    """
    Prepare institutional text for sentence processing.

    Normal line wrapping is joined into continuous text.

    Explicit headings and bullet items are retained as separate
    text segments so they cannot disappear into neighbouring text.

    These segments are later combined into chunks using the
    normal word limits.
    """

    if not text:
        return []

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    lines = text.split("\n")

    segments = []
    regular_lines = []

    previous_blank = True

    def flush_regular_lines():

        nonlocal regular_lines

        if regular_lines:

            combined = normalise_whitespace(
                " ".join(regular_lines)
            )

            if combined:
                segments.append(combined)

            regular_lines = []

    for line in lines:

        stripped = line.strip()

        if not stripped:

            previous_blank = True
            continue

        if is_heading_or_bullet(
            stripped,
            previous_blank
        ):

            flush_regular_lines()

            # Remove Markdown heading markers.
            heading = re.sub(
                r"^\s{0,3}#{1,6}\s+",
                "",
                stripped
            ).strip()

            if heading:
                segments.append(heading)

        else:

            regular_lines.append(stripped)

        previous_blank = False

    flush_regular_lines()

    return segments


# =============================================================
# SOURCE FILE PARSING
# =============================================================

def parse_source_file(
    path: Path
) -> tuple[Dict[str, str], str]:

    """
    Extract metadata and document body.
    """

    metadata: Dict[str, str] = {}

    lines = path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    body_start = None

    for i, line in enumerate(lines):

        if SEPARATOR_RE.match(line.strip()):

            body_start = i + 1
            break

        match = META_RE.match(
            line.strip()
        )

        if match:

            metadata[
                match.group(1).lower()
            ] = match.group(2).strip()

    if body_start is None:

        blank = next(
            (
                i
                for i, line in enumerate(lines)
                if not line.strip()
            ),
            None
        )

        body_start = (
            blank + 1
            if blank is not None
            else 0
        )

    body = "\n".join(
        lines[body_start:]
    ).strip()

    return metadata, body


# =============================================================
# SENTENCE EXTRACTION
# =============================================================

def extract_sentences(doc) -> List[str]:

    """
    Extract complete sentences from a processed spaCy Doc.

    Trailing fragments without punctuation are retained because
    spaCy returns them as sentence spans.

    No text is intentionally discarded.
    """

    sentences = []

    for sentence in doc.sents:

        sentence_text = sentence.text.strip()

        if sentence_text:
            sentences.append(sentence_text)

    return sentences


# =============================================================
# SENTENCE-BASED CHUNKING
# =============================================================

def build_chunks(
    sentences: List[str],
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS
) -> List[str]:

    """
    Combine complete sentences into chunks targeting
    min_words to max_words.

    Sentences are never split.

    Short final remainders are merged into the preceding
    chunk when doing so does not exceed max_words.

    Individual oversized sentences are retained intact.

    Note:
    The minimum is a target, not an absolute constraint.
    A short chunk can remain when merging would exceed
    the maximum or when the source itself is very short.
    """

    if min_words < 1:

        raise ValueError(
            "min_words must be at least 1."
        )

    if max_words < min_words:

        raise ValueError(
            "max_words must be greater than or equal to min_words."
        )

    chunks = []

    current_sentences = []

    current_word_count = 0

    for sentence in sentences:

        sentence = normalise_whitespace(sentence)

        if not sentence:
            continue

        sentence_word_count = len(
            sentence.split()
        )

        # -----------------------------------------------------
        # Individual sentence exceeds maximum.
        # Retain it intact and flag it in the audit.
        # -----------------------------------------------------

        if sentence_word_count > max_words:

            if current_sentences:

                chunks.append(
                    " ".join(current_sentences)
                )

                current_sentences = []
                current_word_count = 0

            chunks.append(sentence)

            continue

        # -----------------------------------------------------
        # Adding sentence would exceed maximum.
        # Emit current chunk before adding next sentence.
        # -----------------------------------------------------

        if (
            current_sentences
            and current_word_count + sentence_word_count > max_words
        ):

            chunks.append(
                " ".join(current_sentences)
            )

            current_sentences = []
            current_word_count = 0

        current_sentences.append(sentence)

        current_word_count += sentence_word_count

    # ---------------------------------------------------------
    # Handle final accumulated chunk.
    # ---------------------------------------------------------

    if current_sentences:

        final_chunk = " ".join(
            current_sentences
        )

        final_word_count = current_word_count

        # Merge short remainder into preceding chunk if possible.
        if (
            final_word_count < min_words
            and chunks
        ):

            previous_word_count = len(
                chunks[-1].split()
            )

            if (
                previous_word_count + final_word_count
                <= max_words
            ):

                chunks[-1] = (
                    chunks[-1] + " " + final_chunk
                )

            else:

                chunks.append(final_chunk)

        else:

            chunks.append(final_chunk)

    return chunks


def chunk_sentences(
    text: str,
    nlp,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS
) -> List[str]:

    """
    Standalone sentence-based chunking function.

    The main corpus pipeline uses nlp.pipe() for batch processing.
    This function is useful for testing individual documents.
    """

    segments = prepare_institutional_segments(text)

    if not segments:
        return []

    docs = list(
        nlp.pipe(
            segments,
            batch_size=BATCH_SIZE
        )
    )

    sentences = []

    for doc in docs:

        sentences.extend(
            extract_sentences(doc)
        )

    return build_chunks(
        sentences,
        min_words=min_words,
        max_words=max_words
    )


# =============================================================
# UNIT ID GENERATION
# =============================================================

def make_id(
    document_id: str,
    index: int,
    text: str
) -> str:

    """
    Generate a deterministic unique unit ID.
    """

    digest = hashlib.sha256(
        f"{document_id}|{index}|{text}".encode("utf-8")
    ).hexdigest()[:12]

    return (
        f"{document_id or 'unknown'}_"
        f"{index:04d}_"
        f"{digest}"
    )


# =============================================================
# RECORD GENERATION
# =============================================================

def make_records(
    meta: Dict[str, str],
    path: Path,
    units: List[str],
    source_type: str
) -> List[dict]:

    """
    Convert processed units into corpus records.
    """

    records = []

    doc_id = meta.get(
        "document_id",
        path.stem
    )

    if source_type == "public":

        unit_type = UNIT_TYPE_PUBLIC

    else:

        unit_type = UNIT_TYPE_INSTITUTIONAL

    for index, unit_text in enumerate(
        units,
        start=1
    ):

        if not unit_text:
            continue

        context_before = (
            units[index - 2]
            if (
                source_type == "institutional"
                and index > 1
            )
            else ""
        )

        context_after = (
            units[index]
            if (
                source_type == "institutional"
                and index < len(units)
            )
            else ""
        )

        row = {

            "unit_id": make_id(
                doc_id,
                index,
                unit_text
            ),

            "document_id": doc_id,

            "source_type": source_type,

            "platform": meta.get(
                "platform",
                (
                    "Reddit"
                    if source_type == "public"
                    else "web"
                )
            ),

            "subreddit": meta.get(
                "subreddit",
                ""
            ),

            "organisation": meta.get(
                "organisation",
                ""
            ),

            "source_category": meta.get(
                "source_category",
                ""
            ),

            "document_type": meta.get(
                "document_type",
                ""
            ),

            "title": meta.get(
                "title",
                ""
            ),

            "author": meta.get(
                "author",
                ""
            ),

            "published_date": meta.get(
                "date",
                meta.get("published_date", "")
            ),

            "collected_at": meta.get(
                "collected_at",
                ""
            ),

            "url": meta.get(
                "url",
                ""
            ),

            "unit_type": unit_type,

            "unit_index": index,

            "word_count": len(
                unit_text.split()
            ),

            "context_before": context_before,

            "text": unit_text,

            "context_after": context_after,

            "source_file": str(path),

        }

        records.append(row)

    return records


# =============================================================
# COLLECTION AND BATCH PROCESSING
# =============================================================

def collect(
    folders: List[Path],
    nlp
) -> tuple[List[dict], dict]:

    """
    Collect source files and batch-process institutional documents.

    All institutional text segments are processed using nlp.pipe().
    The model is not reloaded between files.
    """

    records = []

    institutional_documents = []

    stats = Counter()

    # ---------------------------------------------------------
    # STEP 1: Read source files and extract metadata.
    # ---------------------------------------------------------

    for root in folders:

        if not root.exists():

            print(
                f"WARNING: input folder not found: {root}"
            )

            stats["missing_input_directories"] += 1

            continue

        for path in sorted(root.rglob("*.txt")):

            if (
                path.name.lower() == "collection.log"
                or "browser_profile" in path.parts
            ):

                stats["excluded_files"] += 1
                continue

            if (
                path.name.startswith("comment_")
                or "public_data" in path.parts
            ):

                expected = "public"

            elif "institutional_data" in path.parts:

                expected = "institutional"

            else:

                expected = ""

            try:

                meta, body = parse_source_file(path)

            except OSError as exc:

                print(
                    f"WARNING: cannot read {path}: {exc}"
                )

                stats["unreadable_files"] += 1

                continue

            stats["files_read"] += 1

            source_type = meta.get(
                "source_type",
                expected
            ).lower()

            if source_type not in {
                "public",
                "institutional"
            }:

                stats["unsupported_source_type"] += 1
                continue

            if not body:

                stats["empty_source_files"] += 1
                continue

            stats["nonempty_source_files"] += 1

            # -------------------------------------------------
            # PUBLIC DATA
            # -------------------------------------------------

            if source_type == "public":

                unit_text = normalise_whitespace(body)

                if not unit_text:

                    stats["empty_public_units"] += 1
                    continue

                records.extend(
                    make_records(
                        meta,
                        path,
                        [unit_text],
                        source_type
                    )
                )

                stats["reddit_comments"] += 1

            # -------------------------------------------------
            # INSTITUTIONAL DATA
            # -------------------------------------------------

            else:

                segments = prepare_institutional_segments(
                    body
                )

                if not segments:

                    stats["empty_institutional_documents"] += 1
                    continue

                institutional_documents.append({

                    "meta": meta,

                    "path": path,

                    "segments": segments,

                })

                stats["institutional_documents"] += 1

    # ---------------------------------------------------------
    # STEP 2: Flatten institutional segments.
    # ---------------------------------------------------------

    all_segments = []

    for document in institutional_documents:

        all_segments.extend(
            document["segments"]
        )

    # ---------------------------------------------------------
    # STEP 3: Process all segments with nlp.pipe().
    # ---------------------------------------------------------

    processed_docs = []

    if all_segments:

        print(
            f"Batch-processing {len(all_segments):,} "
            "institutional text segments with spaCy..."
        )

        processed_docs = list(
            nlp.pipe(
                all_segments,
                batch_size=BATCH_SIZE
            )
        )

    # ---------------------------------------------------------
    # STEP 4: Reconstruct documents and create chunks.
    # ---------------------------------------------------------

    doc_cursor = 0

    for document in institutional_documents:

        segment_count = len(
            document["segments"]
        )

        document_docs = processed_docs[
            doc_cursor:
            doc_cursor + segment_count
        ]

        doc_cursor += segment_count

        sentences = []

        for doc in document_docs:

            sentences.extend(
                extract_sentences(doc)
            )

        stats["institutional_sentences"] += len(
            sentences
        )

        chunks = build_chunks(
            sentences,
            min_words=MIN_WORDS,
            max_words=MAX_WORDS
        )

        if not chunks:

            stats["empty_chunked_documents"] += 1
            continue

        stats["institutional_chunks"] += len(
            chunks
        )

        stats["institutional_sentences_retained"] += len(
            sentences
        )

        records.extend(
            make_records(
                document["meta"],
                document["path"],
                chunks,
                "institutional"
            )
        )

    return records, dict(stats)


# =============================================================
# CORPUS INTEGRITY CHECKS
# =============================================================

def audit_corpus(
    rows: List[dict],
    processing_stats: dict
) -> dict:

    """
    Run integrity checks and generate audit statistics.
    """

    institutional_rows = [
        row for row in rows
        if row["source_type"] == "institutional"
    ]

    public_rows = [
        row for row in rows
        if row["source_type"] == "public"
    ]

    # ---------------------------------------------------------
    # Duplicate IDs.
    # ---------------------------------------------------------

    id_counts = Counter(
        row["unit_id"]
        for row in rows
    )

    duplicate_ids = [
        unit_id
        for unit_id, count in id_counts.items()
        if count > 1
    ]

    # ---------------------------------------------------------
    # Empty units.
    # ---------------------------------------------------------

    empty_units = [
        row["unit_id"]
        for row in rows
        if not row["text"].strip()
    ]

    # ---------------------------------------------------------
    # Institutional chunks below minimum.
    # ---------------------------------------------------------

    below_minimum_chunks = [
        row
        for row in institutional_rows
        if row["word_count"] < MIN_WORDS
    ]

    # ---------------------------------------------------------
    # Institutional chunks above maximum.
    # ---------------------------------------------------------

    oversized_chunks = [
        row
        for row in institutional_rows
        if row["word_count"] > MAX_WORDS
    ]

    # ---------------------------------------------------------
    # Word-count distribution.
    # ---------------------------------------------------------

    institutional_word_counts = [
        row["word_count"]
        for row in institutional_rows
    ]

    if institutional_word_counts:

        average_words = round(
            sum(institutional_word_counts)
            / len(institutional_word_counts),
            2
        )

        maximum_words = max(
            institutional_word_counts
        )

        minimum_words = min(
            institutional_word_counts
        )

    else:

        average_words = 0
        maximum_words = 0
        minimum_words = 0

    # ---------------------------------------------------------
    # Documents and source files.
    # ---------------------------------------------------------

    unique_documents = len({
        row["document_id"]
        for row in rows
    })

    unique_source_files = len({
        row["source_file"]
        for row in rows
    })

    # ---------------------------------------------------------
    # Missing metadata.
    # ---------------------------------------------------------

    missing_dates = sum(
        not row["published_date"]
        or row["published_date"].lower() == "unknown"
        for row in rows
    )

    missing_urls = sum(
        not row["url"]
        for row in rows
    )

    # ---------------------------------------------------------
    # Context integrity.
    # ---------------------------------------------------------

    missing_context_before = sum(
        row["source_type"] == "institutional"
        and row["unit_index"] > 1
        and not row["context_before"]
        for row in rows
    )

    # Group rows by document to check context_after correctly.
    grouped_rows = {}

    for row in institutional_rows:

        grouped_rows.setdefault(
            row["document_id"],
            []
        ).append(row)

    missing_context_after = 0

    for document_rows in grouped_rows.values():

        document_rows.sort(
            key=lambda row: row["unit_index"]
        )

        for row in document_rows[:-1]:

            if not row["context_after"]:
                missing_context_after += 1

    # ---------------------------------------------------------
    # Unit index integrity.
    # ---------------------------------------------------------

    index_problems = []

    grouped_indices = {}

    for row in rows:

        key = (
            row["document_id"],
            row["source_file"]
        )

        grouped_indices.setdefault(
            key,
            []
        ).append(
            row["unit_index"]
        )

    for doc_key, indices in grouped_indices.items():

        expected = list(
            range(1, len(indices) + 1)
        )

        if sorted(indices) != expected:

            index_problems.append(
                str(doc_key)
            )

    # ---------------------------------------------------------
    # Final audit.
    # ---------------------------------------------------------

    audit = {

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "processing_configuration": {

            "minimum_chunk_words": MIN_WORDS,

            "maximum_chunk_words": MAX_WORDS,

            "sentence_segmentation": (
                "spaCy dependency parser"
            ),

            "spacy_model": SPACY_MODEL,

            "spacy_version": spacy.__version__,

            "batch_processing": True,

            "batch_size": BATCH_SIZE,

            "newline_handling": (
                "Normalised as whitespace except "
                "explicit headings and bullets"
            ),

            "sentence_splitting": False,

            "oversized_sentence_policy": (
                "Retain complete sentence and flag"
            ),

            "short_remainder_policy": (
                "Merge into preceding chunk if within "
                "maximum; otherwise retain and flag"
            ),

            "reddit_policy": (
                "Retain each comment as one complete unit"
            ),

        },

        "corpus_totals": {

            "total_units": len(rows),

            "reddit_comments": len(public_rows),

            "institutional_chunks": len(
                institutional_rows
            ),

            "unique_documents": unique_documents,

            "unique_source_files": unique_source_files,

        },

        "institutional_chunk_statistics": {

            "average_words": average_words,

            "minimum_words_observed": minimum_words,

            "maximum_words_observed": maximum_words,

            "minimum_target_words": MIN_WORDS,

            "maximum_target_words": MAX_WORDS,

            "below_minimum_chunk_count": len(
                below_minimum_chunks
            ),

            "below_minimum_chunk_unit_ids": [
                row["unit_id"]
                for row in below_minimum_chunks
            ],

            "below_minimum_chunk_word_counts": {
                row["unit_id"]: row["word_count"]
                for row in below_minimum_chunks
            },

            "oversized_chunk_count": len(
                oversized_chunks
            ),

            "oversized_chunk_unit_ids": [
                row["unit_id"]
                for row in oversized_chunks
            ],

            "oversized_chunk_word_counts": {
                row["unit_id"]: row["word_count"]
                for row in oversized_chunks
            },

        },

        "metadata_completeness": {

            "missing_dates": missing_dates,

            "missing_urls": missing_urls,

        },

        "integrity_checks": {

            "duplicate_unit_ids": len(
                duplicate_ids
            ),

            "duplicate_unit_id_values": duplicate_ids,

            "empty_units": len(
                empty_units
            ),

            "empty_unit_ids": empty_units,

            "unit_index_problems": len(
                index_problems
            ),

            "unit_index_problem_documents": index_problems,

            "missing_context_before": missing_context_before,

            "missing_context_after": missing_context_after,

        },

        "collection_statistics": processing_stats,

        "status": {

            "duplicate_ids": (
                "PASS" if not duplicate_ids else "FAIL"
            ),

            "empty_units": (
                "PASS" if not empty_units else "FAIL"
            ),

            "unit_indices": (
                "PASS" if not index_problems else "FAIL"
            ),

            "chunk_maximum": (
                "PASS"
                if not oversized_chunks
                else "REVIEW REQUIRED"
            ),

            "chunk_minimum": (
                "PASS"
                if not below_minimum_chunks
                else "REVIEW REQUIRED"
            ),

        },

    }

    return audit


# =============================================================
# MAIN
# =============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Build a sentence-based thesis master corpus "
            "using spaCy."
        )
    )

    parser.add_argument(
        "--public-dir",
        default="public_data"
    )

    parser.add_argument(
        "--institutional-dir",
        default="institutional_data"
    )

    parser.add_argument(
        "--output-dir",
        default="processed_data"
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Load spaCy.
    # ---------------------------------------------------------

    print("\nLoading spaCy model...")

    nlp = load_spacy_model()

    print(
        f"Loaded: {SPACY_MODEL}"
    )

    print(
        f"spaCy version: {spacy.__version__}"
    )

    print(
        f"Target chunk size: {MIN_WORDS}–{MAX_WORDS} words"
    )

    # ---------------------------------------------------------
    # Collect sources.
    # ---------------------------------------------------------

    folders = [
        Path(args.public_dir),
        Path(args.institutional_dir)
    ]

    print("\nCollecting source files...")

    rows, processing_stats = collect(
        folders,
        nlp
    )

    # ---------------------------------------------------------
    # Deduplicate across folders.
    # ---------------------------------------------------------

    original_count = len(rows)

    unique = {}

    for row in rows:

        unique.setdefault(
            row["unit_id"],
            row
        )

    rows = list(
        unique.values()
    )

    duplicate_count = (
        original_count - len(rows)
    )

    print(
        f"\nRemoved {duplicate_count:,} duplicate units."
    )

    # ---------------------------------------------------------
    # Prepare output directory.
    # ---------------------------------------------------------

    output = Path(args.output_dir)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # ---------------------------------------------------------
    # Export CSV.
    # ---------------------------------------------------------

    csv_path = output / "master_corpus.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()

        writer.writerows(rows)

    # ---------------------------------------------------------
    # Export JSONL.
    # ---------------------------------------------------------

    jsonl_path = output / "master_corpus.jsonl"

    with jsonl_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

    # ---------------------------------------------------------
    # Generate corpus audit.
    # ---------------------------------------------------------

    audit = audit_corpus(
        rows,
        processing_stats
    )

    audit["collection_statistics"][
        "duplicates_removed"
    ] = duplicate_count

    audit_path = output / "corpus_audit.json"

    audit_path.write_text(
        json.dumps(
            audit,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ---------------------------------------------------------
    # Print results.
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("CORPUS BUILD COMPLETE")
    print("=" * 60)

    print(
        json.dumps(
            audit,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nOUTPUT FILES")

    print(f"CSV:    {csv_path}")
    print(f"JSONL:  {jsonl_path}")
    print(f"AUDIT:  {audit_path}")

    print("\n" + "=" * 60)

    if any(
        value == "FAIL"
        for value in audit["status"].values()
    ):

        print(
            "WARNING: One or more corpus integrity checks failed."
        )

    else:

        print(
            "Corpus integrity checks completed."
        )

    print("=" * 60)


if __name__ == "__main__":

    main()
