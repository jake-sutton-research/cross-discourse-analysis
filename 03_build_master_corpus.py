#!/usr/bin/env python3
"""
Build a paragraph-level master corpus from the supplied Reddit and institutional
collector output formats.

Reddit comments are retained as one unit each. Institutional documents are split
into paragraphs at every newline. Consecutive newlines are treated as a single
paragraph boundary. Original metadata and source files are preserved.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List

META_RE = re.compile(r"^([A-Z][A-Z0-9_]*)\s*:\s*(.*)$")
SEPARATOR_RE = re.compile(
    r"^-{3,}\s*(COMMENT TEXT|DOCUMENT TEXT)\s*-{3,}$",
    re.I
)

FIELDS = [
    "unit_id", "document_id", "source_type", "platform", "subreddit",
    "organisation", "source_category", "document_type", "title", "author",
    "published_date", "collected_at", "url", "unit_type", "unit_index",
    "word_count", "context_before", "text", "context_after", "source_file"
]


def parse_source_file(path: Path) -> tuple[Dict[str, str], str]:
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

        match = META_RE.match(line.strip())
        if match:
            metadata[match.group(1).lower()] = match.group(2).strip()

    if body_start is None:
        # Institutional files may have a blank line after metadata
        # without an explicit content marker.
        blank = next(
            (i for i, line in enumerate(lines) if not line.strip()),
            None
        )
        body_start = blank + 1 if blank is not None else 0

    return metadata, "\n".join(lines[body_start:]).strip()


def split_paragraphs(text: str) -> List[str]:
    """
    Split institutional text on one or more consecutive newlines.

    A single newline separates paragraphs.
    Multiple consecutive newlines are treated as one boundary.
    Internal whitespace within each paragraph is collapsed.
    """
    chunks = re.split(r"\n+", text)

    return [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in chunks
        if paragraph.strip()
    ]


def make_id(document_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(
        f"{document_id}|{index}|{text}".encode("utf-8")
    ).hexdigest()[:12]

    return f"{document_id or 'unknown'}_{index:04d}_{digest}"


def collect(root: Path) -> List[dict]:
    records: List[dict] = []

    for path in sorted(root.rglob("*.txt")):
        if (
            path.name.lower() in {"collection.log"}
            or "browser_profile" in path.parts
        ):
            continue

        if path.name.startswith("comment_") or "public_data" in path.parts:
            expected = "public"
        elif "institutional_data" in path.parts:
            expected = "institutional"
        else:
            expected = ""

        try:
            meta, body = parse_source_file(path)
        except OSError as exc:
            print(f"WARNING: cannot read {path}: {exc}")
            continue

        source_type = meta.get("source_type", expected).lower()

        if source_type not in {"public", "institutional"} or not body:
            continue

        doc_id = meta.get("document_id", path.stem)

        if source_type == "public":
            # Retain each Reddit comment as one complete unit.
            units = [re.sub(r"\s+", " ", body).strip()]
            unit_type = "reddit_comment"
        else:
            # Split institutional documents at every newline.
            units = split_paragraphs(body)
            unit_type = "institutional_paragraph"

        for index, unit_text in enumerate(units, start=1):
            if not unit_text:
                continue

            context_before = (
                units[index - 2]
                if source_type == "institutional" and index > 1
                else ""
            )

            context_after = (
                units[index]
                if source_type == "institutional" and index < len(units)
                else ""
            )

            row = {
                "unit_id": make_id(doc_id, index, unit_text),
                "document_id": doc_id,
                "source_type": source_type,
                "platform": meta.get(
                    "platform",
                    "Reddit" if source_type == "public" else "web"
                ),
                "subreddit": meta.get("subreddit", ""),
                "organisation": meta.get("organisation", ""),
                "source_category": meta.get("source_category", ""),
                "document_type": meta.get("document_type", ""),
                "title": meta.get("title", ""),
                "author": meta.get("author", ""),
                "published_date": meta.get(
                    "date",
                    meta.get("published_date", "")
                ),
                "collected_at": meta.get("collected_at", ""),
                "url": meta.get("url", ""),
                "unit_type": unit_type,
                "unit_index": index,
                "word_count": len(unit_text.split()),
                "context_before": context_before,
                "text": unit_text,
                "context_after": context_after,
                "source_file": str(path),
            }

            records.append(row)

    # Stable de-duplication by unit ID.
    unique = {}

    for row in records:
        unique.setdefault(row["unit_id"], row)

    return list(unique.values())


def main():
    parser = argparse.ArgumentParser(
        description="Build the thesis master corpus."
    )

    parser.add_argument("--public-dir", default="public_data")
    parser.add_argument("--institutional-dir", default="institutional_data")
    parser.add_argument("--output-dir", default="processed_data")

    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    rows = []

    for folder in (
        Path(args.public_dir),
        Path(args.institutional_dir)
    ):
        if folder.exists():
            rows.extend(collect(folder))
        else:
            print(f"WARNING: input folder not found: {folder}")

    # De-duplicate across folders as well.
    unique = {}

    for row in rows:
        unique.setdefault(row["unit_id"], row)

    rows = list(unique.values())

    csv_path = output / "master_corpus.csv"
    jsonl_path = output / "master_corpus.jsonl"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_units": len(rows),
        "reddit_comments": sum(
            r["source_type"] == "public" for r in rows
        ),
        "institutional_paragraphs": sum(
            r["source_type"] == "institutional" for r in rows
        ),
        "unique_documents": len({
            r["document_id"] for r in rows
        }),
        "missing_dates": sum(
            not r["published_date"]
            or r["published_date"].lower() == "unknown"
            for r in rows
        ),
        "missing_urls": sum(
            not r["url"] for r in rows
        ),
    }

    (output / "corpus_audit.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print(f"Saved: {csv_path} and {jsonl_path}")


if __name__ == "__main__":
    main()
