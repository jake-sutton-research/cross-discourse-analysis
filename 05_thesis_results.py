#!/usr/bin/env python3
"""Generate descriptive and exploratory results from AI-annotated data.

Reads annotation/annotations.csv produced by 04_ai_annotator.py and analyses
all valid rows using the 15 AI-proposed binary labels. Outputs CSV tables, PNG
figures, a plain-text report, and an analysis audit.

This script does not establish causal effects or fix sampling/cluster dependence.
AI annotations are model outputs, not independently validated ground truth.
Review the sampling design and report unit/document denominators in the thesis.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

LABEL_GROUPS = {
    "Anthropomorphism": ["anthro_cognitive", "anthro_emotional", "anthro_intentional", "anthro_social"],
    "Agency": ["agency_human_directed", "agency_delegated", "agency_collaborative", "agency_autonomous", "agency_distributed"],
    "Responsibility": ["responsibility_human", "responsibility_institutional", "responsibility_corporate", "responsibility_ai", "responsibility_shared", "responsibility_unspecified"],
}
LABELS = [label for labels in LABEL_GROUPS.values() for label in labels]


def parse_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if pd.isna(value):
        return np.nan
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y"}:
        return 1
    if value in {"0", "false", "no", "n"}:
        return 0
    return np.nan


def safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_").lower()[:60] or "unknown"


def cramers_v(table: np.ndarray, chi2: float) -> float:
    n = table.sum()
    if n == 0:
        return np.nan
    r, k = table.shape
    denom = n * min(r - 1, k - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else np.nan


def write_csv(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description="Create thesis tables and graphs from AI annotations.")
    parser.add_argument("--input", default="annotation/annotations.csv", help="Output CSV from Script 04")
    parser.add_argument("--output-dir", default="results", help="Folder for tables, figures and report")
    parser.add_argument("--min-group-n", type=int, default=5, help="Minimum source-group size for subgroup tables")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Cannot find {input_path}. Run Script 04 first.")
    outdir = Path(args.output_dir)
    tables_dir, figures_dir = outdir / "tables", outdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(input_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = [c for c in ["unit_id", "source_type", *LABELS] if c not in df_all.columns]
    if missing:
        raise SystemExit("Input is missing required columns: " + ", ".join(missing))

    # Analyse every row in the annotation file; no human-review status is required.
    df = df_all.copy()
    if df.empty:
        raise SystemExit("The annotation file contains no rows.")

    # Use the AI-proposed labels directly.
    label_source = {}
    for label in LABELS:
        df[label] = df[label].map(parse_bool)
        label_source[label] = label
        if df[label].isna().any():
            bad = int(df[label].isna().sum())
            raise SystemExit(f"{label} has {bad} missing/invalid values. Resolve these before analysis.")
        df[label] = df[label].astype(int)

    df["source_type"] = df["source_type"].astype(str).str.strip().str.lower()
    df = df[df["source_type"].isin(["public", "institutional"])].copy()
    if df.empty:
        raise SystemExit("No rows with source_type 'public' or 'institutional'.")
    if df["unit_id"].duplicated().any():
        duplicates = int(df["unit_id"].duplicated().sum())
        raise SystemExit(f"Found {duplicates} duplicate unit_id values in eligible data. Deduplicate first.")

    # Metadata and audit.
    source_counts = df["source_type"].value_counts().to_dict()
    doc_col = "document_id" if "document_id" in df.columns else None
    doc_counts = df.groupby("source_type")[doc_col].nunique().to_dict() if doc_col else {}
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(input_path),
        "rows_in_input": int(len(df_all)),
        "rows_included": int(len(df)),
        "rows_excluded_as_invalid_source": int(len(df_all) - len(df)),
        "source_unit_counts": {str(k): int(v) for k, v in source_counts.items()},
        "source_document_counts": {str(k): int(v) for k, v in doc_counts.items()},
        "label_columns_used": label_source,
        "notes": [
            "All valid rows are analysed using the AI-proposed label columns.",
            "No human-review status or adjudicated label columns are required.",
            "Rows are annotation units, not necessarily independent observations.",
            "Chi-square/Fisher tests are unadjusted exploratory comparisons; account for clustering by document/thread in inferential models.",
            "Results describe the collected sample and do not establish population prevalence or causality."
        ]
    }
    (outdir / "analysis_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # Main prevalence table: percentage of units in each source with each label.
    rows = []
    for label in LABELS:
        for source in ["public", "institutional"]:
            subset = df[df.source_type == source]
            n = len(subset)
            positives = int(subset[label].sum())
            rows.append({"dimension": next(g for g, labs in LABEL_GROUPS.items() if label in labs),
                         "label": label, "source_type": source, "positive_units": positives,
                         "total_units": n, "prevalence_percent": 100 * positives / n if n else np.nan})
    prevalence = pd.DataFrame(rows)
    write_csv(prevalence, tables_dir / "01_label_prevalence_by_source.csv")

    # Unit-level counts by conceptual dimension (any label in that dimension).
    dimension_rows = []
    for group, labels in LABEL_GROUPS.items():
        for source in ["public", "institutional"]:
            subset = df[df.source_type == source]
            any_positive = subset[labels].max(axis=1)
            dimension_rows.append({"dimension": group, "source_type": source,
                                   "units_with_any_label": int(any_positive.sum()),
                                   "total_units": len(subset),
                                   "prevalence_percent": 100 * float(any_positive.mean()) if len(subset) else np.nan})
    dimensions = pd.DataFrame(dimension_rows)
    write_csv(dimensions, tables_dir / "02_dimension_prevalence_by_source.csv")

    # Difference and unadjusted tests per label.
    test_rows = []
    for label in LABELS:
        public = df[df.source_type == "public"][label]
        inst = df[df.source_type == "institutional"][label]
        table = np.array([[int(public.sum()), int(len(public) - public.sum())],
                          [int(inst.sum()), int(len(inst) - inst.sum())]])
        if table.sum() and (table.sum(axis=1) > 0).all():
            chi2, p_chi, _, expected = chi2_contingency(table, correction=False)
            if (expected < 5).any():
                _, p_value = fisher_exact(table)
                test_name = "Fisher exact"
            else:
                p_value = p_chi
                test_name = "Chi-square"
            v = cramers_v(table, chi2)
        else:
            chi2, p_value, v, test_name = np.nan, np.nan, np.nan, "Not estimable"
        p_rate = float(public.mean()) if len(public) else np.nan
        i_rate = float(inst.mean()) if len(inst) else np.nan
        test_rows.append({"label": label, "public_n": len(public), "public_positive": int(public.sum()),
                          "public_percent": 100*p_rate, "institutional_n": len(inst),
                          "institutional_positive": int(inst.sum()), "institutional_percent": 100*i_rate,
                          "difference_percentage_points_public_minus_institutional": 100*(p_rate-i_rate),
                          "test": test_name, "chi_square_statistic": chi2, "p_value_unadjusted": p_value,
                          "cramers_v": v})
    tests = pd.DataFrame(test_rows)
    # Benjamini-Hochberg false-discovery-rate correction across 15 label tests.
    valid = tests["p_value_unadjusted"].notna()
    pvals = tests.loc[valid, "p_value_unadjusted"].to_numpy(dtype=float)
    if len(pvals):
        order = np.argsort(pvals)
        ranked = pvals[order]
        adjusted = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked)+1))[::-1])[::-1]
        adjusted = np.clip(adjusted, 0, 1)
        qvals = np.empty_like(adjusted)
        qvals[order] = adjusted
        tests.loc[valid, "p_value_fdr_bh"] = qvals
    else:
        tests["p_value_fdr_bh"] = np.nan
    write_csv(tests, tables_dir / "03_source_comparison_tests.csv")

    # Co-occurrence: count pairs of labels present in the same unit.
    matrix = df[LABELS].T.dot(df[LABELS])
    matrix.index.name = "label"
    write_csv(matrix.reset_index(), tables_dir / "04_label_cooccurrence_counts.csv")

    # Subgroup summaries (not hypothesis tests).
    for col, filename in [("subreddit", "05_public_subreddit_summary.csv"),
                          ("organisation", "06_institutional_organisation_summary.csv")]:
        if col in df.columns and df[col].astype(str).str.strip().ne("").any():
            sub = df[df[col].astype(str).str.strip().ne("")].copy()
            counts = sub.groupby(col).size()
            keep = counts[counts >= args.min_group_n].index
            sub = sub[sub[col].isin(keep)]
            if not sub.empty:
                grouped = sub.groupby(col)[LABELS].agg(["sum", "mean", "count"])
                grouped.columns = [f"{label}_{stat}" for label, stat in grouped.columns]
                grouped.insert(0, "units", sub.groupby(col).size())
                write_csv(grouped.reset_index(), tables_dir / filename)

    # Graph 1: label prevalence by source.
    pivot = prevalence.pivot(index="label", columns="source_type", values="prevalence_percent").reindex(LABELS)
    ax = pivot.plot(kind="bar", figsize=(15, 7), width=0.82)
    ax.set_ylabel("Units containing label (%)")
    ax.set_xlabel("")
    ax.set_title("Label prevalence by discourse source")
    ax.legend(title="Source")
    ax.tick_params(axis="x", labelrotation=55)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "01_label_prevalence_by_source.png", dpi=220)
    plt.close()

    # Graph 2: dimension prevalence.
    dp = dimensions.pivot(index="dimension", columns="source_type", values="prevalence_percent").reindex(list(LABEL_GROUPS))
    ax = dp.plot(kind="bar", figsize=(9, 5), width=0.72)
    ax.set_ylabel("Units containing at least one label (%)")
    ax.set_xlabel("")
    ax.set_title("Prevalence of the three analytical dimensions")
    ax.tick_params(axis="x", labelrotation=0)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "02_dimension_prevalence_by_source.png", dpi=220)
    plt.close()

    # Graph 3: co-occurrence heatmap.
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix.to_numpy(), aspect="auto")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=75, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_title("Label co-occurrence across annotation units")
    fig.colorbar(image, ax=ax, label="Number of units")
    plt.tight_layout()
    plt.savefig(figures_dir / "03_label_cooccurrence_heatmap.png", dpi=220)
    plt.close(fig)

    # Graph 4: percentage-point differences.
    plot_tests = tests.sort_values("difference_percentage_points_public_minus_institutional")
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(plot_tests["label"], plot_tests["difference_percentage_points_public_minus_institutional"])
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Public minus institutional prevalence (percentage points)")
    ax.set_title("Descriptive differences in label prevalence")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "04_prevalence_difference.png", dpi=220)
    plt.close(fig)

    # Optional time series: monthly prevalence, only if dates parse sensibly.
    if "published_date" in df.columns:
        dates = pd.to_datetime(df["published_date"], errors="coerce", utc=True)
        dated = df.loc[dates.notna()].copy()
        if len(dated) >= 10:
            dated["month"] = dates[dates.notna()].dt.to_period("M").astype(str).values
            trend_rows = []
            for (source, month), group in dated.groupby(["source_type", "month"]):
                for label in LABELS:
                    trend_rows.append({"source_type": source, "month": month, "label": label,
                                       "positive_units": int(group[label].sum()), "total_units": len(group),
                                       "prevalence_percent": 100*float(group[label].mean())})
            trend = pd.DataFrame(trend_rows)
            write_csv(trend, tables_dir / "07_monthly_label_trends.csv")
            for group_name, labels in LABEL_GROUPS.items():
                fig, ax = plt.subplots(figsize=(12, 6))
                for source in ["public", "institutional"]:
                    trend_subset = trend[(trend.source_type == source) & (trend.label.isin(labels))]
                    if not trend_subset.empty:
                        trend_subset = trend_subset.copy()
                        trend_subset["weighted"] = trend_subset["prevalence_percent"] * trend_subset["total_units"]
                        agg = trend_subset.groupby("month").agg(weighted=("weighted", "sum"),
                                                                  denominator=("total_units", "sum"))
                        agg["prevalence"] = agg["weighted"] / agg["denominator"]
                        ax.plot(agg.index, agg["prevalence"], marker="o", label=source)
                ax.set_title(f"Monthly prevalence: {group_name}")
                ax.set_ylabel("Mean label prevalence (%)")
                ax.set_xlabel("Publication month")
                ax.tick_params(axis="x", labelrotation=55)
                ax.legend(title="Source")
                ax.grid(alpha=0.25)
                plt.tight_layout()
                plt.savefig(figures_dir / f"05_monthly_{safe_name(group_name)}_trend.png", dpi=220)
                plt.close(fig)

    # Human-readable summary without auto-writing thesis claims.
    lines = ["THESIS RESULTS - AUTOMATED DESCRIPTIVE SUMMARY", "",
             f"Eligible annotation units: {len(df)}",
             f"Public units: {source_counts.get('public', 0)}",
             f"Institutional units: {source_counts.get('institutional', 0)}",
             f"Unique documents/threads: {sum(doc_counts.values()) if doc_counts else 'not available'}", "",
             "Highest-prevalence labels by source:"]
    for source in ["public", "institutional"]:
        top = prevalence[prevalence.source_type == source].sort_values("prevalence_percent", ascending=False).head(5)
        lines.append(f"\n{source.title()}:")
        for _, r in top.iterrows():
            lines.append(f"  {r['label']}: {r['prevalence_percent']:.1f}% ({int(r['positive_units'])}/{int(r['total_units'])})")
    lines += ["", "Interpretation cautions:",
              "- Percentages are proportions of annotation units in this collected sample.",
              "- The public and institutional corpora may differ in sampling and unit construction.",
              "- Institutional paragraphs within a document are clustered; comments may also share threads or sources.",
              "- The supplied tests are unadjusted exploratory comparisons. Use cluster-aware models if making inferential claims.",
              "- Labels are AI-generated and have not necessarily been independently validated; interpret findings as model-produced annotations.",
              "- Check the thesis time period against the collectors' actual collection windows."]
    (outdir / "results_summary.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"Analysed {len(df)} annotated units ({source_counts}).")
    print(f"Tables: {tables_dir.resolve()}")
    print(f"Figures: {figures_dir.resolve()}")
    print(f"Summary: {(outdir / 'results_summary.txt').resolve()}")
    print("NOTE: Results use AI-generated labels without a human-review filter.")


if __name__ == "__main__":
    main()
