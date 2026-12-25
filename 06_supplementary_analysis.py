#!/usr/bin/env python3
"""Supplementary sensitivity analyses for the thesis (run from the repository root).

1. Three-way prevalence: public / AI companies / public-sector institutions.
2. Cluster bootstrap (threads for Reddit, documents for institutions) of the
   public-minus-institutional difference in prevalence, 2,000 resamples.
3. Length-matched comparison restricted to units of 100-225 words.
4. Label rate per 1,000 words.
Outputs: results/supplementary/*.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out = root / "results" / "supplementary"; out.mkdir(parents=True, exist_ok=True)
a = pd.read_csv(root/"annotation/annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
m = pd.read_csv(root/"processed_data/master_corpus.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
L = [c for c in a.columns if c.startswith(("anthro_", "agency_", "responsibility_")) and not c.endswith("rationale")]
a[L] = a[L].astype(int)
a = a.merge(m[["unit_id", "word_count"]], on="unit_id"); a["word_count"] = a.word_count.astype(int)
thread = a.url.str.extract(r"comments/([a-z0-9]+)/")[0]
a["cluster"] = np.where((a.source_type == "public") & thread.notna(), thread, a.document_id)
a["group3"] = np.where(a.source_type == "public", "public",
               np.where(a.source_category == "ai_companies", "ai_companies", "public_sector"))
D = {"anthropomorphism_any": [c for c in L if c.startswith("anthro")],
     "agency_any": [c for c in L if c.startswith("agency")],
     "responsibility_any": [c for c in L if c.startswith("resp")]}
for k, v in D.items(): a[k] = a[v].max(axis=1)
V = L + list(D)

# 1. three-way
t = a.groupby("group3")[V].mean().T * 100
t.loc["units"] = a.groupby("group3").size(); t.loc["clusters"] = a.groupby("group3").cluster.nunique()
t.round(2).to_csv(out/"three_way_prevalence.csv")

# 2. cluster bootstrap
rng = np.random.default_rng(20261225)
def agg(df):
    g = df.groupby("cluster"); return g[V].sum().to_numpy(), g.size().to_numpy()
ps, pn = agg(a[a.source_type == "public"]); is_, in_ = agg(a[a.source_type == "institutional"])
B = 2000; diffs = np.empty((B, len(V)))
for b in range(B):
    i = rng.integers(0, len(pn), len(pn)); j = rng.integers(0, len(in_), len(in_))
    diffs[b] = 100 * (ps[i].sum(0) / pn[i].sum() - is_[j].sum(0) / in_[j].sum())
obs = 100 * (ps.sum(0) / pn.sum() - is_.sum(0) / in_.sum())
boot = pd.DataFrame({"label": V, "diff_pp_public_minus_inst": obs,
                     "ci95_low": np.percentile(diffs, 2.5, 0), "ci95_high": np.percentile(diffs, 97.5, 0)})
boot["ci_excludes_zero"] = (boot.ci95_low > 0) | (boot.ci95_high < 0)
boot.round(2).to_csv(out/"cluster_bootstrap_differences.csv", index=False)

# 3. length-matched
lm = a[(a.word_count >= 100) & (a.word_count <= 225)]
t2 = lm.groupby("source_type")[V].mean().T * 100; t2.loc["units"] = lm.groupby("source_type").size()
t2.round(2).to_csv(out/"length_matched_100_225.csv")

# 4. per 1,000 words
t3 = (a.groupby("source_type")[V].sum().T / a.groupby("source_type").word_count.sum() * 1000)
t3.round(3).to_csv(out/"labels_per_1000_words.csv")
for n, x in [("THREE-WAY", t), ("BOOTSTRAP", boot), ("LENGTH-MATCHED", t2), ("PER 1000 WORDS", t3)]:
    print("==", n); print(x.round(2).to_string())
