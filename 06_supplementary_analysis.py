#!/usr/bin/env python3
"""Supplementary sensitivity analyses for the thesis (run from the repository root).

1. Three-way prevalence: public / AI companies / public-sector institutions.
2. Cluster bootstrap (threads for Reddit, documents for institutions) of the
   public-minus-institutional difference in prevalence, 2,000 resamples.
3. Length-matched comparison restricted to units of 100-225 words.
4. Label rate per 1,000 words.
5. Three-way cluster bootstrap (AI companies / public-sector bodies / public),
   on all units and on the 100-225 word subset; two-way bootstrap on that subset.
6. Annotator confidence and review flags by group and by label.
7. Leave-one-organisation-out and leave-two-documents-out prevalence.
8. Conditional rates (co-occurrence) and prevalence by comment length.
9. Evidence-quotation check: is each quotation verbatim in its target unit?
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
t.round(4).to_csv(out/"three_way_prevalence.csv")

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
boot.round(4).to_csv(out/"cluster_bootstrap_differences.csv", index=False)

# 3. length-matched
lm = a[(a.word_count >= 100) & (a.word_count <= 225)]
t2 = lm.groupby("source_type")[V].mean().T * 100; t2.loc["units"] = lm.groupby("source_type").size()
t2.round(4).to_csv(out/"length_matched_100_225.csv")

# 4. per 1,000 words
t3 = (a.groupby("source_type")[V].sum().T / a.groupby("source_type").word_count.sum() * 1000)
t3.round(3).to_csv(out/"labels_per_1000_words.csv")
# 5. three-way and length-matched cluster bootstraps (separate random stream, so
#    the intervals in section 2 are unchanged from the first version of this script)
rng2 = np.random.default_rng(20261226)
def boot2(d1, d2, B=2000):
    s1, n1 = agg(d1); s2, n2 = agg(d2); dd = np.empty((B, len(V)))
    for b in range(B):
        x = rng2.integers(0, len(n1), len(n1)); y = rng2.integers(0, len(n2), len(n2))
        dd[b] = 100 * (s1[x].sum(0) / n1[x].sum() - s2[y].sum(0) / n2[y].sum())
    r = pd.DataFrame({"label": V, "diff_pp": 100 * (s1.sum(0) / n1.sum() - s2.sum(0) / n2.sum()),
                      "ci95_low": np.percentile(dd, 2.5, 0), "ci95_high": np.percentile(dd, 97.5, 0)})
    r["ci_excludes_zero"] = (r.ci95_low > 0) | (r.ci95_high < 0)
    r["clusters_1"] = len(n1); r["clusters_2"] = len(n2); return r
g = lambda d, k: d[d.group3 == k]
pairs = [("company_minus_public", g(a, "ai_companies"), g(a, "public")),
         ("publicsector_minus_public", g(a, "public_sector"), g(a, "public")),
         ("company_minus_publicsector", g(a, "ai_companies"), g(a, "public_sector")),
         ("matched_institutional_minus_public", lm[lm.source_type == "institutional"], lm[lm.source_type == "public"]),
         ("matched_company_minus_public", g(lm, "ai_companies"), g(lm, "public")),
         ("matched_publicsector_minus_public", g(lm, "public_sector"), g(lm, "public")),
         ("matched_company_minus_publicsector", g(lm, "ai_companies"), g(lm, "public_sector"))]
b3 = pd.concat([boot2(x, y).assign(contrast=k) for k, x, y in pairs])
b3.round(4).to_csv(out/"three_way_and_matched_bootstrap.csv", index=False)
t2b = lm.groupby("group3")[V].mean().T * 100; t2b.loc["units"] = lm.groupby("group3").size()
t2b.round(4).to_csv(out/"length_matched_three_way.csv")

# 6. annotator confidence and review flags
a["labelled"] = a[L].max(axis=1); a["review"] = a.needs_human_review.astype(int)
c1 = a.groupby(["group3", "labelled"]).agg(units=("review", "size"), high_conf_pct=("confidence", lambda s: 100 * (s == "high").mean()),
                                           flagged_pct=("review", lambda s: 100 * s.mean())).round(1)
c1.to_csv(out/"confidence_by_group.csv")
c2 = pd.DataFrame({l: {"positive_units": int(a[l].sum()), "high_conf_pct": 100 * (a[a[l] == 1].confidence == "high").mean(),
                       "flagged_pct": 100 * a[a[l] == 1].review.mean()} for l in L}).T.round(1)
c2.to_csv(out/"confidence_by_label.csv")
hc = a[a.confidence == "high"]; t6 = hc.groupby("group3")[V].mean().T * 100; t6.loc["units"] = hc.groupby("group3").size()
t6.round(2).to_csv(out/"high_confidence_only_prevalence.csv")

# 7. leave-one-out
rows = {}
inst = a[a.source_type == "institutional"]
for o in sorted(inst.organisation.unique()):
    d = inst[(inst.group3 == inst[inst.organisation == o].group3.iloc[0]) & (inst.organisation != o)]
    rows["drop " + o] = (d[V].mean() * 100).round(1).to_dict() | {"units": len(d)}
top2 = a[a.group3 == "ai_companies"].groupby("document_id").size().nlargest(2).index
d = a[(a.group3 == "ai_companies") & ~a.document_id.isin(top2)]
rows["drop two largest company documents"] = (d[V].mean() * 100).round(1).to_dict() | {"units": len(d)}
pd.DataFrame(rows).T.to_csv(out/"leave_one_out.csv")
org = inst.groupby("organisation"); pd.concat([org.size().rename("units"), org[V].sum()], axis=1).to_csv(out/"organisation_counts.csv")

# 8. conditional rates and length gradient
cond = {}
for k, d in [("public", g(a, "public")), ("ai_companies", g(a, "ai_companies")), ("public_sector", g(a, "public_sector")),
             ("institutional", inst), ("public_100_225", g(lm, "public"))]:
    au = d[d.agency_autonomous == 1]; na = d[d.agency_autonomous == 0]; r = d[d.responsibility_any == 1]
    cond[k] = {"autonomous_units": len(au), "pct_autonomous_also_human_directed": 100 * au.agency_human_directed.mean(),
               "pct_resp_among_autonomous": 100 * au.responsibility_any.mean(), "pct_resp_among_not_autonomous": 100 * na.responsibility_any.mean(),
               "agency_to_responsibility_ratio": d.agency_any.sum() / d.responsibility_any.sum(), "resp_units": len(r),
               **{"resp_share_" + c.split("_", 1)[1]: 100 * r[c].mean() for c in L if c.startswith("resp")}}
pd.DataFrame(cond).round(1).to_csv(out/"conditional_rates.csv")
pub = g(a, "public").copy(); pub["length_band"] = pd.cut(pub.word_count, [34, 50, 75, 100, 150, 225])
lg = pub.groupby("length_band", observed=True)[V].mean() * 100; lg["units"] = pub.groupby("length_band", observed=True).size()
lg.round(1).to_csv(out/"public_prevalence_by_length.csv")

# 9. evidence quotations
import json, re
nz = lambda t: re.sub(r"\s+", " ", re.sub(r"[‘’']", "'", re.sub(r'[“”"]', '"', str(t)))).strip().lower()
tot = miss = 0
for txt, evj in zip(a.text, a.evidence_json):
    for e in json.loads(evj or "[]"):
        tot += 1; miss += nz(e.get("quote", "")) not in nz(txt)
pd.DataFrame([{"evidence_quotations": tot, "not_verbatim_in_target_unit": miss}]).to_csv(out/"evidence_check.csv", index=False)
print("== THREE-WAY BOOTSTRAP"); print(b3.round(1).to_string())
print("== CONFIDENCE"); print(c1.to_string()); print(c2.to_string())
print("== LEAVE-ONE-OUT"); print(pd.DataFrame(rows).T[["anthro_cognitive","anthro_intentional","agency_autonomous","agency_distributed","responsibility_any","units"]].to_string())
print("== CONDITIONAL"); print(pd.DataFrame(cond).round(1).to_string()); print(lg.round(1).to_string()); print(tot, miss)
for n, x in [("THREE-WAY", t), ("BOOTSTRAP", boot), ("LENGTH-MATCHED", t2), ("PER 1000 WORDS", t3)]:
    print("==", n); print(x.round(2).to_string())
