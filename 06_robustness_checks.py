#!/usr/bin/env python3
"""Robustness checks for the cross-discourse analysis thesis.

Supplements 05_thesis_results.py. Reads annotation/annotations.csv and writes
results/robustness/robustness.json containing:
  * corpus composition and unit-length statistics
  * label prevalence and exploratory tests on (a) all units and
    (b) length-matched units (35-225 words, the range applied to Reddit comments)
  * logistic regressions of each outcome on source, controlling for log unit
    length, with standard errors clustered on document_id
  * a document-level cluster bootstrap of dimension-level differences
  * prevalence by institutional category and by Reddit community cluster

Labels are AI-generated and unvalidated; results describe the collected sample.
Requires: pandas, numpy, scipy, statsmodels.
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
GROUPS = {
    "A": ["anthro_cognitive", "anthro_emotional", "anthro_intentional", "anthro_social"],
    "G": ["agency_human_directed", "agency_delegated", "agency_collaborative", "agency_autonomous", "agency_distributed"],
    "R": ["responsibility_human", "responsibility_institutional", "responsibility_corporate", "responsibility_ai", "responsibility_shared", "responsibility_unspecified"],
}
LABELS = [l for g in GROUPS.values() for l in g]
CLUSTERS = {
    "Companion and role-play": ["KindroidAI", "replika", "CharacterAI", "SillyTavernAI"],
    "Assistant products": ["ChatGPT", "OpenAI", "ClaudeAI", "GeminiAI", "DeepSeek"],
    "Developer and technical": ["LocalLLaMA", "LocalLLM", "LLMDevs", "MachineLearning", "AI_Agents"],
    "Safety, futures and general": ["ControlProblem", "aisafety", "AIethics", "singularity", "artificial", "ArtificialInteligence"],
    "Creative": ["StableDiffusion", "Midjourney", "aiArt", "WritingWithAI"],
}
MIN_W, MAX_W = 35, 225


def bh(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)[::-1]; q = np.empty(n); m = 1.0
    for i, idx in enumerate(order):
        m = min(m, p[idx] * n / (n - i)); q[idx] = m
    return q


def tests(df, cols):
    rows = []
    for l in cols:
        t = pd.crosstab(df.source_type, df[l]).reindex(index=["public", "institutional"], columns=[0, 1], fill_value=0).values
        chi, p, _, exp = chi2_contingency(t, correction=False)
        test = "chi2"
        if exp.min() < 5:
            p = fisher_exact(t)[1]; test = "fisher"
        a, b = t[0, 1] / t[0].sum(), t[1, 1] / t[1].sum()
        rows.append(dict(label=l, pub_n=int(t[0, 1]), pub_pct=a * 100, inst_n=int(t[1, 1]), inst_pct=b * 100,
                         ratio=(a / b if b else None), chi2=float(chi), p=float(p),
                         v=float(np.sqrt(chi / t.sum())), test=test))
    q = bh([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = float(qq)
    return rows


def logits(df, outcomes):
    out = []
    groups = pd.factorize(df.document_id)[0]
    for y in outcomes:
        r = smf.logit(f"{y} ~ pub + lwc", df).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
        ci = r.conf_int().loc["pub"]
        out.append(dict(outcome=y, or_=float(np.exp(r.params.pub)), lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])),
                        p=float(r.pvalues.pub), or_len=float(np.exp(r.params.lwc))))
    return out


def bootstrap(df, reps=4000, seed=1):
    rng = np.random.default_rng(seed)
    inst, pub = df[df.source_type == "institutional"], df[df.source_type == "public"]
    out = {}
    for c in ["A", "G", "R"]:
        g = inst.groupby("document_id")[c].agg(["sum", "count"])
        s, n = g["sum"].values, g["count"].values
        diffs = []
        for _ in range(reps):
            i = rng.integers(0, len(s), len(s))
            pi = s[i].sum() / n[i].sum()
            pp = rng.binomial(len(pub), pub[c].mean()) / len(pub)
            diffs.append(pp - pi)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out[c] = dict(diff=float(pub[c].mean() - inst[c].mean()) * 100, lo=float(lo) * 100, hi=float(hi) * 100, docs=int(len(s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="annotation/annotations.csv")
    ap.add_argument("--output-dir", default="results/robustness")
    a = ap.parse_args()
    d = pd.read_csv(a.input, low_memory=False)
    d["wc"] = d.text.astype(str).str.split().str.len()
    d["lwc"] = np.log(d.wc)
    d["pub"] = (d.source_type == "public").astype(int)
    for k, v in GROUPS.items():
        d[k] = d[v].max(axis=1)
    d["Rnamed"] = d[["responsibility_human", "responsibility_institutional", "responsibility_corporate"]].max(axis=1)
    d["grp"] = d.source_category.fillna("public")
    m = d[(d.wc >= MIN_W) & (d.wc <= MAX_W)].copy()
    dims = ["A", "G", "R"]
    res = {}
    comp = []
    for g, x in d.groupby("grp"):
        comp.append(dict(group=g, units=int(len(x)), docs=int(x.document_id.nunique()), words=int(x.wc.sum()),
                         median=float(x.wc.median()), matched=int(((x.wc >= MIN_W) & (x.wc <= MAX_W)).sum())))
    res["composition"] = comp
    inst = d[d.pub == 0]
    res["inst_median_words"] = float(inst.wc.median())
    res["inst_share_below_min"] = float((inst.wc < MIN_W).mean())
    res["no_label_share"] = {k: float((x[LABELS].max(axis=1) == 0).mean()) for k, x in d.groupby("source_type")}
    res["full_tests"] = tests(d, LABELS); res["full_dims"] = tests(d, dims)
    res["matched_tests"] = tests(m, LABELS); res["matched_dims"] = tests(m, dims)
    outcomes = dims + ["Rnamed", "anthro_cognitive", "anthro_social", "agency_delegated", "agency_autonomous",
                       "responsibility_human", "responsibility_corporate", "responsibility_unspecified"]
    res["logit_full"] = logits(d, outcomes); res["logit_matched"] = logits(m, outcomes)
    res["bootstrap_full"] = bootstrap(d); res["bootstrap_matched"] = bootstrap(m)
    res["category_matched"] = {g: {**{c: float(x[c].mean() * 100) for c in dims + LABELS}, "n": int(len(x))} for g, x in m.groupby("grp")}
    res["category_full"] = {g: {**{c: float(x[c].mean() * 100) for c in dims + LABELS}, "n": int(len(x))} for g, x in d.groupby("grp")}
    inv = {s: k for k, v in CLUSTERS.items() for s in v}
    p = d[d.pub == 1].copy(); p["cl"] = p.subreddit.map(inv)
    res["clusters"] = {g: {**{c: float(x[c].mean() * 100) for c in dims + LABELS}, "n": int(len(x))} for g, x in p.groupby("cl")}
    res["subreddits"] = {g: {**{c: float(x[c].mean() * 100) for c in dims}, "n": int(len(x))} for g, x in p.groupby("subreddit")}
    res["organisations"] = {g: {**{c: float(x[c].mean() * 100) for c in dims}, "n": int(len(x)), "docs": int(x.document_id.nunique())} for g, x in inst.groupby("organisation")}
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(res, indent=2))
    print(f"Wrote {out / 'robustness.json'}")


if __name__ == "__main__":
    main()
