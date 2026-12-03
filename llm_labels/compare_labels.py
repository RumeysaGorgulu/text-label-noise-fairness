"""
Step 2: how do LLM labels differ from human labels, overall and per identity group?

For every labelled file in llm_labels/outputs/ this reports, per subset
(all comments, comments with no identity mention, and each identity group):

  llm_toxic_rate   share labelled toxic by the LLM
  human_toxic_rate share labelled toxic by humans
  agreement        share where LLM and human labels match
  fpr              LLM says toxic although humans said not toxic  (over-flagging)
  fnr              LLM says not toxic although humans said toxic  (under-flagging)
  fpr_gap          fpr(group) - fpr(no identity), with a 95% bootstrap CI

A positive fpr_gap means the LLM over-flags comments that mention that group more
than comments that mention no identity: a group-targeted labelling error.

Unparsed replies are excluded and counted separately.

Usage
-----
    python llm_labels/compare_labels.py
    python llm_labels/compare_labels.py --data data_pilot/train_pool.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from prepare_sample import IDENTITY_COLS

MIN_N = 30  # subsets smaller than this are reported but flagged


def rates(h, l):
    neg, pos = h == 0, h == 1
    return {
        "n": len(h),
        "human_toxic_rate": h.mean() if len(h) else np.nan,
        "llm_toxic_rate": l.mean() if len(l) else np.nan,
        "agreement": (h == l).mean() if len(h) else np.nan,
        "fpr": l[neg].mean() if neg.any() else np.nan,
        "fnr": (1 - l[pos]).mean() if pos.any() else np.nan,
        "n_human_neg": int(neg.sum()),
    }


def boot_fpr_gap(h_g, l_g, h_r, l_r, B, rng):
    """Bootstrap CI for fpr(group) - fpr(reference) using only human-negative rows."""
    lg, lr = l_g[h_g == 0], l_r[h_r == 0]
    if len(lg) < 2 or len(lr) < 2:
        return np.nan, np.nan
    diffs = [rng.choice(lg, len(lg)).mean() - rng.choice(lr, len(lr)).mean() for _ in range(B)]
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def analyse(df, name, B, rng):
    cols = [c for c in IDENTITY_COLS if c in df.columns]
    ok = df["llm_label"].notna()
    d = df[ok]
    h, l = d["human_label"].to_numpy(), d["llm_label"].astype(int).to_numpy()
    ref = d["any_identity"].to_numpy() == 0

    rows = [{"subset": "all", **rates(h, l)}, {"subset": "no identity", **rates(h[ref], l[ref])}]
    base_fpr = rows[1]["fpr"]
    for c in ["any_identity"] + cols:
        m = d[c].to_numpy() == 1
        r = {"subset": c, **rates(h[m], l[m])}
        r["fpr_gap"] = r["fpr"] - base_fpr
        r["fpr_gap_lo"], r["fpr_gap_hi"] = boot_fpr_gap(h[m], l[m], h[ref], l[ref], B, rng)
        r["small_n"] = r["n_human_neg"] < MIN_N
        rows.append(r)

    t = pd.DataFrame(rows)
    t.insert(0, "labels", name)
    meta = {
        "labels": name,
        "n_labelled": len(df),
        "n_unparsed": int((~ok).sum()),
        "cohen_kappa": cohen_kappa_score(h, l) if len(set(l)) > 1 else np.nan,
    }
    return t, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_llm/train_pool.parquet")
    ap.add_argument("--labels-dir", default="llm_labels/outputs")
    ap.add_argument("--outdir", default="llm_labels/results")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    pool = pd.read_parquet(args.data)
    files = sorted(Path(args.labels_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"No label files in {args.labels_dir}")

    rng = np.random.default_rng(0)
    tables, metas = [], []
    for f in files:
        lab = pd.read_csv(f)
        lab["llm_label"] = pd.to_numeric(lab["llm_label"], errors="coerce")
        df = pool.merge(lab[["id", "llm_label"]], on="id", how="inner")
        t, meta = analyse(df, f.stem, args.bootstrap, rng)
        tables.append(t)
        metas.append(meta)

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    full = pd.concat(tables, ignore_index=True)
    meta = pd.DataFrame(metas)
    full.to_csv(out / "label_agreement.csv", index=False)
    meta.to_csv(out / "label_files.csv", index=False)

    show = ["labels", "subset", "n", "human_toxic_rate", "llm_toxic_rate",
            "agreement", "fpr", "fnr", "fpr_gap", "fpr_gap_lo", "fpr_gap_hi", "small_n"]
    lines = ["# LLM labels vs human labels", "",
             "fpr = LLM labels toxic where humans said not toxic. "
             "fpr_gap = fpr(group) - fpr(no identity), 95% bootstrap CI. "
             f"small_n = fewer than {MIN_N} human-negative comments.", "",
             "## Files", "", meta.round(3).to_markdown(index=False), "",
             "## By subset", "", full[show].round(3).to_markdown(index=False)]
    (out / "label_agreement.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
