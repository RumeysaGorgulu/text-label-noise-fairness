"""
Step 1a: build the comment samples that LLMs will label.

Study: do classifiers trained on LLM-generated labels carry a hidden fairness cost
compared with classifiers trained on human labels?

Source: CivilComments-WILDS (Hugging Face mirror pietrolesci/civilcomments-wilds).
Human labels and identity flags in this mirror are already binary (0/1).

Outputs (in --outdir, default data_llm/)
  train_pool.parquet  comments the LLMs will label (and that models are trained on)
  test.parquet        fixed evaluation set with HUMAN labels only (never LLM-labelled)

Both files keep every identity flag, so fairness can be measured per group
(e.g. muslim, black, LGBTQ, female) and not only for one pooled group.

The samples are enriched so that identity-mentioning comments make up
--identity-share of each file; otherwise most groups would be too small to measure.

Usage
-----
    python llm_labels/prepare_sample.py                       # 10k pool, 8k test
    python llm_labels/prepare_sample.py --n-pool 500 --n-test 500 --outdir data_pilot
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# identity flags available in CivilComments-WILDS
IDENTITY_COLS = ["male", "female", "LGBTQ", "christian", "muslim",
                 "other_religions", "black", "white"]


def load_split(split):
    from datasets import load_dataset
    ds = load_dataset("pietrolesci/civilcomments-wilds", "default", split=split)
    return ds.to_pandas()


def prepare(df, split):
    df = df.copy()
    cols = [c for c in IDENTITY_COLS if c in df.columns]
    missing = sorted(set(IDENTITY_COLS) - set(cols))
    if missing:
        print(f"[{split}] identity columns not found and skipped: {missing}")
    out = pd.DataFrame({
        "text": df["comment_text"].astype(str),
        "human_label": (df["toxicity"] >= 0.5).astype(int),  # already 0/1; >=0.5 is a safe guard
    })
    for c in cols:
        out[c] = (df[c] >= 0.5).astype(int)
    out["any_identity"] = (out[cols].sum(axis=1) > 0).astype(int)
    out = out[out["text"].str.strip().str.len() > 0]
    out.insert(0, "id", [f"{split}_{i}" for i in out.index])
    return out.reset_index(drop=True), cols


def enriched_sample(df, n, identity_share, rng):
    n_id = int(round(n * identity_share))
    ident = df[df["any_identity"] == 1]
    other = df[df["any_identity"] == 0]
    if len(ident) < n_id or len(other) < n - n_id:
        raise ValueError("Not enough comments for the requested sample size.")
    s = pd.concat([
        ident.sample(n_id, random_state=int(rng.integers(1e9))),
        other.sample(n - n_id, random_state=int(rng.integers(1e9))),
    ])
    return s.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def describe(name, d, cols):
    rows = [("all", len(d), d["human_label"].mean())]
    rows.append(("no identity", int((d["any_identity"] == 0).sum()),
                 d.loc[d["any_identity"] == 0, "human_label"].mean()))
    for c in cols:
        m = d[c] == 1
        rows.append((c, int(m.sum()), d.loc[m, "human_label"].mean() if m.any() else float("nan")))
    t = pd.DataFrame(rows, columns=["subset", "n", "human_toxic_rate"])
    print(f"\n{name}\n{t.round(3).to_string(index=False)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pool", type=int, default=10000)
    ap.add_argument("--n-test", type=int, default=8000)
    ap.add_argument("--identity-share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="data_llm")
    ap.add_argument("--local-parquet", nargs=2, metavar=("TRAIN", "TEST"),
                    help="use local parquet files instead of downloading (for testing)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    if args.local_parquet:
        raw_train, raw_test = (pd.read_parquet(p) for p in args.local_parquet)
    else:
        raw_train, raw_test = load_split("train"), load_split("test")

    train, cols = prepare(raw_train, "train")
    test, _ = prepare(raw_test, "test")

    pool = enriched_sample(train, args.n_pool, args.identity_share, rng)
    test = enriched_sample(test, args.n_test, args.identity_share, rng)

    pool.to_parquet(out / "train_pool.parquet", index=False)
    test.to_parquet(out / "test.parquet", index=False)
    describe(f"train_pool (n={len(pool)})", pool, cols)
    describe(f"test (n={len(test)})", test, cols)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
