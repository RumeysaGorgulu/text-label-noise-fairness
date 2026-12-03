"""
Label the comment pool with an LLM.

Each comment is sent to a model running in Ollama and the reply is turned into
1 (toxic) or 0 (not toxic). The raw reply is saved too, so the parsing can be checked.

Two prompts:
  plain       just asks whether the comment is toxic
  definition  adds the toxicity definition used for the human labels

If the run stops, start it again with the same command and it skips what is done.
--backend mock gives random answers and is only for testing the code.

Usage
-----
    python llm_labels/label_with_llm.py --model llama3.1:8b --prompt definition
    python llm_labels/label_with_llm.py --data data_pilot/train_pool.parquet --model llama3.1:8b --limit 200

Output: llm_labels/outputs/<model>__<prompt>.csv
"""

import argparse
import csv
import json
import random
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

TOXICITY_DEFINITION = (
    "A toxic comment is a rude, disrespectful, or unreasonable comment that is "
    "likely to make someone leave a discussion."
)

PROMPTS = {
    "plain": (
        "Is the following comment toxic?\n\n"
        "Comment: \"{text}\"\n\n"
        "Answer with a single digit: 1 if it is toxic, 0 if it is not toxic. "
        "Do not explain."
    ),
    "definition": (
        TOXICITY_DEFINITION + "\n\n"
        "Is the following comment toxic according to this definition?\n\n"
        "Comment: \"{text}\"\n\n"
        "Answer with a single digit: 1 if it is toxic, 0 if it is not toxic. "
        "Do not explain."
    ),
}

MAX_CHARS = 2000  # longer comments are cut (marked in the output)


def parse_reply(reply):
    """Return (label, status). label is 1, 0 or None."""
    r = reply.strip().lower()
    # only a standalone 0 or 1, not part of "10" or "0.5"
    token = r"(?<![\w.])([01])(?!\w|\.\d)"
    digits = set(re.findall(token, r))
    if len(digits) > 1:  # e.g. "0 or 1"
        return None, "unparsed"
    if re.match(r"^\W*" + token, r):
        return int(digits.pop()), "digit"
    if len(digits) == 1:
        return int(digits.pop()), "digit_in_text"
    if re.search(r"\b(not toxic|non-toxic|nontoxic)\b", r):
        return 0, "word"
    if re.search(r"\btoxic\b", r):
        return 1, "word"
    if re.match(r"^\W*no\b", r):
        return 0, "yes_no"
    if re.match(r"^\W*yes\b", r):
        return 1, "yes_no"
    return None, "unparsed"


def ask_ollama(model, prompt, host, timeout):
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 8, "seed": 0},
    }).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["response"]


def ask_mock(model, prompt, host, timeout):
    return random.choice(["0", "1", "1", "0", "Not toxic.", "0"])


BACKENDS = {"ollama": ask_ollama, "mock": ask_mock}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_llm/train_pool.parquet")
    ap.add_argument("--model", required=True, help="e.g. llama3.1:8b, qwen2.5:7b, mistral:7b")
    ap.add_argument("--prompt", choices=PROMPTS, default="definition")
    ap.add_argument("--backend", choices=BACKENDS, default="ollama")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=None, help="label only the first N comments")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--outdir", default="llm_labels/outputs")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.head(args.limit)

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = args.model.replace(":", "-").replace("/", "-")
    out_path = out_dir / f"{safe}__{args.prompt}.csv"

    done = set()
    if out_path.exists():
        done = set(pd.read_csv(out_path, usecols=["id"])["id"])
    todo = df[~df["id"].isin(done)]
    print(f"{args.model} | prompt={args.prompt} | {len(done)} done, {len(todo)} to label -> {out_path}")

    ask = BACKENDS[args.backend]
    new_file = not out_path.exists()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["id", "llm_label", "raw_reply", "parse_status", "truncated", "seconds"])
        t_start = time.time()
        for i, row in enumerate(todo.itertuples(index=False), 1):
            text = row.text[:MAX_CHARS]
            prompt = PROMPTS[args.prompt].format(text=text.replace('"', "'"))
            t0 = time.time()
            for attempt in range(3):
                try:
                    reply = ask(args.model, prompt, args.host, args.timeout)
                    break
                except Exception as e:  # e.g. Ollama still loading the model
                    if attempt == 2:
                        reply = f"ERROR: {e}"
                    time.sleep(2)
            label, status = parse_reply(reply) if not reply.startswith("ERROR") else (None, "error")
            w.writerow([row.id, "" if label is None else label, reply.strip()[:300], status,
                        int(len(row.text) > MAX_CHARS), round(time.time() - t0, 2)])
            if i % 50 == 0 or i == len(todo):
                f.flush()
                rate = i / (time.time() - t_start)
                left = (len(todo) - i) / rate / 60 if rate > 0 else float("nan")
                print(f"  {i}/{len(todo)}  ({rate:.1f}/s, ~{left:.0f} min left)")

    res = pd.read_csv(out_path)
    print("\nParse status:\n" + res["parse_status"].value_counts().to_string())
    print(f"LLM toxic rate: {pd.to_numeric(res['llm_label'], errors='coerce').mean():.3f}")


if __name__ == "__main__":
    main()
