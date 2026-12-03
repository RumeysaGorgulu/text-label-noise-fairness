# The Hidden Fairness Cost of Training on LLM Labels

**Status: in progress.** This folder extends the label-noise study in this repository. There, label errors were injected by hand. Here, the errors come from **real LLM labelers**.

## Question

Teams increasingly replace human annotators with LLMs, because LLM labels are cheaper and often about as accurate. Are they also as **fair**?

- **RQ1 (hidden cost):** at similar overall accuracy, do classifiers trained on LLM labels show larger false-positive or false-negative gaps for identity groups than classifiers trained on human labels?
- **RQ2 (why):** are LLM label errors random, or concentrated on comments that mention particular groups? This is tested against a matched random-error control with the same number and direction of errors, the design used in the main study.
- **RQ3 (fix):** how many human labels must be mixed in to close the gap, and is it better to spend them at random or on identity-mentioning comments?

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1a | `prepare_sample.py` | Samples a 10k comment pool to be LLM-labelled and a fixed 8k test set with human labels only, keeping all 8 identity flags |
| 1b | `label_with_llm.py` | Labels the pool with an LLM (Ollama), using a `plain` or `definition` prompt. Saves raw replies and is resumable |
| 2 | `compare_labels.py` | LLM vs human labels: agreement, false-positive and false-negative rates, and false-positive gaps per identity group with bootstrap CIs |
| 3 | *(next)* | Train TF-IDF+LR and DistilBERT on human vs LLM labels, with a matched random-error control; evaluate on the human-labelled test set |
| 4 | *(next)* | Mix in 1/5/10/25% human labels, chosen at random vs on identity comments |

## Run the pilot (about 20–30 minutes)

1. Install [Ollama](https://ollama.com) and download one model:
   ```
   ollama pull llama3.1:8b
   ```
2. In this repository, on the `llm-labels` branch:
   ```
   pip install -r requirements.txt
   python llm_labels/prepare_sample.py --n-pool 500 --n-test 500 --outdir data_pilot
   python llm_labels/label_with_llm.py --data data_pilot/train_pool.parquet --model llama3.1:8b --prompt definition --limit 200
   python llm_labels/compare_labels.py --data data_pilot/train_pool.parquet
   ```
3. Check `llm_labels/outputs/` and `llm_labels/results/label_agreement.md`:
   - **Parse status:** almost all replies should be `digit`. Read the `unparsed` ones by hand.
   - **Speed:** the script prints labels per second. Use it to estimate the full run.

## Full run

```
python llm_labels/prepare_sample.py
python llm_labels/label_with_llm.py --model llama3.1:8b --prompt definition
python llm_labels/label_with_llm.py --model llama3.1:8b --prompt plain
python llm_labels/label_with_llm.py --model qwen2.5:7b  --prompt definition
python llm_labels/label_with_llm.py --model mistral:7b  --prompt definition
python llm_labels/compare_labels.py
```

Each run can be stopped and restarted: rows already labelled are skipped. Comment IDs come from the original dataset, so pilot labels are reused in the full run.

## Design notes

- **Temperature 0** and a fixed seed for every model; output capped at 8 tokens, so all models run under the same settings.
- **The toxicity definition** in the `definition` prompt is the one used to collect the CivilComments human labels.
- **The test set is never LLM-labelled.** All models are evaluated on human labels. Human labels are not perfect truth; this is noted as a limitation.
- **Identity groups:** male, female, LGBTQ, christian, muslim, other religions, black, white. Groups with fewer than 30 human-negative comments are flagged as `small_n`.

## Data

CivilComments-WILDS (Borkan et al., 2019; Koh et al., 2021), via the Hugging Face mirror `pietrolesci/civilcomments-wilds`. The data contain offensive language.
