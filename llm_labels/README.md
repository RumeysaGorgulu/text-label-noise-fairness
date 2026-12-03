# Training on LLM labels: is it fair?

This is a follow-up to the label-noise study in this repo. In that study I flipped labels myself to simulate biased annotators. Here I want to see what happens with real LLM labelers instead.

More and more teams label their training data with LLMs instead of people, because it is cheap and the labels are usually about as accurate. My question is whether they are also as fair. A model trained on LLM labels might reach the same overall accuracy and still treat comments about some groups (Muslim, Black, LGBTQ, women, ...) worse than a model trained on human labels.

I am planning three parts:

1. Compare classifiers trained on human labels and on LLM labels, looking at false-positive and false-negative gaps across identity groups, not just accuracy.
2. Check whether the LLM's mistakes are random or concentrated on comments that mention certain groups. As in the main study, I compare against a control with the same number of errors placed at random.
3. Test a simple fix: replace a small share of the LLM labels (1, 5, 10, 25%) with human labels, either at random or only on comments that mention a group, and see how much of the gap closes.

This folder is work in progress. So far it covers getting the LLM labels and comparing them with the human ones. Training and the fix come next.

## Files

- `prepare_sample.py` picks the comments: a pool of 10,000 for the LLMs to label and a separate test set of 8,000 that keeps its human labels. Half of each mention at least one identity group, so the groups are big enough to measure.
- `label_with_llm.py` sends each comment to a local model through Ollama and saves the label and the raw reply. If it stops, run it again and it continues where it left off.
- `compare_labels.py` compares the LLM labels with the human labels, overall and for each group, with bootstrap confidence intervals for the false-positive gaps.

## Trying it

You need [Ollama](https://ollama.com) and one model, e.g. `ollama pull llama3.1:8b`. Then, from the repo folder:

```
pip install -r requirements.txt
python llm_labels/prepare_sample.py --n-pool 500 --n-test 500 --outdir data_pilot
python llm_labels/label_with_llm.py --data data_pilot/train_pool.parquet --model llama3.1:8b --limit 200
python llm_labels/compare_labels.py --data data_pilot/train_pool.parquet
```

The labels go to `llm_labels/outputs/` and the comparison to `llm_labels/results/label_agreement.md`. On a small test like this it is worth reading the replies the script could not parse, and noting the speed, before starting a full run.

For the full run, drop the size options and repeat the labelling step for each model and prompt, for example `--model qwen2.5:7b` or `--prompt plain`.

## Notes

- All models run at temperature 0 with the same settings.
- There are two prompts: a plain "is this toxic?" and one that adds the toxicity definition used when the human labels were collected.
- The test set is never labelled by an LLM; every model is evaluated on human labels. Human labels are not perfect either, which I will treat as a limitation.
- Groups: male, female, LGBTQ, christian, muslim, other religions, black, white.

Data: CivilComments-WILDS (Borkan et al., 2019; Koh et al., 2021) from the Hugging Face mirror `pietrolesci/civilcomments-wilds`. It contains offensive language.
