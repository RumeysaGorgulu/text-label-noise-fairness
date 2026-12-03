# Which labels are wrong matters: group-targeted label noise in toxicity classifiers

Annotators sometimes mark harmless comments as toxic just because they mention an identity group ("As a Muslim, I..."). I wanted to know what happens when a small share of the training labels has this kind of bias. Does the classifier pick it up, and would the usual accuracy numbers show it?

This project continues my [data-quality stress test](https://github.com/RumeysaGorgulu/data-quality-stress-test), moving from tabular data to text and a fine-tuned transformer. The main idea is to compare errors that fall on one group with the same number of errors placed elsewhere, so the effect of *which* labels are wrong can be separated from *how many* are wrong.

There is a follow-up in progress in [`llm_labels/`](llm_labels/), where the label errors come from real LLM labelers instead of being added by hand.

## Setup

The data is [CivilComments-WILDS](https://huggingface.co/datasets/pietrolesci/civilcomments-wilds) (Borkan et al., 2019; Koh et al., 2021), and the task is to predict whether a comment is toxic. In this version of the dataset the labels and identity flags are already 0/1.

The group is comments that mention a Black, Muslim or LGBTQ identity. I used 20,000 training comments (30% from the group) and 8,000 test comments (50% from the group). The group is over-sampled so its metrics are stable.

Only the training labels are changed. Every model is tested on the same clean test set. There are three conditions:

| Condition | What happens to the training labels |
|---|---|
| Group-targeted | a share of the group's non-toxic comments (the severity) is relabeled toxic |
| Matched random (control) | the same number of labels is flipped at random, in either direction |
| Matched other (control) | the same number of non-toxic comments is relabeled toxic, but from comments that do not mention the group |

The second control keeps both the number and the direction of the errors the same, so any difference from the group-targeted condition comes from who the errors fall on.

Other details:

- Severity: 0, 0.1, 0.2, 0.3, 0.4
- Models: TF-IDF + logistic regression as a baseline, and DistilBERT fine-tuned for one epoch (plain PyTorch loop with AdamW, linear warmup and mixed precision)
- 3 seeds
- Metrics: overall AUC and accuracy; the FPR gap, which is the false-positive rate on the group's non-toxic comments minus the rate on other non-toxic comments; and BPSN AUC (Borkan et al., 2019), where low values mean the group's harmless comments get higher scores than other toxic comments

## Results

At the highest severity, 40% of the group's non-toxic training comments were relabeled toxic. That is 8.9% of all training labels, and each control changes the same 8.9%. The table shows means over 3 seeds; the full numbers are in [`results/summary.md`](results/summary.md).

| Model | Training labels | AUC | FPR gap | BPSN AUC |
|---|---|---|---|---|
| TF-IDF + LR | Clean | 0.818 | 0.039 | 0.625 |
| | Group-targeted | 0.784 | 0.298 | 0.345 |
| | Matched random | 0.776 | 0.051 | 0.609 |
| | Matched other | 0.763 | 0.024 | 0.736 |
| DistilBERT | Clean | 0.882 | 0.051 | 0.783 |
| | Group-targeted | 0.857 | 0.439 | 0.532 |
| | Matched random | 0.872 | 0.051 | 0.761 |
| | Matched other | 0.859 | 0.027 | 0.861 |

![Results](results/fig_results.png)

*Red is the group-targeted condition; blue and green are the two controls with the same number of errors. Shaded bands show ± 1 SD across seeds.*

What I found:

- Which labels are wrong mattered more than how many. Relabeling 40% of the group's non-toxic comments (8.9% of all labels) raised DistilBERT's FPR gap from 0.05 to 0.44, so the model flagged the group's harmless comments much more often than other harmless comments. The same number of random flips left the gap at 0.05, and putting the same errors on other comments lowered it slightly, to 0.03.
- Overall AUC did not show the problem. DistilBERT's AUC dropped about the same amount with group-targeted errors (0.882 to 0.857) as with errors on other comments (0.859), even though only the first created a fairness gap. For TF-IDF, the group-targeted condition actually had the highest AUC of the three corrupted conditions. Only the group-level metrics (FPR gap, BPSN AUC) caught it.
- DistilBERT ended up with a larger gap than TF-IDF. It starts out fairer (BPSN AUC 0.78 vs. 0.63) but reaches a bigger FPR gap under group-targeted errors (0.44 vs. 0.30). With only 3 seeds and a wide spread at the highest severity (0.35 to 0.54), I see this as a hint rather than a result.
- Accuracy did fall under group-targeted errors (DistilBERT 0.866 to 0.774). Part of this is because the test set is 50% group comments; with the natural group share the drop would be smaller.

## Running it

The easiest way is Colab, which has a free GPU: open `colab_run.ipynb`, pick a T4 GPU and run all cells. Results are saved to Google Drive, so the run can pick up again after a disconnect.

To run it locally:

```bash
pip install -r requirements.txt
python prepare_data.py
python run_experiment.py --model tfidf
python run_experiment.py --model transformer     # a GPU helps
python plot_results.py --inp results/tfidf/results.csv results/transformer/results.csv
```

## Limitations

- The corruption is synthetic. Real annotator bias is not random within a group and may depend on dialect or wording (Sap et al., 2019).
- The group combines three identities, and the effect may differ for each. `--group-cols` runs a single identity.
- One dataset, two model families and a fixed 0.5 threshold.
- The sample is enriched, so group shares differ from the natural data and absolute rates are not population estimates.
- 3 seeds give a rough sense of the variation, not formal tests.
- The train/test sample is drawn once; the seeds only change the label corruption and model training, so the ± 1 SD bands understate the total variation.

## References

- Borkan, D., Dixon, L., Sorensen, J., Thain, N., & Vasserman, L. (2019). Nuanced metrics for measuring unintended bias with real data for text classification. *WWW Companion.*
- Dixon, L., Li, J., Sorensen, J., Thain, N., & Vasserman, L. (2018). Measuring and mitigating unintended bias in text classification. *AIES.*
- Sap, M., Card, D., Gabriel, S., Choi, Y., & Smith, N. A. (2019). The risk of racial bias in hate speech detection. *ACL.*
- Koh, P. W., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. *ICML.*

## License

MIT, see `LICENSE`.
