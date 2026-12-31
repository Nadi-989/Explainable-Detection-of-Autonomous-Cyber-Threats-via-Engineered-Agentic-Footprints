# When Attacks Look Automated: Cross-Domain Evaluation of Explainable Automation-Proxy Features for Attack Classification

Code, stored results and figures for the paper.

## Contents

| Path | What it holds |
|---|---|
| [`revised_code/`](revised_code/) | Code for the paper: features, evaluation, statistics and figures |
| [`revised_code/results/`](revised_code/results/) | Stored results |
| [`revised_code/figures/`](revised_code/figures/) | Figures 1 to 8 |
| `nsl_train.csv`, `phishing.csv`, `spambase.csv` | The three benchmark datasets |

The other files in the root folder are an earlier version of the code and its
outputs. Features named `ag_` there are named `ap_` in `revised_code/`.

## Datasets

| File | Dataset |
|---|---|
| `nsl_train.csv` | NSL-KDD (KDDTrain+) |
| `phishing.csv` | PhishTank / ISCX-URL-2016 phishing URLs |
| `spambase.csv` | Spambase, UCI Machine Learning Repository |

## How to run

See [`revised_code/README.md`](revised_code/README.md) for the requirements,
the two extra downloads and the order in which to run the scripts.
