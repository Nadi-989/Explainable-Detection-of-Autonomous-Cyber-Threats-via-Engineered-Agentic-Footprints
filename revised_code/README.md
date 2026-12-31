# Revised pipeline

Every data-dependent step is fitted on the training part of each split (`features.py`, class `FeatureBuilder`).

Data needed:
- `nsl_train.csv`, `phishing.csv`, `spambase.csv` (already in this repository)
- `KDDTest+.txt`: https://github.com/defcom17/NSL_KDD
- Human/LLM e-mail corpus (Greco et al.): https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails

Requirements: numpy, pandas, scipy, scikit-learn, shap, matplotlib, joblib. Results were produced with scikit-learn 1.9.1 and shap 0.54.1.

Run from this folder, in this order (DATA = folder with the three CSV files, MAIL = folder with `human-generated/` and `llm-generated/`):

    python audit.py    DATA KDDTest+.txt     # Tables II, III
    python run_eval.py DATA KDDTest+.txt     # Tables VII to XIII
    python stats.py                          # significance tests, Table XI
    python explain.py  DATA KDDTest+.txt     # Table XIV, importance ranks
    python origin.py   DATA MAIL             # Section III-E
    python figures.py  DATA KDDTest+.txt     # Figs. 1 to 8

Stored outputs are in `results/` and `figures/`.
