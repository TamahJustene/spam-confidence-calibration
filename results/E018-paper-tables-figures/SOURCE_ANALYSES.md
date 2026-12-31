# Source analyses added for release v1.2.0

These notes record what the new tables contain. They do not change any hypothesis.

## table_XAI3b_residual_source.csv

Source corpus is added to the residual-information test in two forms: entropy, ambiguity and source; and entropy, ambiguity, length and source. Source is coded as two indicators, with Enron as the reference. For logistic regression, XGBoost and DistilBERT both intervals include zero. For random forest both intervals lie above zero: 0.0035 [0.0011, 0.0063] and 0.0080 [0.0043, 0.0121].

## table_XAI6c_source_mass_intervals.csv

Each row gives the mean share of attribution mass on source-specific tokens for confident errors and for confident correct emails, with bootstrap 95% intervals, and the difference of those means. In all four families the difference is negative and its interval lies below zero.

## table_XAI6d_confident_by_corpus.csv

For each family and each corpus the table counts confident errors and confident correct emails on the full test set. A prediction is confident when calibrated confidence is at least 0.9. Ling-Spam has no confident errors for logistic regression or random forest.
