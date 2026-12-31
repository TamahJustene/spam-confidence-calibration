# FINDINGS_SUMMARY (E018)

## Question 1 — Why are F1 and ECE decoupled?
Across families, detection F1 stays high while ECE differs because the models are wrong in different directions and magnitudes. Random forest is the most under-confident (largest negative OCI and slope a>1 on validation logits). Logistic regression and XGBoost are also under-confident; matched DistilBERT is slightly over-confident. Temperature Scaling alone achieves most of the ECE reduction of a full scale-and-shift map (family-wise shares in the H1 note), so most miscalibration is a global scale of the logit; the shift term still matters for LR and XGBoost.

## Question 2 — Why does one global Temperature Scaling suffice?
After Temperature Scaling, adding u, s and their interactions with the logit gives no detectable out-of-fold likelihood gain for any family: all primary 95% intervals include zero (half-widths in the H2 note). This residual test approximately diagnoses why the historical adaptive calibrator cannot beat a single temperature; it is a post hoc CV diagnostic on the test split, not a new calibrator. A secondary length covariate improves likelihood only for random forest. Adding source corpus leaves the interval above zero only for random forest.

## Question 3 — What do models rely on when confident / confidently wrong?
Classical attributions concentrate on a small set of TF-IDF features. Author-reviewed top-20 audit counts (content / header / named entity / url / date / other / unsure): logistic_regression 2/1/2/0/2/13/0, random_forest 5/2/2/1/2/6/2, xgboost 5/2/2/1/3/6/1, distilbert_matched 9/1/6/0/0/2/2. Source-specific tokens are enriched in all three classical top-20 lists relative to the vocabulary baseline after merging Assassin/SpamAssassin labels; they do not carry higher attribution mass on confident errors for LR, RF or XGB. For DistilBERT the top-20 share is 0.20 and the mass on confident errors / correct is 0.049 / 0.120. DistilBERT confident errors are more concentrated than confident-correct emails on the explained subset (see H3). Deletion checks hold the margin to the class predicted before deletion and use supporting-word ranking; headline results: logistic_regression: n=300 k=5 faithful=True logit_diff=1.668; logistic_regression k_flip confident_correct_plus_uncertain Spearman=0.888 (n=300, median_k=3.0, %censored20=20.0); logistic_regression k_flip random_set Spearman=0.753 (n=300, median_k=14.0, %censored20=28.0); random_forest: n=160 k=5 faithful=True logit_diff=1.353; random_forest k_flip confident_correct_plus_uncertain Spearman=0.844 (n=200, median_k=5.0, %censored20=24.0); random_forest k_flip random_set Spearman=0.362 (n=160, median_k=16.0, %censored20=43.8); xgboost: n=300 k=5 faithful=True logit_diff=3.270; xgboost k_flip confident_correct_plus_uncertain Spearman=0.739 (n=300, median_k=2.5, %censored20=13.3); xgboost k_flip random_set Spearman=0.395 (n=300, median_k=7.0, %censored20=18.7); distilbert_matched: n=300 k=5 faithful=True logit_diff=0.664; distilbert_matched k_flip confident_correct_plus_uncertain Spearman=0.489 (n=167, median_k=20.0, %censored20=78.4); distilbert_matched k_flip random_set Spearman=0.329 (n=300, median_k=20.0, %censored20=81.7). Attributions are associations, not causal effects.

## Hypothesis verdicts

| Hypothesis | Verdict | Key number |
| --- | --- | --- |
| H1 | supported | RF a=3.77, OCI_uncal=-0.090; logistic_regression TS/ab=0.94; random_forest TS/ab=1.00; xgboost TS/ab=0.91; distilbert_matched TS/ab=0.87 |
| H2 | supported | all u+s CIs include 0; half-widths 0.0009–0.0040 log-loss; RF+n_words delta CI excludes 0 (0.0021,0.0100); random_forest+source delta CI excludes 0 (0.0011,0.0063); random_forest+n_words+source delta CI excludes 0 (0.0043,0.0121) |
| H3 | partially supported | LR rho=-0.115 (n=999); RF rho=0.164 (n=150); XGB rho=0.517; XGB C5 Cliffs(err-ok)=-0.538; DB C5 err/ok med=0.256/0.210 diff CI=[0.034,0.174] n_err=42 |
| H4 | partially supported | baseline=0.071; top20 shares=[0.2, 0.25, 0.35]; logistic_regression mass err/ok=0.036/0.179; random_forest mass err/ok=0.197/0.255; xgboost mass err/ok=0.166/0.273 (top-20 enrichment yes; higher mass on conf_err not supported) |
| H5 | partially supported | DB median C5=0.209, H=0.894 (n=688); classical S_rand medians C5=logistic_regression 0.292, random_forest 0.182, xgboost 0.353; H=logistic_regression 0.853, random_forest 0.681, xgboost 0.636; DB Spearman(C5, conf)=0.076 CI[-0.014,0.163]; supporting faithful_ks=['1', '3', '5', '10'] of 4; deletion n=300; entropy higher than classical S_rand; C5 not lower than every classical family; deletion checks pass at all reported k |

## Notes
- Hypotheses were written in `PREREGISTRATION.md` before E012–E018 (local birth 2026-12-16 13:25); they were not registered with an external registry (pre-specified, not preregistered).
- RF attributions use interventional TreeSHAP (`model_output=probability`, additivity on); path-dependent results were discarded (A5).
- DistilBERT sees only the first 256 tokens; classical models see up to 8,000 characters.
- Case studies: `CASE_STUDIES.md` (SpamAssassin/Ling-Spam only; ≤30 words; personal names redacted).
- Confident-error group sizes are modest (~40–50); medians are informative but tests are weak.
