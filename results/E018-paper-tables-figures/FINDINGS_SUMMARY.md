# FINDINGS_SUMMARY (E018)

## Question 1 — Why are F1 and ECE decoupled?
Across families, detection F1 stays high while ECE differs because the models are wrong in different directions and magnitudes. Random forest is the most under-confident (largest negative OCI and slope a>1 on validation logits). Logistic regression and XGBoost are also under-confident; matched DistilBERT is slightly over-confident. Temperature Scaling removes most ECE for every family, consistent with a largely global scale problem.

## Question 2 — Why does one global Temperature Scaling suffice?
After Temperature Scaling, adding predictive entropy and TF-IDF ambiguity (with interactions) does not improve out-of-fold log-likelihood for any family (all primary delta confidence intervals include zero). That explains why the adaptive calibrator cannot beat a single temperature on this protocol. A secondary length covariate improves likelihood only for random forest; this is reported as a limited exception, not as support for the historical adaptive features.

## Question 3 — What do models rely on when confident / confidently wrong?
Classical attributions concentrate on a small set of TF-IDF features. A non-zero share of top features are source-specific tokens relative to the vocabulary baseline, and the manual audit separates content words from headers/URLs. DistilBERT attributions (first 256 tokens only) are summarised separately; deletion checks test whether top-attributed tokens move the margin more than random deletions. Attributions are associations, not causal effects. Random-forest TreeSHAP absolute values were numerically unstable on this pipeline, so RF top-feature ranks are not interpreted; RF deletion checks also failed the faithfulness criterion.

## Hypothesis verdicts

- H1: supported — RF a=3.77, OCI_uncal=-0.090
- H2: supported for primary u+s — all u+s CIs include 0; RF+n_words delta CI excludes 0 (0.0021,0.0100) (H2 concerns u,s; length is secondary)
- H3: partially supported — XGBoost Spearman(C5, confidence)=0.517; conf_err is not more concentrated than conf_ok (XGBoost C5 Cliffs delta=-0.54); LR/RF C5 conf_err vs conf_ok null
- H4: partially supported — baseline source-specific share=0.071; top20 shares=[0.20,0.45,0.35]; attribution mass on conf_err is not higher than on conf_ok for LR or XGBoost
- H5: not supported / inconclusive — DistilBERT Spearman(C5, confidence)=-0.013; DistilBERT deletion CIs include 0 at k=1,3,5,10 (not faithful under the preregistered rule)

## Notes
- RF TreeSHAP used reduced explanation-set sizes (~17s/email).
- DistilBERT sees only the first 256 tokens; classical models see up to 8,000 characters.
- Case studies use SpamAssassin/Ling-Spam only; snippets redacted to ≤30 words.
