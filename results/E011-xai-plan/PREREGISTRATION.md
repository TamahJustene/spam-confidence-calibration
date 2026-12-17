# E011 preregistration — Paper 2 XAI hypotheses (H1–H5)

Written before any E012–E018 results are produced. Hypotheses are stated in my own words from the 12/13 December 2026 work order. They will not be changed after Day 1.

## Research questions (for context)

1. Why are detection F1 and ECE decoupled across families, and in which direction is each family wrong?
2. After one global Temperature Scaling map, does any remaining calibration error still depend on the email (entropy, TF-IDF ambiguity, length, source)?
3. What do the models rely on when they are confident, and when they are confidently wrong — genuine spam cues or source-corpus artefacts?

## Hypotheses

### H1 (direction and shape of miscalibration; tested in E012)

I expect random forest to be systematically under-confident: its averaged tree probabilities sit too close to 0.5, so confidence is compressed. Logistic regression, XGBoost, and matched DistilBERT should be closer to calibrated, or wrong mainly as a global scale (and possibly a small shift) of the logit rather than a pattern that depends on which email is scored. Most of each family's ECE should therefore be removable by Temperature Scaling alone, with only a smaller extra gain from a full slope-and-intercept logistic recalibration.

### H2 (residual error after Temperature Scaling; tested in E013)

After Temperature Scaling, I expect the remaining calibration error not to be predictable from normalised predictive entropy \(u\), TF-IDF semantic ambiguity \(s\), email length, or source corpus. Adding those covariates (and their interactions with the temperature-scaled logit) should give no out-of-sample likelihood gain over a base model that uses only the temperature-scaled logit. That would explain why the historical adaptive calibrator cannot beat a single global temperature.

### H3 (concentration of classical attributions; tested in E014)

For logistic regression, random forest, and XGBoost, I expect confidence to rest on a small set of features (high concentration of absolute attribution in the top few tokens). I further expect confident errors to show more concentrated attributions than confident correct predictions.

### H4 (source-corpus artefacts; tested in E015)

I expect a non-zero share of each family's top attributed features to be source-specific tokens (tokens that occur almost only in one of SpamAssassin / Enron / Ling-Spam). I also expect those artefacts to carry a larger share of attribution mass among confident errors than among confident correct predictions.

### H5 (DistilBERT spread and faithfulness; tested in E016–E017)

I expect DistilBERT attributions to be more spread out over words than the classical models (lower concentration, higher attribution entropy), and I expect its attributions to pass the deletion faithfulness checks at least as well as the classical models.

## Reporting rule

Every hypothesis is reported as supported, not supported, or inconclusive from the preregistered tests, regardless of which way the numbers go. A failed hypothesis is a result.
