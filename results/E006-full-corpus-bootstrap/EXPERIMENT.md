# E006 full-corpus bootstrap

Supervisor feedback, 7 September 2026: replace the five 800-row test folds with a large held-out test set and at least 1,000 paired bootstrap resamples.

This experiment is intentionally limited to the historical logistic-regression detector and entropy-plus-TF-IDF adaptive calibrator. It tests whether the small E005 adaptive-versus-temperature gap remains under higher precision. It does not claim to test the proposed cross-model disagreement feature, a transformer result, or phishing-only generalization.

Protocol: stratified 72% fit, 8% calibration validation, 20% test split on the existing 39,961-row Phase-1 corpus. All calibrators fit validation predictions only. The bootstrap resamples the same test examples jointly for both calibrated probability arrays.
