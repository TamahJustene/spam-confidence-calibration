# E017 explanation faithfulness

## Purpose
Test whether deleting top-attributed tokens drops the predicted-class margin more than deleting random tokens.

## Protocol
- 300 emails from S_rand (available attributed indices).
- k in {1,3,5,10}; random control = 10 draws/email (seed 20260917).
- Faithful at k if mean(top−random) CI excludes 0 above zero.
- k_flip up to 20 on S_conf_ok ∪ S_unc; Spearman with calibrated confidence.
