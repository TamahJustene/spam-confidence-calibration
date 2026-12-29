# E017 explanation faithfulness

## Purpose
Test whether deleting top-attributed tokens drops the predicted-class margin more than deleting random tokens.

## Protocol (v4 corrections A2/A3)
- Primary margin: predicted-class logit minus the other class (log-odds), from uncalibrated scores.
- Secondary margin: probability-space |2p-1| (reported in extra columns).
- Primary ranking: signed attribution toward the predicted class; delete top-k supporting unigrams.
- Secondary ranking: absolute attribution (extra rows with ranking=absolute).
- Up to 300 emails from S_rand with available attributions; n printed per row.
- Random control = 10 draws/email (seed 20260917).
- Faithful at k if logit mean(top−random) CI excludes 0 above zero.
- k_flip up to 20 on S_conf_ok ∪ S_unc; Spearman with calibrated confidence; report % censored at 20.
- RF included only when attrs were computed with interventional TreeSHAP (A5).
