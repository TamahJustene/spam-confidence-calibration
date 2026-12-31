# E017 explanation faithfulness

## Purpose
Test whether deleting the tokens that most supported the original prediction drops the margin of that class more than deleting random tokens.

## Protocol (release v1.2.0)
- Primary margin: logit of the class predicted before any deletion, minus the other class, in log-odds. The class is not recomputed after a deletion.
- Probabilities are clipped to [1e-6, 1-1e-6] before the logit. This applies to random-forest probabilities, which can be exactly 0 or 1.
- Secondary margin: probability of the original class minus the probability of the other class.
- Primary ranking: signed attribution toward the original predicted class.
- Secondary ranking: absolute attribution.
- Up to 300 emails from S_rand with available attributions; n printed per row.
- Classical deletion removes the selected unigrams wherever they occur in the email text.
- DistilBERT deletion blanks the character spans of the selected tokens inside the 256-token window. The random control is drawn only from tokens inside that window.
- Random control = 10 draws/email (seed 20260917).
- Faithful at k if the logit mean(top minus random) interval lies above zero.
- k_flip stops at 20 deletions. It is reported for the random set and for up to 150 confident-correct plus up to 150 uncertain emails. DistilBERT rows are marked cap-limited.

## Result
See `table_XAI7_faithfulness.csv` and `table_XAI7_distilbert_removal.csv`.
