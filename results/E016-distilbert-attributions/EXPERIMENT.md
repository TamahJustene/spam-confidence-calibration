# E016 DistilBERT attributions

## Purpose
Word-level Integrated Gradients for matched DistilBERT; compare concentration to classical models.

## Protocol
- Checkpoint E010 `distilbert-e006-fit`, max length 256, CPU, eval mode.
- LayerIntegratedGradients on embeddings; margin = logit_spam - logit_ham.
- Baseline: [PAD] with [CLS]/[SEP] kept; n_steps=50 (200 if relative delta > 0.05).
- Word-piece merge (`##`); drop special tokens.
- Timing probe: 13.85s/email; reduced_sets=True.
- Real sizes: S_rand=500 of 1000, S_conf_err=42, S_conf_ok=150 of 300, S_unc=17, explained=688.
- Relative convergence delta recorded for 688 of 688 emails. Values lost on earlier resumes were recovered from the cached attributions (special tokens carry zero attribution).

## Limitations
DistilBERT sees only the first 256 tokens; classical models see up to 8,000 characters. Concentration values are comparable in direction, not strictly in magnitude.
