# E015 shortcut / artefact features

## Purpose
Measure how often top attributions fall on source-corpus-specific tokens, and manually audit top features.

## Protocol
- Fit binary CountVectorizer(min_df=5) unigrams on the fit partition.
- Source-specific if df≥20 and >90% of occurrences in one mapped source.
- Compare baseline vocabulary share to each family's global top-20 and attribution mass on S_conf_err vs S_conf_ok.
- Manual labels assigned heuristically for supervisor review.

## Limitations
Manual labels are provisional. Bigram TF-IDF features count as source-specific if any unigram part is.
