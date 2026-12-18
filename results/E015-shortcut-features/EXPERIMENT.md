# E015 shortcut / artefact features

## Purpose
Measure how often top attributions fall on source-corpus-specific tokens, and manually audit top features.

## Protocol
- Fit binary CountVectorizer(min_df=5) unigrams on the fit partition.
- Map `Assassin` and `SpamAssassin` to one source before source-specific detection (B5).
- Source-specific if df≥20 and >90% of occurrences in one merged source.
- Compare baseline vocabulary share to each family's global top-20 and attribution mass on S_conf_err vs S_conf_ok.
- Manual labels assigned heuristically for supervisor review; counts written to `audit_label_counts_top20.json`.
- Corpus composition table includes Enron share (~74.5%).

## Limitations
Manual labels are provisional. Bigram TF-IDF features count as source-specific if any unigram part is. Pooled random split + Enron dominance imply shortcut risk (no cross-corpus test in this round).
