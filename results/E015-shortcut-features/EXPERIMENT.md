# E015 shortcut / artefact features

## Purpose
Measure how often top attributions fall on source-corpus-specific tokens, and audit top features.

## Protocol
- Fit binary CountVectorizer(min_df=5) unigrams on the fit partition.
- Map `Assassin` and `SpamAssassin` to one source before source-specific detection (B5).
- Source-specific if df≥20 and >90% of occurrences in one merged source.
- Compare baseline vocabulary share to each family's global top-20 and attribution mass on S_conf_err vs S_conf_ok.
- Run after E016 so the DistilBERT row uses the final top-20 words. DistilBERT attribution mass uses the E016 sets (42 errors, 150 correct).
- Bootstrap 95% intervals for the source-mass means and for the error-minus-correct difference are in `table_XAI6c_source_mass_intervals.csv`.
- Confident errors and confident correct emails per corpus, on the full test set, are in `table_XAI6d_confident_by_corpus.csv`. Confident means calibrated confidence at least 0.9.
- Audit labels come from `scripts/xai/audit_labels.csv`, one label and rationale per feature, judged from its use in the corpus. An author reviewed the top-20 labels. Counts are in `audit_label_counts_top20.json`.
- Function words and fragments are labelled `other`; years are `date_or_temporal_artefact`; features with split usage are `unsure`.
- Corpus composition table includes Enron share (~74.5%).

## Limitations
The audit covers the top 20 features per family because only those were stored. Most DistilBERT top-20 words occur in a single explained email, since E016 averages over occurrences only. Bigram TF-IDF features count as source-specific if any unigram part is. Pooled random split + Enron dominance imply shortcut risk (no cross-corpus test in this round).
