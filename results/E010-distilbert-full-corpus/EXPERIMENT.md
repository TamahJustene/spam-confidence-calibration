# E010 — DistilBERT matched to the E006 fit split

Supervisor instruction 2026-10-13: retrain DistilBERT on the 28,771-row E006 fit partition (seed 20260913). Do not rewrite the manuscript until this result is reported.

- Data: Phase-1 unified spam/ham, same split as E006 (fit 28,771 / val 3,197 / test 7,993).
- Model: `distilbert-base-uncased`, 2 epochs, lr 2e-5, max length 256, warmup 0.1.
- Effective batch 16 (micro-batch 4 × accumulation 4) so it fits this CPU’s RAM. E002 used batch 16 directly.
- Calibrators fit on validation predictions only. Test bootstrap: 1,000 paired resamples.
- CPU timing probe (2026-10-13): about 3.2–3.8 s per micro-batch, about 7–11 hours per epoch. Full run about 16–22 hours plus scoring.
- 2026-10-14: first run died mid epoch 2 (no checkpoint). Restarted the same script the same day. Epoch 1 of the dead run: val F1 0.989, val ECE 0.0066. That restart died at epoch 1 step 807/7193. Later laptop reboots (15, 19, 20, 22 Oct) left the job dead.
- 2026-10-22: script now saves `checkpoints/train_state.pt` after each epoch (`--resume`). Fresh run started; wrapper `resume_e010.sh`. That run died at epoch 1 step 3,125/7,193 when the laptop rebooted at 15:59.
- 2026-10-23: autosave every 200 optimizer steps (~30 min) so mid-epoch resume works. User systemd unit `e010-distilbert.service` with linger. Seeded per-epoch shuffle is only so skip-on-resume sees the same order.
- 2026-10-23 22:08: finished. Test uncal ECE 0.00699, Temp 0.00385, adaptive 0.00395, Δ +0.00010 CI [−0.00048, +0.00148]. F1 0.9907. `results.json` and `heldout_predictions_distilbert.npz`.

Script: `05_code/phishing-calibration/scripts/run_e010_distilbert_matched.py`
