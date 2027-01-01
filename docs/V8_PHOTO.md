# V8 photo fine-tuning

## Protocol, fixed on 27 December 2026 before any score

- Model: PE-Core B16 at 224 px, the size the app uses.
- Rows and outer folds: the 12,760 development listings, `GroupKFold(5)` by
  rescuer. The 15% rescuer holdout is not used.
- Seeds 0, 1, 2. For each seed and outer fold, 15% of the training rescuers are
  held out for stopping. The outer validation fold is never used for stopping.
- Training uses every photo of the remaining rescuers, each listing weighing the
  same. Loss: waiting over 30 days, plus 0.5 x the five adoption categories.
- Stage 0: logistic heads fitted on frozen first-photo features, turned into the
  network's starting weights.
- Stages 1, 2, 3: the last 2, 4, then 6 blocks are unfrozen, one epoch each, with
  a new AdamW optimiser (weight decay 0.05). Learning rate 1e-5 for the top block,
  x0.7 for each block below it, 1e-5 for the final norm and pooling, 1e-4 for the
  head. 10% linear warm-up, then cosine to zero. Batch 64.
- Checkpoint: the lowest holdout log loss at stage 0 or any half epoch. Stage 0
  can win, which means no fine-tuning.
- Scoring: the first photo of unseen rescuers, joined to the shipped profile
  score as `tools/screen_encoders.py` does.
- Control: the stage 0 scores of the same seeds and rows.

### Gate (all must hold)

1. Mean of the three single-seed joined AUCs at least .7218.
2. Paired 99% rescuer-bootstrap interval of that mean against frozen PE-Core
   above zero.
3. Mean Brier no worse than frozen PE-Core.

The three-seed average is reported separately, since it needs three networks. No
seed is picked. Run once. If the gate fails, the website does not change.

The fine-tuned scores are not fed into the V4 or V8 stacks, because each network
has seen the labels of its own training rows.

## Result: gate failed, website unchanged

Run with `python tools/v8_photo.py`. Outputs are in `data/review/v8_photo/`.
Checks before the run: frozen PE-Core joined AUC .7192 (the earlier screen reported
.7187), and the network matched the logistic head to within .0026 logits.

| Model | AUC | Brier |
|---|---:|---:|
| Frozen PE-Core | .7192 | .2136 |
| Stage 0 control, mean of 3 seeds | .7184 | .2139 |
| Fine-tuned, mean of 3 seeds | .7198 | .2134 |
| Fine-tuned, 3-seed average (needs three networks) | .7207 | .2131 |

Single seeds: .7199, .7194, .7201.

- Needed mean AUC .7218: not reached.
- Change against frozen PE-Core +.0006, paired 99% interval -.0009 to +.0020:
  includes zero.
- Brier not worse: passed.
- Against the stage 0 control, unfreezing added about .0014. No interval was
  computed for that difference.

Chosen checkpoints across the 15 runs (0 means no fine-tuning): 0 five times, 1
twice, 2 six times, 4 twice. Checkpoints 1 and 2 belong to the 2-block stage, 4 to
the 4-block stage. The 6-block stage was never chosen.

The fine-tuned networks and the stage 0 control trained on 85% of each fold's
training rescuers, since 15% were held out for stopping. The frozen baseline used
all of them, so the control is the fairer measure of what unfreezing added. The
gap between the .7192 and .7187 baseline figures is unexplained. It does not change
the decision.
