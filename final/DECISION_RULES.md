# Decision rules for the final model (written and committed BEFORE any of these results exist)

Dev set = the 71 real benchmark datasets already used in earlier tables (`final/subsamples_dev.npz`, identical
subsamples to every earlier table). They have been looked at several times, so they are now for development only;
the final claims will be made on untouched data (see PREREGISTRATION.md, written after these decisions).

Candidates, all with switch = 1 (component), the setting fixed since the first switch experiment:
- `s1` — ckpt_conv_s1.pt (the paper's model)
- `adapt` — ckpt_adapt_best.pt (adaptive data, chosen by held-out loss)
- `A/B control` — ckpt_ab_control.pt (adapt + 40 min more, Mac, same recipe)
- `A/B density` — ckpt_ab_density.pt (same 40 min, plus Asher's local-density inputs)

Score on dev: **dev score = average of mean ARI on the 56 2-D datasets and mean ARI on the 15 higher-D datasets**
(each group counts half, so 15 higher-D sets aren't drowned out by 56 2-D sets).

1. **Density inputs**: adopted if `A/B density` beats `A/B control` on dev score AND does not lose more than
   0.01 on any synthetic group of eval_convention (no regressions). Otherwise the control arm continues.
2. **Test-time averaging (TTA, 8 views: identity + 7 random rotations/reflections)**: adopted for the chosen
   checkpoint if it raises the dev score by at least 0.005. Otherwise one view.
3. **Final checkpoint**: the candidate with the highest dev score after rules 1-2, among checkpoints whose
   synthetic suites show no regression > 0.01 versus s1. Ties (within 0.005): prefer the simpler (fewer additions).
4. Nothing else is tuned. The final model, its settings and the final test plan are then frozen in
   PREREGISTRATION.md and committed before the final data is touched by any model.
