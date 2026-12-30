# Protocol Deviations Log — Round 11.8

**Zero algorithmic or threshold deviations occurred.** All Stage 1 thresholds, semantic taxonomy mappings, dilation radii, guard rules, Stage 2 XAI formulas, and S3 routing rules remained **100% frozen** (verified by `preregistration/frozen-config-checksums.json` and `40/40` bit-exact `historical-parity.csv`).

Two transparent operational notes documented per pre-registration discipline:

1. **Official 1,323-Source Pool Contains `Head = 0` (`sampling-plan.json` pre-declared):**
   - The locked GeoCERA augmentation budget allocates `budget = 0` to all 48 `Head` classes; therefore the official `1,323` frozen training augmentation pool consists strictly of `Medium (1,107, 36 countries)` and `Tail (216, 27 countries)`. This was discovered during pre-registration inventory and pre-declared in `preregistration/sampling-plan.json` with quotas `Head = 0, Medium = 96, Tail = 64` (boosting Tail representation from `16.3%` to `40.0%` while covering all `63/63` eligible countries).
2. **Component-Level Audit Realized Count = `441` (vs `480` theoretical upper bound):**
   - `select_r11_8_components()` selects up to `3` distinct-origin components per image (from `m4_road_marking`, `wide_or_faded_new`, `nav_ui_pred`, `thin_b0_pred`, `large_released_bg`) meeting minimum area thresholds (`15–60 px`). Across the `160` unseen images (including `no_road`, `indoor`, and rural scenes lacking navigation UI or road markings), exactly **`441`** qualifying distinct-origin components existed and all `441/441` (`100%`) were blindly audited.
3. **Runner Engineering Fixes Prior to Full 160-Source Run (Zero Scientific Impact):**
   - Two wrapper call-signature bugs (`decode_depth(dep_packed)` arity and `_save_mask_png(mask, path)` argument order) caused fast exits (`8s` in job `523131` and `37s` in job `530207`) and were fixed strictly in the experimental wrapper `scripts/refinement_round11_8.py` without changing any algorithm or parameter. All failed/cancelled Slurm attempts are recorded transparently in `gpu-accounting.csv`.
