# Pre-Registration Protocol — GeoCERA Phase 5 Round 11.8
## Independent Generalization Validation of Frozen Stage 1 Candidate `I6` on 160 Unseen Training Sources

- **Timestamp locked:** Prior to ANY Stage 1 / Stage 2 inference on the 160 unseen validation images.
- **Reference Commit:** `40d9fa0353b36199b3a24f9128172e7dbd3861c7` (Round 11.7 final).
- **Frozen Primary Candidate:** `I6` (`S4_cons + M4 + Wide/Low-Sat/Faded Paint + Post-XAI U_nav + Post-XAI Thin-B0 + Routing-only Scene Eligibility S3`, OCR OFF, 32-control Stage 2 B3).
- **Mandatory Experiment Matrix (`4 × 160 = 640` evaluations):** `B_original`, `I0`, `I1`, `I6` + controlled diagnostic `B_original_32` (`160` evaluations) to separate Stage 1 segmentation improvements from 8-vs-32 control differences.
- **Locked Dataset (`locked-160-sources.jsonl`, `seed = 118042`):**
  - Strictly `train` split (`0` val/test leakage), strictly disjoint from the 40 development images `A01–D10` (`0` ID overlap, `0` exact duplicates, `0` near-duplicates vs dev-40; `5` intra-pool near-duplicate pairs placed under mutual exclusion).
  - `160` unique sources (`V-A01..V-D40`, `40` per condition `A/B/C/D`), covering **all `63/63` unique countries** (`64 Tail [40%]`, `96 Medium [60%]`, `0 Head` since Head augmentation budget is `0`, max `3` sources per country) and all 8 independent Stage 0 / Prod Stage 1 scene buckets (zero `I6` leakage).
  - `24` strictly disjoint deterministic reserve sources (`reserve-24-sources.jsonl`) reserved exclusively for verified raw I/O corruption.
- **Zero-Tuning Rule:** No threshold, weight, semantic mapping, dilation rule, or Stage 2 parameter may be altered after viewing validation results. Any unavoidable wrapper/execution deviation must be appended chronologically to `../protocol-deviations.md` without overwriting this pre-registration snapshot.
- **Independent Blinded Audit Plan:** `>= 3,200` unique new points (`Set A >= 2,400` probability-stratified with exact inclusion probabilities, HT-ratio estimator & ESS; `Set B >= 800` targeted safety/failure, unweighted only), `>= 640` (20%) independent Pass-2 shuffled double annotations, `480` component-level audit cases, and direct visual review of all `160/160` images.
- **Hard Engineering Invariants & Decision Policy:** Locked in `acceptance-criteria.json` and `statistical-analysis-plan.json`. Even a `GO FOR CORE INTEGRATION REVIEW` verdict does NOT auto-promote `I6` into core in Round 11.8.
