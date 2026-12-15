# Experiment designs for the pilot paper

Designs and pre-set decision rules of the four experiments in the pilot paper (E25, E26s with its parent E26, E29, E30), copied from the project's full design log. References to earlier experiments (E16 to E24) point to that log, which is not part of this repository.

## E25: the two positive findings on the real sepsis pair (23 Nov 2026)

Question 1: does trust-randomised training (DialGRU at w = 1) transfer better than the plain GRU between the two PhysioNet 2019 hospitals, with 5 seeds and intervals (E21b had 2 seeds: +0.026 A->B, +0.018 B->A)?
Question 2: on the real pair, does re-learning only the testing-reading weights with few target labels (E23 `ft_testing`) beat full fine-tuning, the output layer and training from scratch?

Data: `data/e16_cache.npz` exactly as E16/E21b (72 h, hourly labels, E16 splits). Hourly AUROC and AUPRC on the target test split, as E21b. Both directions A->B and B->A.

Part 1: seeds 25101 to 25105. Per source hospital: gru (plain), dial (trust-randomised, w ~ U(0,1) per patient), notest; evaluated on the source and target test splits (dial at w = 1 and w = 0). Target-trained gru (5 seeds) as the ceiling. Patient-level paired bootstrap (1,000 resamples of target test patients, predictions averaged over the 5 seeds) for dial(w=1) - gru and notest - gru on the target, with 95% intervals.

Part 2: seeds 25101, 25102; k in {25, 50, 100, 200} septic patients from the target training split plus non-septic patients at the target's training prevalence (3 draws per k); 80% fit, 20% early stopping (patience 3, at most 30 epochs). Arms as E23: scratch_k, ft_full_k (lr / 10), ft_testing_k (gradient mask on the mask and time-since-test input columns of `gru.weight_ih_l0`, all else frozen; columns read from `GRUBaseline.forward` and stated), ft_out_k; each starting from the source gru of the same seed. Also `ft_testing_dial_k`: the same targeted re-learning started from the dial model at w = 1.

Outputs: `analysis/e25_runs.csv`, `analysis/e25_summary.json` (means, intervals, share of the gap target-gru minus source-gru recovered per arm and k).

Reading: question 1 is answered by the intervals. For question 2, the result that matters is whether ft_testing reaches the ceiling with fewer septic patients than ft_full.

## E26: imposed policies and the targeted fix on sepsis records (23 Nov 2026)

Why: the paper focuses on sepsis (4 pages). E22/E23 showed on mortality records that a meaning flip of testing hurts a GRU and that re-learning only the testing-reading weights with few labels fixes it. Before the paper rests on sepsis, the same clean test must hold on sepsis records: is there a mismatch loss when the testing meaning flips, and does the targeted re-learning recover it?

Data: `data/e16_cache.npz`, hospitals A and B pooled (40,336 patients) with their existing E16 splits (train/val/test kept per patient), 72 h, hourly SepsisLabel, hourly AUROC and AUPRC on the pooled test split as E25.

**Hidden driver (SIRS-like): Temp and Resp.** Both stay in the raw records to drive the policies and are removed from every model's inputs (values and mask). Worrying at hour t = last recorded Temp >= 38.0 or <= 36.0, or last recorded Resp >= 22 (carried forward, causal; before a first value, not worrying). Checked before the run: about a third of hours are worrying (A 0.36, B 0.33; GCS <= 10 on P12: 0.34), and the share of worrying hours per patient predicts sepsis with AUROC 0.63 (GCS on P12 mortality: 0.68). Clinical reading: labs are ordered when a patient is febrile or tachypnoeic.

Policies: exactly E22 (removal only, on the 26 lab variables BaseExcess to Platelets; vitals untouched apart from the Temp/Resp removal), s in {none, moderate, strong} (p_lo 1, 0.3, 0.05), B in {same, rate, uninformative, flipped}, same seeding scheme with a new base seed.

Part 1 (measurement, E22 design): seeds 26101, 26102. Models gru_A, dial_A (w ~ U(0,1)), notest_A per s; control gru_B per (s, B). Report information loss, mismatch loss (gru_B - gru_A on B test), drop, dial oracle (best w on grid 0..1), testing value at A, kept lab share per condition.

Part 2 (fixes, E23/E25 design): conditions (moderate, flipped) and (strong, flipped), seeds 26101, 26102; k in {25, 50, 100, 200} septic patients from the pooled B-policy training split plus non-septic patients at the training prevalence, 3 draws; 80% fit, 20% early stopping (patience 3, at most 30 epochs). Arms: scratch_k, ft_full_k (lr/10), ft_full_lr1_k (lr), ft_testing_k (mask and time-since-test input columns of `gru.weight_ih_l0` only), ft_values_k (value columns only), ft_out_k, ft_testing_dial_k (targeted, from dial_A at w = 1). Share of mismatch recovered = (arm - gru_A) / (gru_B - gru_A) on B test.

Decision, fixed in advance: if the mismatch loss under (strong, flipped) is at least 0.01 AUROC, sepsis has a fixable observation shift and part 2 says whether the targeted fix recovers it (the paper's claim needs ft_testing ahead of ft_full and ft_values at k <= 100). If the mismatch stays below 0.01, the hidden SIRS driver carries too little beyond the values on sepsis, and the paper reports that, with E22/E23 as the clean mortality case.

## E26s: E26 with a SIRS hidden driver (23 Nov 2026)

E26 found a small mismatch (0.016 AUROC) because Temp/Resp predict sepsis weakly. E26s repeats E26 exactly with a SIRS driver: worrying = SIRS count >= 2 (Temp > 38 or < 36; HR > 90; Resp > 20; WBC > 12 or < 4; carried forward, causal), Temp, HR, Resp and WBC hidden from all inputs (30 model variables), policy on the other 25 labs. Checked before the run: SIRS >= 2 marks 0.30 of hours, hourly AUROC for the label 0.604 (Temp/Resp 0.585), patient-level 0.646 (Temp/Resp 0.63). Expected: a somewhat larger mismatch than E26; same decision rule.

## E29: controls for the pilot paper's two causal claims (5 Dec 2026)

Why: (1) the strong flip in E26s changes the lab rate as well as the meaning (kept share 0.37 at A, 0.68 at B), rate was only tested downward, and routine to selective testing was never tested; (2) the value-weight control re-learns half as many weights as ft_testing and no imposed shift outside testing exists, so "the gain comes from the testing channels" is not yet shown.

Data, driver, splits, models, training, metrics and seeds exactly as E26s (`e26_sepsis_imposed.py --driver sirs`: pooled P19, SIRS >= 2 hidden driver, Temp/HR/Resp/WBC hidden, 25 policed labs, strong p_lo = 0.05). Reuse the E26s strong source models (gru_A, dial_A) from `results/E26s/` where they exist; otherwise retrain with the same seeds.

Part 1, testing-policy conditions (mismatch loss = gru_B - gru_A on B-policy test records, 2 seeds; also kept lab share per condition):
- `strong_flipped_ratematched`: B keeps a lab with probability a if not worrying and a * p_lo if worrying, with a set so that B's kept share on the training records equals A's (strong).
- `strong_rate_double`: B = A's probabilities doubled, capped at 1 (worrying 1, not worrying 0.1).
- `routine_to_selective`: source A' keeps each lab independently with probability equal to A's (strong) kept share (routine, uninformative testing at the same rate); target B = A's strong selective policy. Needs its own gru_A' (2 seeds); gru_B is the strong A-policy model.

Part 2, parameter-matched controls on `strong_flipped` (same draws and k as E26s; share recovered against the E26s gru_A and gru_B): `ft_mask_k` (W_m only, D columns), `ft_delta_k` (W_delta only, D columns), `ft_rand2d_k` (2D input columns drawn at random from all 3D value, mask and delta columns, one fixed draw per seed). Compared with the existing ft_values_k (W_v, D columns) and ft_testing_k (2D).

Part 3, a shift outside testing (`strong_same_assay`): B = A's strong policy (same testing), but the recorded values of six labs (Lactate, Creatinine, BUN, Platelets, HCO3, Bilirubin_total) are shifted at B by +1 standard deviation of A's training values in the model's input scale, as a calibration difference between laboratories. Part 1 measures its mismatch loss (gru_B trained on shifted B records). Part 2 arms: ft_testing_k, ft_values_k, ft_mask_k, ft_full_k (lr/10), ft_out_k, same k and draws.

Decision, fixed in advance: (a) if `strong_flipped_ratematched` costs at least 0.01 AUROC, a change of meaning hurts at the same rate; if `routine_to_selective` costs at least 0.01, the realistic direction hurts too. (b) The claim that the gain comes from reading testing holds if, on strong_flipped, ft_testing beats ft_rand2d and ft_mask or ft_delta beats ft_values at k <= 100, and if, on strong_same_assay with a mismatch of at least 0.01, ft_values beats ft_testing. If the assay mismatch is below 0.01, part 3 is reported as uninformative.

## E30: the whole-first-layer baseline (surgical fine-tuning) (6 Dec 2026)

Why: the paper's method re-learns the testing columns of the GRU's input weights. The obvious objection is that re-learning the whole first layer (surgical fine-tuning, Lee et al. 2023) would do as well, so the choice of channels would add nothing. E30 adds that arm and nothing else.

Arm `ft_firstlayer_k`: starting from the same source GRU, re-learn all input-to-hidden weights of the GRU, `gru.weight_ih_l0` (every input column: values, masks, deltas, time, static) and `gru.bias_ih_l0`; everything else frozen (assert unchanged). Two learning rates as for full fine-tuning: `ft_firstlayer_k` at the E25 learning rate (as ft_testing_k) and `ft_firstlayer_lr10_k` at one tenth.

Settings, data, draws, k, seeds, early stopping and metrics exactly as the rows they are compared with: E26s `strong_flipped` and `moderate_flipped` (source models in `results/E26s/models/`, seeds 26101, 26102; share against the E26s gru_A and gru_B), and E25 part 2 A->B and B->A (source models in `results/E25/models/`, seeds 25101, 25102; share against the E25 part 1 means used in the paper). Same subsample draws as the existing rows (same seeding functions), so differences can be paired by (seed, draw).

Outputs: `analysis/e30_runs.csv` with the columns of the source experiment plus a `setting` column, `analysis/e30_summary.json` (mean AUROC and share per arm and k; paired difference ft_testing_k minus the better first-layer arm per k with t intervals over the 6 pairs).

Reading, fixed in advance: if ft_testing is not behind the better first-layer arm at k <= 100 in the imposed strong flip and on the real pair, the channel choice adds to surgical fine-tuning; if the first layer is ahead, the paper's method reduces to surgical fine-tuning and is reported that way.
