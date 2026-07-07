# MMAS_paper.docx — Required Corrections (verified against code and artifacts)

Every item below was verified directly against the repository source and the
pipeline artifacts in `pipeline_results/`. Items are ordered by severity.
File/line references point at the evidence.

---

## PART 1 — CRITICAL: results and evaluation protocol

### C1. The student's headline metrics are computed on training data (data leakage)

**Paper claim:** r = 0.8903 / CCC = 0.8740 "on out-of-fold Group 5-Fold
cross-validation" (Abstract, Table 4, Conclusion).

**Reality:** `train_student_with_dual_teachers` builds its DataLoader over the
**entire dataset** and trains on all of it (`src/mmas/models/training.py:437`).
Only *after* training does it carve out a 20% "validation" split
(`training.py:509-510`) and predict on it — songs the model already trained on.
The DEAM-only r = 0.7913 comes from `train_student_with_kd`, which is worse:
it trains and predicts on **all** samples (`training.py:261-312`), no split at all.

**Consequence:** both student numbers (0.8903 combined, 0.7913 DEAM-only) are
in-sample and cannot be published. Honest numbers are being recomputed by
`honest_eval_student.py` (identical config, split-before-training) →
`honest_eval_results.json`.

### C2. The LDA-vs-student comparison is asymmetric

The "LDA" baseline IS honest out-of-fold (GroupKFold, fit on 4 folds, predict
held-out fold — `src/mmas/models/lda.py:91-98`). So Table 4 compares an honest
baseline against an in-sample student. The +0.2915 r / +0.3181 CCC "gain" is
invalid.

### C3. The evaluation is Arousal-only, not pooled and not multi-dimensional

Step 10 evaluates **only Arousal**: `y_pred = student_preds[:, 0]` vs.
`target_df['Arousal']` (`run_full_pipeline.py:1594-1597`). Valence is never
evaluated for the student anywhere in the pipeline. Therefore:

- Table 4's single row of metrics is an *arousal-only* result, not a system result.
- **Table 5's "Full MMAS Student: Arousal r = 0.8903, Valence r = 0.8822" is a
  copy error** — those are the arousal Pearson r and arousal *Spearman ρ* from
  Table 4. No valence evaluation producing 0.8822 exists in any artifact.
- The real per-dimension linear-model ablations (run 20260403_132145,
  `metrics/ablation_results.json`): Full fusion Arousal Pearson = 0.711 /
  CCC = 0.675; Valence Pearson = 0.495 / CCC = 0.415.

### C4. "Group 5-Fold CV" is claimed for the student but never performed

The student uses (at best) a single `GroupShuffleSplit` 80/20 split
(`training.py:509`). Only the LDA baseline and the ablation ran GroupKFold.
Table 3 ("Validation strategy: Group 5-Fold (Song ID)") and the Abstract are
wrong for the student.

### C5. Fisher's Z test with n = 226,351 is statistically invalid

Frames within a song are strongly autocorrelated (2 Hz continuous annotations);
they are not independent samples. Effective n is on the order of the number of
songs (~2,534). "z ≈ 498, p < 0.0001" must be removed. Replace with a
song-level bootstrap or a paired test over per-song correlations.

### C6. Cross-protocol comparisons stated as direct gains

"+0.4313 in r over the official MediaEval 2015 OpenSMILE baseline" compares
pooled frame-level r (ours) against the official per-song protocol (theirs).
Table 6's protocol column is honest; the surrounding text is not. Reword as
"not directly comparable; different protocol."

### C25. The task is static song-level prediction, not continuous/dynamic MER

**Paper claim:** "continuous per-frame Arousal, Valence and Tension scores…
aligned with per-second human annotations" (Abstract, Introduction, §Datasets
"2 Hz annotation rate", Fig. 5 "predictions track ground truth").

**Reality:** in the saved training data
(`pipeline_results/20260401_223042/datasets/combined_deam_pmemo_dataset.csv`),
**ground truth is constant within every song** (within-song std = 0 for all
507 validation songs and all targets). Cause:
`run_full_pipeline.py:233-235` (`load_preextracted_dataset`) — when the target
CSV length doesn't match the feature table, targets are collapsed via
`drop_duplicates(subset=['Song_ID'])` and merged onto every frame of the song.

Consequences:
- The model was trained and evaluated on **song-level (static) emotion
  regression**, frame-weighted. All "temporal dynamics" figures (Fig. 5, 11,
  12) show predicted variation against **flat** per-song ground truth; the
  apparent "tracking" in Fig. 5 is between-song level shifts.
- The official DEAM *dynamic* protocol (per-song correlation over time) is
  **undefined** on this data — within-song GT variance is zero.
- The normalisation-collapse diagnostic (§Diagnostic) is partly explained by
  this: per-song min–max of a constant is degenerate (0/0), not a subtle MER
  failure mode.
- The honest framing is "static music emotion recognition evaluated at frame
  granularity", and comparisons must be against *static* MER baselines
  (e.g., MediaEval static task, song-level systems), not dynamic ones.

---

## HONEST RESULTS (computed 2026-07-06)

Protocol: identical features/architecture/hyperparameters/split as run
20260401_223042 (GroupShuffleSplit rs=42, the paper's exact 45,136-frame val
set), but trained **only** on the 80% train songs. Disclosed deviations:
batch 128 (vs 32), stopped at the original's final training loss 0.0075
(reached epoch 20). Full details: `honest_eval_results.json`,
`honest_oof_predictions.csv`, `honest_linear_baseline_results.json`.

### Student (CrossModalTCN + dual-teacher KD), held-out songs

| Target | Pooled r | Pooled CCC | Pooled RMSE | Song-level r (n=507) | Song-level CCC |
|---|---|---|---|---|---|
| Arousal | **0.689** | 0.664 | 0.133 | **0.725** | 0.686 |
| Valence | **0.537** | 0.490 | 0.148 | **0.584** | 0.525 |
| Tension | 0.359 | 0.313 | 0.166 | 0.351 | 0.301 |

DEAM-only pooled arousal: r = 0.737 / CCC = 0.707.

### Honest linear (Ridge) baseline, GroupKFold-5 OOF, same data

| Target | Pearson r | CCC |
|---|---|---|
| Arousal | 0.597 | 0.533 |
| Valence | 0.462 | 0.370 |
| Tension | 0.290 | 0.185 |

### Reading

- Published in-sample r = 0.8903 → honest r = **0.689** (arousal, pooled).
  ~0.20 of the headline was memorization.
- **The core claim survives**: the neural fusion student beats the honest
  linear baseline on every target (+0.09 r / +0.13 CCC arousal,
  +0.08 r / +0.12 CCC valence). This is the defensible story.
- Valence < arousal, as the literature predicts (and as the erroneous
  Table 5 denied).

## PART 2 — MAJOR: architecture as described ≠ architecture as trained

### C7. There is no temporal modeling: the model sees single frames (T = 1)

Paper: 16-frame (8 s) windows, TCN receptive field 14 frames, temporal
cross-attention (Table 3, §BranchTCN, Fig. 1).

Code: inputs are per-frame vectors reshaped to sequence length **1**
(`training.py:381-382` — `.unsqueeze(1)`; `tcn.py:83-86`). Consequences:
- The dilated TCN degenerates to a per-frame MLP (dilation/receptive-field
  claims are vacuous at T = 1).
- **Cross-attention over a single key/value has softmax weight identically
  1.0** — the "attention" is a fixed linear mix, and any attention heatmaps
  are meaningless. The paper's central architectural novelty (temporal
  cross-modal attention) is not exercised by the trained model.

Either retrain with real windows (recommended — this is what the architecture
was designed for) or rewrite the architecture section to describe the
frame-level model that was actually trained.

### C8. Branch split does not match the modalities

Paper: Branch A = 53 acoustic, Branch B = 10 symbolic, 63 total.

Code/data: the saved dataset has **97 feature columns**; the split is
`n_acoustic = min(61, n_features)` (`run_full_pipeline.py:1395`), which cuts
mid-acoustic. Branch "B" = columns 62–97 = **26 acoustic features
(Acoustic_Shimmer … MFCC/Vocal columns) + the 10 symbolic features**. The
"cross-modal" fusion is largely acoustic-attending-to-acoustic. Also,
`frametime` (frame timestamp) is included as a feature.

### C9. Hyperparameters in Table 3 do not match the run that produced the results

| Item | Paper | Actual (run 20260401_223042) |
|---|---|---|
| KL weight | α = 0.35 | α = 0.15, β = 0.15 (GT weight 0.70), `run_full_pipeline.py:1433` |
| Temperature τ | 2.0 | 4.0 (`run_full_pipeline.py:379`) |
| Batch size | 128 | 32 |
| Optimizer | AdamW + cosine annealing | Adam, weight_decay = 1e-5, no scheduler (`training.py:404`) |
| Early stopping | patience-8 | none for the student (fixed 80 epochs) |
| TCN depth | 3 blocks, dilations {1,2,4} | 2 blocks, dilations {1,2} (`training.py:400`) |
| Dropout | 15% | 0.2 (`training.py:401`) |
| Norm layers | BatchNorm | GroupNorm (`tcn.py:15-16`) |
| Window/step | 16 frames / 4 frames | no windowing (T = 1) |

### C10. KD loss equation doesn't match the code

Paper: L = (1−α)·MSE + α·½Σₖ KL(student ‖ teacher_k) — both teachers on every
sample. Code: **domain-masked** KD — DEAM frames distill only from Teacher 1,
PMEmo frames only from Teacher 2 (`training.py:463-485`). Note the code's
domain-routing is arguably the better design — describe it accurately.

### C11. Undisclosed domain conditioning

The student receives a learned dataset embedding (DEAM = 0 / PMEmo = 1,
`tcn.py:59, 104-105`). This (a) partially explains the combined-corpus gain and
(b) means inference on unknown audio requires choosing a domain. Must be
disclosed; also resolve what `analyze()` should pass for new audio.

### C12. Teachers: dimensions wrong in paper

Paper: teacher MLP input 35, output 2. Actual: input = full 97-dim fused
vector, output 3 (A/V/T) — see `teacher_outputs_for_student_training.csv`
(Teacher{1,2}_{Arousal,Valence,Tension}) and `run_full_pipeline.py:1296-1298`.

### C13. "LDA baseline" is not LDA

`fit_lda_per_target` fits **Ridge regression** (α = 0.01) on the continuous
target (`lda.py:96`). LinearDiscriminantAnalysis is imported but never used.
Rename to "regularised linear (Ridge) baseline" or actually use Fisher LDA.
(Minor: `StandardScaler` is fit on the full data before CV — scaling leakage;
also `groups` NaN-check bug is benign here.)

### C14. Tension is trained, not derived

Paper (§Architecture and Limitation iii): T̂ = Â − V̂ computed after the head.
Code: the head outputs **3 learned values** and tension (= A − V, precomputed
in the dataset) is a trained regression target (`tcn.py:76`,
`training.py:384-386`). Pick one story and make code and paper agree.

### C15. MC Dropout confidence intervals do not exist

No implementation anywhere in `src/` (only a one-line mention in
ARCHITECTURE.md). Remove the claim or implement it.

### C16. Software section describes a different program

Paper: `system = MMAS()  # loads pre-trained weights by default`.
Reality: `MMAS.analyze()` (`src/mmas/api.py:68-149`) never loads any model.
It returns heuristics: arousal = 0.7·norm(MERT-norm) + 0.3·norm(note density);
valence = normalized **first MERT embedding dimension**; tension =
|gradient(arousal)|. If the package is released with the paper as-is, anyone
running the quoted snippet gets numbers unrelated to the published model.
Wire the trained student (+feature pipeline) into `analyze()` before release.

---

## PART 3 — MINOR (fix before submission)

- **C17. Citation numbering is off.** Intro cites music-therapy as [18], but
  [18] in the alphabetised list is Vaswani (Attention Is All You Need); Thaut
  is [17]. MCAN is cited as [22] but the list has only 21 entries. Recheck
  every bracket after renumbering.
- **C18. 572 Song_ID collisions** between DEAM and PMEmo in the combined
  grouping (`groups_combined` concatenates raw IDs). Doesn't leak, but the
  grouping is wrong; prefix IDs by dataset.
- **C19. Tension "range [−0.465, +0.575]"** (Fig. 11/13): note T = A − V on
  [0,1]² lives in [−1, 1]; fine, but the text elsewhere calls outputs "0–1
  scores" (Abstract) — tension is not in [0, 1].
- **C20. Farbood attribution.** Farbood (2012) is a multi-parameter temporal
  tension model, not A − V. Cite as "inspired by", or cite a source that
  actually defines tension via A/V.
- **C21. Novelty claim** ("no published system combines…") — soften to "to our
  knowledge".
- **C22. Feature-count table (Table 2) must be rebuilt** from the real 97
  columns (34 MERT + frametime + 52 acoustic stats pairs + MFCC delta + vocal
  presence + 10 symbolic — see `datasets/combined_deam_pmemo_dataset.csv`).
- **C23. "226,351 frames"** ✓ correct (verified). Keep.
- **C24. Teacher loss asymmetry claim** (T2 MSE 0.0029 vs T1 0.0109) — fine if
  from run logs, but re-verify after any retraining.

---

## Bottom line

The paper cannot be submitted with the current Tables 4–6. The honest,
defensible package after fixes is:

1. Honest student metrics from a clean split (see `honest_eval_results.json`
   when `honest_eval_student.py` completes) — per dimension, pooled AND
   per-song.
2. Honest linear baseline (already valid) — per dimension.
3. Real ablations (already valid, per-dimension).
4. Architecture section rewritten to match the code (or code upgraded to match
   the architecture — windowing + true cross-modal split — and retrained).
