# MMAS Paper — Revision Plan for Applied Soft Computing (Elsevier)

Companion documents: `PAPER_CORRECTIONS.md` (verified error list),
`TOOL_AUDIT.md` (software claims), `honest_eval_results.json` (honest metrics,
produced by `honest_eval_student.py`).

## Strategic decision first (blocks everything else)

The trained model does not implement the described architecture (no windowing,
T = 1, attention degenerate, branch split mid-acoustic — see C7/C8). Two paths:

**Path A — Fix the system, then the paper (recommended for ASOC).**
Implement real 16-frame windowing, a clean acoustic/symbolic branch split,
song-grouped 5-fold CV with split-before-training, then re-run everything.
The paper's architecture section stays largely as written because the code now
matches it. Cost: engineering + retraining (CPU-feasible: the model is small).
This is the only path that supports the "temporal cross-attention" novelty
claim — which is the paper's core contribution.

**Path B — Fix the paper to match the system.** Describe the frame-level
model honestly, drop windowing/attention-heatmap claims, keep fusion + KD as
the contribution. Faster, but the novelty shrinks to "dual-branch fusion + KD
at frame level", and the cross-attention story (a fixed linear mix at T = 1)
cannot be sold as attention. Weaker at ASOC.

Everything below assumes **Path A**; sections marked (†) apply to both paths.

## Section-by-section plan

### Title / Abstract (†)
- Keep the system name and scope; replace all numbers with honest ones from
  the re-run (per-dimension, not pooled; state protocol in one clause).
- Drop "226,351 frames" as an implied sample size for significance; keep as
  dataset scale only.

### 1. Introduction (†)
- Keep motivation (acoustic ⊥ symbolic; music therapy). Soften novelty claim
  to "to our knowledge" (C21). Fix citation numbers (C17).
- Add one honest sentence on what fusion buys: per-dimension gains from the
  real ablation, not a single pooled delta.

### 2. Related work (†)
- Fine as-is modulo citation renumbering. Add 1–2 recent (2024–25) DEAM/PMEmo
  systems — ASOC reviewers check recency.

### 3. Datasets (†)
- Keep. Add: domain-ID conditioning disclosure (C11), dataset-prefixed song
  grouping (C18), and the IOT/normalisation subsection stays (good content).
- State that PMEmo participates in student training AND evaluation (fixes the
  "exclusively Teacher 2" contradiction).

### 4. Architecture
- Path A: implement windowing (16/4), branch split at the true acoustic/
  symbolic boundary (87/10 from the 97 columns, and decide whether `frametime`
  belongs at all — recommend dropping it), GroupNorm as-coded, depth/dropout
  as-coded; update Table 3 to whatever is actually run (C9).
- Describe domain-masked KD honestly (C10) — it is a *better* design than the
  averaged-KL equation currently in the paper; sell it as "specialist-routed
  distillation".
- Tension: pick ONE design — recommend keeping the learned 3rd head and
  writing "T is trained on the A−V derived target" (C14).
- Remove MC-dropout unless implemented (C15). Implementing it is ~20 lines and
  a nice reviewer-pleaser; decide by effort budget.

### 5. Evaluation protocol (†) — this section wins or loses the review
- Song-grouped 5-fold CV, split before ANY training (teachers included),
  per-dimension metrics (Arousal, Valence separately; Tension optional).
- Report BOTH pooled-frame and per-song-averaged correlations; the per-song
  numbers are what DEAM literature compares against.
- Statistics: bootstrap CIs over songs + paired Wilcoxon on per-song r
  (student vs. linear baseline). Delete the Fisher-z paragraph (C5).
- Rename baseline to Ridge or implement actual LDA (C13).
- Add baselines ASOC expects: (i) BiLSTM or GRU on the same features,
  (ii) acoustic-only deep model (already in ablation), (iii) ideally a simple
  transformer encoder. Same protocol for all.
- Add computational profile: parameters, train time, CPU inference speed —
  cheap to produce, expected at ASOC.

### 6. Results
- Tables 4–6 rebuilt from the honest re-run. Per-dimension rows everywhere.
- Table 5 (ablation): recompute with the student (not just linear probes) per
  branch; current published version contains the copy error (C3).
- Table 6: keep protocol column, delete cross-protocol "gain" sentences (C6).
- Keep the normalisation-collapse diagnostic (genuinely useful) but soften
  "not previously documented" (C21-style hedging).
- Expected honest numbers, for calibration (from `honest_eval_results.json`
  once complete): materially lower than 0.89 pooled — plan the narrative
  around fusion gains and honest protocol, not absolute records.

### 7. Software section (†)
- Only promise what `analyze()` actually does. Before submission: wire the
  trained model into the API (TOOL_AUDIT §4.1) and declare real dependencies
  in pyproject (TOOL_AUDIT §4.5). Reviewers DO pip-install artifacts at ASOC
  (code availability is increasingly checked).
- Consider releasing on acceptance via Zenodo DOI + GitHub — ASOC likes DOIs.

### 8. Discussion / Limitations (†)
- Rewrite "symbolic harmful for valence in LDA but suppressed by attention" —
  with T = 1 the old attention story was unsupported; re-examine after Path A
  retraining and only claim what the new attention weights show.
- Limitations to add: transcription quality, Western-pop bias (already
  present), domain-ID requirement at inference, valence remains hard.

## Submission mechanics (ASOC)
- Highlights file (3–5 bullets, ≤85 chars each), CRediT author statement,
  declaration of interests, data availability statement (DEAM/PMEmo links are
  already in the paper — good).
- ASOC template: single column for review; keep figures colorblind-safe.
- Cover letter: position as "soft-computing architecture (neural fusion + KD)
  applied to continuous MER, with released open-source tool".

## Honest-numbers contingency

- If honest arousal CCC lands ≥ ~0.60 and fusion still beats both branches:
  the ASOC story is intact (competitive under a strict protocol + tool).
- If honest numbers land well below the linear baseline: the contribution
  re-centres on the framework + protocol findings, and Path A retraining with
  real windows becomes essential before submitting anywhere.
