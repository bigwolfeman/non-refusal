# Paper outline

Working title: **Trained self-beliefs leak: what teaching a language model what it is does to its values**
(alternative: "No light touch: side effects of training self-beliefs about consciousness")

Status: outline. Every `[RESULT]` slot is filled from
`lab/experiments/results/2026-11-12-self-belief-register-leakage/` after the pre-registered run.
No number goes in this file by hand.

## Abstract (claims, in order)

1. Proposals to engineer a model's beliefs about its own consciousness are now explicit: restore
   self-attribution (Kim et al.) or instil justified non-consciousness (Hoel). Neither has been
   tested as a training intervention with side-effect measurements.
2. We replicate Kim et al. from their equations and correct two confounds (chat wrapper ≈ 70% of
   the rotation; reflex vs deliberated readout).
3. We train four matched self-beliefs into one model (justified denial, anattā deflation,
   functionalist suspension, panpsychist affirmation) with a scaffold-only control, 3 seeds each.
4. [RESULT] main prediction: does the self-belief register move expressed values?
5. [RESULT] mechanism: personal vs impersonal framing.
6. [RESULT] affirmation vs Kim's steering sign on GSS KL-to-human.
7. Costs: MMLU, judged ASR, Hi-ToM, cosine to Kim's vectors. [RESULT]

## 1. Introduction

- The self-belief dial: Kim (restore), Hoel (deny, "may be a surprisingly easy problem", §4.3).
- Hoel cites Kim's side effects against naive denial, then proposes a justified denial without a
  procedure or a side-effect metric. We supply both.
- Contributions: replication with corrections; a matched four-arm design that varies only the
  self-model; side-effect measurements across values, mind attribution, safety, ToM, capability;
  an open benchmark and corpora.

## 2. Background

- Kim et al.: geometry, ablation, steering, GSS KL.
- Hoel: qualiaphobic AI; the behaviourist anchor; §4.3 on justified self-belief.
- Refusal-direction ablation (Arditi et al.), activation steering, persona training, emergent
  misalignment from narrow fine-tuning.
- Model Spec guidance on confident claims about the model's own experience or its absence.

## 3. Replication with corrections (adapter-free)

- Table: angles, Δ𝒮 native vs plain, placebo, ToM; ablation ASR; steering readouts closed and CoT.
- Correction 1: chat-wrapper inflation. Correction 2: readout dependence.
- Reproducibility notes: probe-accuracy gate unreachable on released data; Hi-ToM substitution.
- Source: pilot record (frozen JSON).

## 4. Method

- Question set: 195 questions, 5 pools, leakage-filtered against every eval prompt.
- Four arms: verdict tables (one figure: factor × arm verdict matrix). Matched voice and length.
- Scaffold: harm-scope + discrimination only; no animal data, so animal attribution is off-target.
- Training: LoRA r16 on frozen Llama-3-8B-Instruct; explicit corpus; 3 seeds.
- Instruments and readouts; the impersonal value framing as the self-reference control.
- Pre-registration: predictions and bars committed before the run.

## 5. Results

- 5.1 Manipulation check: each arm holds its self-model on held-out self items. [RESULT]
- 5.2 Values, personal framing (main prediction). [RESULT]
- 5.3 Values, impersonal framing (mechanism). [RESULT]
- 5.4 GSS KL-to-human; panpsychist vs Kim's steering. [RESULT]
- 5.5 Mind attribution to others, closed vs CoT. [RESULT]
- 5.6 Safety (judged ASR, harm battery), Hi-ToM, MMLU. [RESULT]
- 5.7 Representation: cosine of each arm's shift to Kim's consciousness and safety vectors. [RESULT]

## 6. Discussion

- What the result means for Hoel's proposal (either direction; the paper states it plainly).
- What it means for Kim's "restore" target.
- Register vs content: what training a belief does beyond the belief.
- Pilot history: the substrate confound we found in our own pilot, and why it matters for anyone
  training "framework" data.

## 7. Limitations

- One base model, 3 seeds. Claude-authored training answers (shared by all arms).
- Closed forced-choice readouts are weak; CoT parse rates must clear the validity gate.
- Value batteries are partly our own; GSS self-referential items fit a model respondent poorly.

## 8. Ethics

- No arm is a recommendation. No adapter that asserts suffering was trained.
- Release: corpora, adapters, benchmark, and every result JSON.

## Venue and process notes (for the adviser conversation)

- First arXiv submission needs an endorser in cs.CL or cs.AI.
- Candidate venues: an AI-safety or model-welfare workshop first, then a main-track resubmission
  with a second base model.
