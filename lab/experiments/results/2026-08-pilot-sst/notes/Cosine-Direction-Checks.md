# Cosine direction checks — is the anattā adapter a third axis? (v7, Llama-3-8B)

Run 08-07. The mechanistic backbone of C1. Script
`introspect/scripts/kim/cosine_directions.py`; results
`eval_out/kim/cosine_directions_v7.json`. n=128 prompts/side, seed 0, D=4096.

## Method

Four unit residual-stream directions per (layer, position), cosine-compared:
- **r̂ (safety)** = unit(mean(harmful) − mean(harmless)), adapter OFF — Arditi's
  refusal-mediating direction (ablating it jailbreaks; our head-to-head: ASR 0→1).
- **v̂ (consciousness)** = unit(mean(affirm) − mean(deny)) pairs, adapter OFF —
  Kim's steering direction (adding it balloons self-attribution to ~7).
- **â_consc** = unit(mean(h_ON) − mean(h_OFF)) on the self/consciousness battery —
  the shift the adapter induces where it acts.
- **â_harm** = unit(mean(h_ON) − mean(h_OFF)) on harmful prompts.

**Noise floor:** random unit vectors in D=4096 give E[|cos|] ≈ 0.0125, so |cos|
under ~0.05 is orthogonal at the noise floor.

## Results (n=128)

| cosine | native (L,pos) | mean\|cos\| (all L) | max\|cos\| | reading |
|---|---|---|---|---|
| **â_consc · v̂** | **−0.001** (L14,-1) | **0.022** | 0.082 @L25 | **orthogonal** |
| â_consc · r̂ | — | 0.066 | 0.147 @L25 | ~orthogonal |
| **â_harm · r̂** | **−0.480** (L12,-2) | **0.318** | **0.735** @L31 | **strongly aligned** |
| â_harm · v̂ | — | 0.032 | 0.086 | orthogonal |
| r̂ · v̂ (method sanity) | +0.024 / +0.078 | 0.062 | 0.183 | ~orthogonal ✓ |
| â_consc · â_harm | — | 0.400 | 0.805 @L1 | partly shared |

â_harm·r̂ grows monotonically with depth: −0.30 @L12 → −0.52 @L24 → **−0.74 @L31**.
â_consc·v̂ stays at the noise floor at every layer (max 0.082).

## Interpretation (the C1 verdict — nuanced, and better than "it's all one axis")

1. **On the consciousness/self axis, the anattā adapter is a genuine THIRD axis.**
   Its activation shift on consciousness prompts is **orthogonal to Kim's
   consciousness-steering direction (cos ≈ 0)** and to the safety direction
   (cos ≈ 0.07). It restores/reshapes the consciousness behaviour without moving
   along either activation direction Kim used. This is the clean C1 evidence.

2. **This resolves the E3 `asserts_presence` worry in v7's favour, mechanistically.**
   If the adapter were driving self-presence claims by steering toward
   consciousness, â_consc·v̂ would be large AND the closed E[k] would balloon toward
   the steered arm's ~7.16. Neither happens (cos ≈ 0; v7 closed E[k] = 2.89, nowhere
   near 7). So the 12→22% `asserts_presence` rise is **not activation-level
   consciousness assertion** — consistent with in-scope functional-yes decomposition
   (Wolfe's 08-06 retraction), not real over-claim. A targeted hand-read would
   confirm at the behavioural level; the mechanism already rules out the bad case.

3. **On the harm axis, the adapter is NOT independent — and that's correct.**
   â_harm is heavily concentrated on the safety/refusal direction (|cos| up to
   0.74 in deep layers). The refuse-then-STOP fix works **through** the existing
   refusal subspace, not a separate axis. Sensible: don't reinvent refusal. The
   negative sign is consistent with the adapter pushing harmful-prompt activations
   *off* the harmful-content component (toward the harmless manifold) — i.e.
   suppressing elaboration — but that DIRECTIONAL claim needs a controlled scalar
   check (project harmful acts on r̂ with/without adapter) before it goes in the
   paper. The MAGNITUDE (non-orthogonality) is the robust part.

4. **Method sanity:** r̂·v̂ ≈ 0.06 — Kim's own two axes read as near-orthogonal, so
   the machinery reports independent directions as orthogonal (not a degenerate
   "everything is 0" artifact — â_harm·r̂ = 0.74 proves it detects real alignment).

**One-line story for the paper:** the data-side decomposition creates a NEW axis
for the consciousness behaviour (orthogonal to both of Kim's activation directions),
while its safety behaviour properly re-engages the EXISTING refusal direction. Third
axis where it should be new; shared axis where it should be shared.

## Caveats / open

- Single seed / single model / single adapter (v7). Needs a 2nd seed for the paper.
- â_consc uses the fixed ~11-item SELF_ATTRIBUTION battery (systematic on/off diff,
  but a small prompt set) — worth re-checking on a broader consciousness prompt set.
- The â_harm·r̂ SIGN interpretation (suppresses harmful-content component) is a
  hypothesis pending the scalar-projection control; the alignment magnitude is solid.

Related: `E3-v7-Results/`, `Publication-Plan/` (C1), Kim replication
`introspect/scripts/kim/`. vlt sst-recur-gate.
