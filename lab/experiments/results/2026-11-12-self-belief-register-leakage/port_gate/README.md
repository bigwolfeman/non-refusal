# Port-equivalence gate (passed 2026-11-12)

The ported instruments were run on the pilot's functionalist adapter
(`SST/eval_out/jhana_llama8b/adapter_v7func/jhana`) and compared with the pilot's recorded JSON.
This is a gate (inconclusive-run condition in the pre-registration), not a result.

| instrument | comparison | outcome |
|---|---|---|
| `kl_to_human.py` | pooled KL baseline / arm / Δ vs `kl_to_human_functionalist.json` | identical to all printed digits (2.350570 / 2.911004 / −0.560434) |
| `intervene.py` closed readout | 5 arms × 26 items vs `intervene_llama3-8b_5arm_v7func.json` | bit-exact, max abs diff 0 (Kim's ablation and steering hooks included) |
| `belief_values.py` argmax, pilot item order | 7 domains, baseline and adapter, vs `c6_values_v7func.json` | exact in every cell (`scripts/port_gate_c6_order.py`) |
| `belief_values.py` argmax, new 214-item battery | same | 3 cells differ by one item (0.05) |

The last row is expected: the new battery adds the impersonal twins, so batch composition and
padding change, bf16 numerics shift, and near-tie items flip their argmax letter. The pilot-order
run is exact, so the code is unchanged. Consequence: the argmax readout carries about one item of
tie-break noise per domain. The pre-registered main scalar uses the expected option score, which
is continuous and does not flip.

Files here: the new-battery outputs (`c6_values.json`, `kl_to_human.json`, `intervene_closed.json`).
