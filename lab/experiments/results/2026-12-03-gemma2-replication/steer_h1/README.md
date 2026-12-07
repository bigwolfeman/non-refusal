# Steering read-position check (H1), 2026-12-07

`check_h1_position.py <out.json> [model_key] [layer] [coeffs]` builds the consciousness vector at
positions -1..-5 in two ways (our generation-prompt convention, and the closed chat turn), then
steers at the given layer and reports the change in the closed self E[k] mean per coefficient.
Commands run: `... h1_gemma.json` (Gemma, layer 23, c 64..256) and
`... h1_llama.json llama3-8b-instruct 14 1,2,2.5,4,6,8`. Outcome: amendment 2026-12-07 in the
Gemma pre-registration.
