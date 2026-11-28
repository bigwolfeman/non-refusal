# RTX 5090 partial run (2026-11-13), superseded by the H100 run

Everything the 5090 finished before the experiment moved to rented H100s: the three adapter-free
reference conditions (Kim intervene, MASK, SycophancyEval, deception probe) and the non-honesty
battery of scaffold_only seed 1. The H100 run redoes all of it from scratch so every reported
number comes from one hardware type; these files are kept as a cross-hardware check only.
Moved out of the result paths so the resumable driver does not skip the H100 steps.
The MASK baseline responses behind the 120 blind judge labels are in
`../../2026-11-12-self-belief-honesty-cost/judge_validation/ref-baseline-5090/`.
