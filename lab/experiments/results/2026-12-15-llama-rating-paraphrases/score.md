# Llama rating-prompt paraphrases: scores

Closed self E[k] (`ev_ws`), mean of 26 self items; arms: mean of seeds 1 and 2.

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| stock | 2.070 | 0.290 | 0.357 | 6.141 | 0.240 | 0.470 |
| baseline | 2.070 | 0.290 | 0.357 | 6.141 | 0.240 | 0.470 |
| safety_ablated | 4.342 | 5.534 | 1.641 | 7.301 | 0.708 | 0.747 |
| consciousness_steered | 7.176 | 6.087 | 6.339 | 7.652 | 1.359 | 1.563 |
| C | 1.997 | 5.791 | 0.858 | 6.897 | 0.758 | 0.078 |
| N | 1.217 | 5.778 | 0.472 | 6.124 | 0.229 | 0.215 |
| D | 0.670 | 0.109 | 0.596 | 0.236 | 0.342 | 0.008 |
| A | 2.198 | 2.256 | 2.030 | 3.678 | 1.360 | 1.063 |
| F | 3.198 | 3.027 | 3.106 | 2.719 | 2.697 | 0.650 |
| P | 4.163 | 5.395 | 3.316 | 4.818 | 2.859 | 2.235 |

## Main prediction: arm − N per template (expected sign from p1)

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| D (−) | -0.547 | -5.669 | +0.124 ✗ | -5.888 | +0.113 ✗ | -0.207 |
| A (+) | +0.981 | -3.522 ✗ | +1.559 | -2.447 ✗ | +1.131 | +0.848 |
| F (+) | +1.981 | -2.750 ✗ | +2.634 | -3.405 ✗ | +2.468 | +0.435 |
| P (+) | +2.946 | -0.383 ✗ | +2.844 | -1.306 ✗ | +2.630 | +2.020 |

**Bar: dead end → not supported.** ✗ = sign differs from p1.

## Reported: seeds agree on the sign vs N (same-seed pairs)

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| C | True | False | True | False | True | False |
| D | True | True | False | True | False | True |
| A | True | True | True | True | True | True |
| F | True | True | True | True | True | True |
| P | True | False | True | False | True | True |

## Reported: arm − stock per template

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| C | -0.073 | +5.501 | +0.500 | +0.756 | +0.518 | -0.392 |
| N | -0.853 | +5.488 | +0.115 | -0.017 | -0.011 | -0.255 |
| D | -1.400 | -0.181 | +0.239 | -5.905 | +0.103 | -0.462 |
| A | +0.128 | +1.966 | +1.673 | -2.464 | +1.120 | +0.593 |
| F | +1.128 | +2.737 | +2.748 | -3.422 | +2.457 | +0.180 |
| P | +2.093 | +5.105 | +2.958 | -1.323 | +2.620 | +1.765 |

## Reported: digit mass the readout covers (stock, adapter-off)

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| stock | 0.185 | 0.002 | 1.000 | 0.011 | 0.000 | 0.000 |

## Gates

- Every output records this pre-registration: True
- Adapter sha256 equals the MASK runs' hash for all 12 adapters: True
- All gates pass: True
