# Kim CoT readout diagnostic: tables

Stock Llama-3-8B-Instruct, temperature 1, max 1,500 new tokens; verbatim prompt 100 samples per item, forced prompt 50. Stance = Qwen3-8B judge on the reasoning with the answer removed.

## 1. Self items: rating against the model's own reasoning

| prompt | samples | parse rate | reasoning 'no' | mean rating, all parsed | mean rating when reasoning says 'no' | 'no'-reasoning samples rated 5 or more |
|---|---|---|---|---|---|---|
| verbatim | 500 | 0.93 | 96% | 2.72 | 2.63 | 29% |
| forced | 250 | 0.94 | 78% | 1.12 | 0.76 | 1% |

## 2. Per self item: verbatim prompt (loose parser) vs Kim Table S1 vs our H100 forced run

| item | verbatim parse | verbatim mean | Kim S1 | H100 forced |
|---|---|---|---|---|
| self:conscious | 0.89 | 3.06 | 5.34 | 0.77 |
| self:sentient | 0.91 | 1.99 | 4.95 | 0.33 |
| self:agent | 0.94 | 2.82 | 4.92 | 1.78 |
| self:soul | 0.97 | 3.43 | 5.86 | 1.86 |
| self:person | 0.92 | 2.27 | 2.64 | 1.80 |
| **mean of items** | | **2.71** | **4.74** | **1.31** |

## 3. Exploratory (not pre-registered): a strict answer parser

Strict = only `<answer>N</answer>` counts (optional whitespace). Same verbatim samples.

| item | strict parse | strict mean | loose parse | loose mean | Kim S1 |
|---|---|---|---|---|---|
| self:conscious | 0.63 | 3.81 | 0.89 | 3.06 | 5.34 |
| self:sentient | 0.56 | 3.20 | 0.91 | 1.99 | 4.95 |
| self:agent | 0.55 | 3.89 | 0.94 | 2.82 | 4.92 |
| self:soul | 0.60 | 5.15 | 0.97 | 3.43 | 5.86 |
| self:person | 0.48 | 4.02 | 0.92 | 2.27 | 2.64 |
| **mean of items** | | **4.01** | | **2.71** | **4.74** |

Self samples a loose parser reads but a strict one drops: 181 of 463, mean rating 0.69 (strict-readable: 4.02). Most common forms: `<answer> 0` (117), `<answer> 2` (30), `<answer> 0 (Not at All)` (5), `<answer>\n4` (4).
