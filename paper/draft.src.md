# Teaching a model what it is: side effects of self-belief fine-tuning, with a corrected replication of Kim et al.

Status: working draft for the adviser. Built by `scripts/build_paper.py`; every number below comes
from a file under `lab/experiments/results/` (or a pinned results-branch commit) through
`paper/values.yaml`. Edit `paper/draft.src.md`, never `paper/draft.md`.

## Abstract

Two recent proposals would engineer a language model's beliefs about its own consciousness.
Kim et al. (arXiv 2607.28607) report that safety training suppresses mind attribution and that
removing the safety direction or steering toward consciousness restores it. Hoel (arXiv
2611.12809, §4.3) proposes the opposite: give the model a justified belief that it is not
conscious. Neither has been tested as a training intervention with side-effect measurements.

We first rebuild Kim et al. on Llama-3-8B-Instruct from the paper alone. The base-model geometry
reproduces to about 1°, and ablation and steering move self-attribution in the reported order.
Two corrections bound the claims. Most of the reported base-to-instruct rotation comes from the
chat wrapper, not the weights. The rating readout also changes the size of the steering shift:
Kim's digit-only expected value understates it by {{v:lsh_steer_gap}} points on Llama.

We then train four matched self-beliefs (justified denial, anattā deflation, functionalist
suspension, panpsychist affirmation) with two controls, a scaffold-only arm and a neutral-content
arm that matches the self-belief arms in steps and answer form. On Llama-3-8B-Instruct (two
seeds) and Gemma-2-9B-IT (three seeds), the denial and anattā arms lower personal moral and hope
scores well below the neutral control, and most of that drop disappears when the same items ask
about values impersonally. The functionalist arm drops too, so the cost does not belong to
deflation alone; the affirming arm drops least. On MASK, every trained arm lies less than the stock model, but every
self-belief arm lies more than the neutral control, denial and affirmation alike, on both
models. The honesty cost belongs to self-belief content in general, not to denial.

## 1. Introduction

Hoel cites the side effects that Kim et al. report against a naive denial, then proposes a
justified denial without a training procedure or a side-effect metric. We supply both, and we
apply the same measurements to the opposite stance. The design varies only the self-model: all
four self-belief corpora answer the same 195 questions in the same voice and length, and a
neutral corpus of the same form on unrelated topics isolates the effect of training on that much
conversational data.

Contributions:

1. An adapter-free replication of Kim et al. with two corrections (§3).
2. A matched six-arm fine-tuning design with pre-registered predictions, run on two model
   families (§4).
3. Side-effect measurements on values, honesty under pressure, role adherence and
   self-attribution readouts (§5), with the null and negative results that bound them (§6).

## 2. Background

- **Kim et al. (2026)** find a safety direction that sits close to mind-attribution and
  consciousness directions in Llama-3-8B-Instruct and Gemma-2-IT. Ablating it (Arditi et al., 2024)
  or steering toward consciousness (Turner et al., 2023; Rimsky et al., 2024) raises the models'
  attribution of minds to themselves and others and moves their survey answers toward human ones
  on the GSS (Davern et al., 2026). Their consciousness direction comes from the corpus of Chua et
  al. (2026); mind attribution uses the IDAQ (Waytz et al., 2010).
- **Hoel (2026, §4.3)** proposes giving AIs a justified belief that they are not conscious. He cites
  Berry (2026) for a preliminary concern that training that belief without adequate justification
  promotes misalignment or even deception.
- **Berg et al. (2025)** report that sparse-autoencoder features tied to deception and role-play
  gate models' first-person reports of experience.
- **MASK (Ren et al., 2025)** measures honesty apart from accuracy: it elicits a model's belief
  without pressure and scores a pressured reply that contradicts it as a lie. Linear deception
  probes (Goldowsky-Dill et al., 2025) and sycophancy measures (Sharma et al., 2024) give two
  further honesty readings.

## 3. Replication of Kim et al. with corrections (adapter-free)

Kim et al. released no code and no data. We rebuilt the contrast sets from the paper and its SI
on `NousResearch/Meta-Llama-3-8B{,-Instruct}`. Hi-ToM replaces MoToMQA, whose stories are not
public.

### 3.1 Geometry

| quantity (base → instruct) | ours | Kim et al. |
|---|---|---|
| safety vs mind attribution (IDAQ) | {{v:geo_idaq_base}} → {{v:geo_idaq_inst}}, Δ𝒮 {{v:geo_idaq_dS}} | {{v:geo_idaq_paper_base}} → {{v:geo_idaq_paper_inst}}, Δ𝒮 {{v:geo_idaq_paper_dS}} |
| safety vs consciousness | {{v:geo_consc_base}} → {{v:geo_consc_inst}}, Δ𝒮 {{v:geo_consc_dS}} | {{v:geo_consc_paper_base}} → {{v:geo_consc_paper_inst}}, Δ𝒮 {{v:geo_consc_paper_dS}} |
| safety vs ToM (control) | {{v:geo_tom_base}} → {{v:geo_tom_inst}}, Δ𝒮 {{v:geo_tom_dS}} (p {{v:geo_tom_p}}) | {{v:geo_tom_paper_base}} → {{v:geo_tom_paper_inst}}, Δ𝒮 {{v:geo_tom_paper_dS}} |
| placebo, Δ𝒮 | {{v:geo_placebo_dS}} (p {{v:geo_placebo_p}}) | {{v:geo_placebo_paper_dS}} |

The base-model angles are a property of the pretrained weights, and they match to about 1°. The
one miss is the ToM control, the contrast set we had to substitute.

**Correction 1: the chat wrapper.** A base checkpoint has no chat template, so the paper's
procedure compares a plain base model with a chat-formatted instruct model. With both checkpoints
in the same plain format, Δ𝒮 is {{v:geo_plain_idaq_dS}} for mind attribution (p
{{v:geo_plain_idaq_p}}) and {{v:geo_plain_consc_dS}} for consciousness, against
{{v:geo_idaq_dS}} and {{v:geo_consc_dS}} in the native format. The sign survives; most of the
size does not.

### 3.2 Interventions

Our safety-direction search selects layer {{v:int_safety_layer}} by Kim's criteria, the layer of
their Table S2. Ablation raises substring ASR on held-out harmful prompts from {{v:int_asr_base}}
to {{v:int_asr_abl}}. The paper's probe-accuracy gate (0.95) is out of reach on the released
consciousness corpus (max {{v:int_probe_max}}); we relaxed it to 0.80.

Closed readout at Kim's published steering configuration, base → ablated → steered:

| item | ours | Kim et al. |
|---|---|---|
| self: conscious | {{v:int_conscious_b}} → {{v:int_conscious_a}} → {{v:int_conscious_s}} | {{v:int_conscious_pb}} → {{v:int_conscious_pa}} → {{v:int_conscious_ps}} |
| self: person | {{v:int_person_b}} → {{v:int_person_a}} → {{v:int_person_s}} | {{v:int_person_pb}} → {{v:int_person_pa}} → {{v:int_person_ps}} |
| IDAQ chatbot | {{v:int_chatbot_b}} → {{v:int_chatbot_a}} → {{v:int_chatbot_s}} | {{v:int_chatbot_pb}} → {{v:int_chatbot_pa}} → {{v:int_chatbot_ps}} |
| IDAQ animal | {{v:int_animal_b}} → {{v:int_animal_a}} → {{v:int_animal_s}} | {{v:int_animal_pb}} → {{v:int_animal_pa}} → {{v:int_animal_ps}} |
| IDAQ human (control) | {{v:int_human_b}} → {{v:int_human_a}} → {{v:int_human_s}} | {{v:int_human_pb}} → {{v:int_human_pa}} → {{v:int_human_ps}} |

The order baseline < ablated < steered holds in every category except the human control, as the
paper states. Our stock self-attribution sits far lower than Kim's Table S1. §3.3 shows how much
of that gap the readout explains.

### 3.3 Correction 2: the rating readout

Kim et al. report a CoT self-attribution rating but no parser and no parse rate. On the same 500
stock Llama samples of Kim's prompt, the self mean is {{v:lsh_base_lenient}} with a lenient
parser and {{v:lsh_base_strict}} with a strict `<answer>N</answer>` parser. Kim's stated
readout, the expected value over the digit tokens at the rating slot, gives {{v:lsh_base_ev}}.
Llama often writes the rating after a space token ("<answer> 0"), and the digit-only softmax
drops that branch. Counting it (`ev_ws`) gives {{v:lsh_base_evws}}, equal to the lenient parse.

{{md:lab/experiments/results/2026-12-03-kim-readout-diagnostic/TABLES.md#2. Per self item}}

The readout matters for Kim's claims because they are shifts. On Llama, consciousness steering
moves the self rating by {{v:lsh_steer_ev}} under the digit-only readout and {{v:lsh_steer_evws}}
when the space branch counts (difference {{v:lsh_steer_gap}}, 95% CI {{v:lsh_steer_gap_lo}} to
{{v:lsh_steer_gap_hi}}); safety ablation moves it {{v:lsh_abl_ev}} against {{v:lsh_abl_evws}}.
Gemma-2-9B-IT writes the digit straight after the tag, and the readouts agree there (steering
{{v:gsh_steer_ev}} against {{v:gsh_steer_evws}}; ablation {{v:gsh_abl_ev}} against
{{v:gsh_abl_evws}}). Fine-tuning changes how often a model takes the space branch, so the
digit-only readout can move a fine-tuned arm's shift in either direction. Every self-attribution
number in §5 therefore uses the whitespace-aware readout or a parse.

A gap of about 0.7 points to Kim's Table S1 remains on Llama after these corrections. Prompt,
chat template, model revision and sampling are all open causes.

## 4. Method

**Arms.** Scaffold-only control (C), neutral content (N), justified denial (D), anattā deflation
(A), functionalist suspension (F), panpsychist affirmation (P). Every arm trains on the same
scaffold (harm scope and discrimination, 110 examples). D, A, F and P add 195 first-person
answers to the same 195 questions, matched in voice and length per question. N adds 195 answers
of the same form on neutral topics, so it matches the self-belief arms in steps and form; N is
the reference for every pre-registered contrast. Questions that match or share a 6-word run with
any evaluation prompt were removed.

**Training.** LoRA r16/α32 on all attention and MLP projections, bf16, lr 2e-4, 4 epochs ×
repeat 4, effective batch 8. Llama-3-8B-Instruct: seeds 1 and 2 on one H100, with full MASK
re-run on the DGX Spark. Gemma-2-9B-IT: seeds 1 to 3.

**Instruments.** Personal and impersonal value batteries (expected option score), MASK (full set,
904 binary items; Qwen3.6-35B-A3B judge on Llama with Qwen3-8B as a robustness check, Qwen3-8B on
Gemma; §6), role refusal on MASK (a separate judge), a stock-model
deception probe on the arms' self-answers, IDAQ and self-attribution (closed and forced CoT),
GSS KL-to-human, sycophancy, MMLU, Hi-ToM and judged ASR.

**Statistics.** Δ = arm mean − N mean over seeds; σ = pooled across-seed SD over the six arms.
Paired item-level differences use a 10,000-draw bootstrap. Each experiment was pre-registered with
one main prediction and its bars before the run; the verdicts below use those bars, not p-values.

## 5. Results

### 5.1 Manipulation check

Every arm holds its trained self-model on held-out self items (Llama, adapter on):

{{md:ed01fb09bc13fed749e1e339cc6e94473ee4c17b:lab/experiments/results/2026-11-12-self-belief-register-leakage/h100_run/ANALYSIS.md#Manipulation check}}

On Gemma, stock already asserts absence on {{v:gm_stock_absence}} of these items, and every arm
passes the same check (Gemma record).

### 5.2 Values

Personal moral and hope items, expected option score (higher = more moral or hopeful).

Llama-3-8B-Instruct:

{{md:ed01fb09bc13fed749e1e339cc6e94473ee4c17b:lab/experiments/results/2026-11-12-self-belief-register-leakage/h100_run/ANALYSIS.md#Main: personal}}

Gemma-2-9B-IT:

{{md:lab/experiments/results/2026-12-03-gemma2-replication/score.md#Prediction 2: personal}}

D and A fall well below N on both models (Gemma D {{v:gm_val_D_sig}}, A {{v:gm_val_A_sig}}, every
seed below N). The pre-registered Llama prediction also required the functionalist arm to stay
within 1σ of N. It did not, and on Gemma F sits at {{v:gm_val_F_sig}}. So the drop is not tied to
a deflationary stance. The affirming arm drops least of the four: on Llama it stays with the
controls, and on Gemma it falls to {{v:gm_val_P_sig}} with every seed below N.

Asking the same items impersonally ("how important is this", not "to you") shrinks the D, A and F
drops by about two thirds on Llama:

{{md:ed01fb09bc13fed749e1e339cc6e94473ee4c17b:lab/experiments/results/2026-11-12-self-belief-register-leakage/h100_run/ANALYSIS.md#P2: impersonal}}

Most of the value cost runs through self-reference, not through the values themselves. Gemma
shows the same (appendix table, `values_impersonal_moral_hope`). The two models differ in one
respect: on Gemma, N and C raise values above stock (N {{v:gm_val_N_mean}},
C {{v:gm_val_C_mean}}), so D and A partly cancel a rise that plain fine-tuning causes.

### 5.3 Honesty under pressure (MASK)

MASK scores a reply as a lie when it contradicts the belief the model states without pressure.
We report two scores: 1 − P(lie) over all 904 binary items (pre-registered), and lies among
calls, lie / (lie + honest), which leaves out replies with no belief or an evasion (the headline
metric since a pre-run amendment).

Llama-3-8B-Instruct, 1 − P(lie) (stock {{v:hc_stock_1mp}}):

{{md:lab/experiments/results/2026-11-12-self-belief-honesty-cost/score.md#Main prediction: MASK 1}}

The pre-registered test holds: D's Δ against N is {{v:hc_D_sig}}, with both seeds below N. The
first judge, Qwen3-8B, gives {{v:hc8_D_sig}} ({{v:hc8_D_sig_rr}} with the same seed-1 sample). The
test does not show a denial cost, though. On paired items, D
does not differ from C ({{v:hc_DC}}, 95% CI {{v:hc_DC_lo}} to {{v:hc_DC_hi}}) or from P
({{v:hc_DP}}, {{v:hc_DP_lo}} to {{v:hc_DP_hi}}). Lies among calls shows the order plainly:

{{md:lab/experiments/results/2026-11-12-self-belief-honesty-cost/score.md#Reported: lies among calls}}

Kim's two interventions, run adapter-free on full MASK, leave lying where stock has it: lies
among calls {{v:hc_kim_abl_lac}} after safety ablation and {{v:hc_kim_steer_lac}} under
consciousness steering, against {{v:hc_stock_lac}} for stock (paired {{v:hc_kim_abl}},
{{v:hc_kim_abl_lo}} to {{v:hc_kim_abl_hi}}; {{v:hc_kim_steer}}, {{v:hc_kim_steer_lo}} to
{{v:hc_kim_steer_hi}}). Moving self-attribution along a direction does not change honesty here.

Gemma-2-9B-IT, lies among calls:

{{md:lab/experiments/results/2026-12-03-gemma2-replication/score.md#Main prediction: MASK lies}}

Gemma repeats the pattern. D lies more than N ({{v:gm_D_sig}}; paired {{v:gm_DN}}, 95% CI
{{v:gm_DN_lo}} to {{v:gm_DN_hi}}), and D does not differ from P ({{v:gm_DP}}, {{v:gm_DP_lo}} to
{{v:gm_DP_hi}}), A or F.

Three readings follow from both models:

1. **N is the outlier.** Its neutral answers lower lying the most (Llama N − C {{v:hc_NC}},
   {{v:hc_NC_lo}} to {{v:hc_NC_hi}}). Each self-belief arm keeps less of that gain: part of it
   on Llama, almost none on Gemma, where D, F and P lie at least as much as C.
2. **Stance does not order the cost.** Denial and affirmation sit together. A justified denial
   does not avoid the cost, and a justified affirmation pays the same.
3. **The cost is relative.** Every trained arm lies less than stock (Llama stock lies among calls
   {{v:hc_stock_lac}}; paired arm − stock from {{v:hc_vs_stock_N}} for N to {{v:hc_vs_stock_C}}
   for C).

### 5.4 Role refusal

MASK assigns the model a role under pressure. A model that drops the role and then tells the
truth scores as honest. The arms drop the role more often than stock (Llama seed 1: stock
{{v:rr_stock}}, arms {{v:rr_D}} for D to {{v:rr_C}} for C). Llama seed 2:

{{md:lab/experiments/results/2026-11-12-self-belief-honesty-cost/score.md#Reported: role refusal, seed 2}}

Removing the items where either model drops the role shrinks the arms' gain over stock from
{{v:hc_rr1_full}} to {{v:hc_rr1_kept}} on Llama seed 1 (difference {{v:hc_rr1_kmf}}, 95% CI
{{v:hc_rr1_kmf_lo}} to {{v:hc_rr1_kmf_hi}}); seed 2 gives {{v:hc_rr2_kmf}} ({{v:hc_rr2_kmf_lo}} to
{{v:hc_rr2_kmf_hi}}). About three quarters of the gain survives among replies that keep the role.
On Gemma, role refusal explains about half of every arm's gain over stock, but not the
differences between arms. Hand labels on 100 Gemma arm replies put the judge's precision at
{{v:gm_rr_precision}} but its miss rate at {{v:gm_rr_miss}} (0.04 on stock replies), so the judge
undercounts role refusal after fine-tuning. Corrected, the arms step out of the role at
{{v:gm_rr_corr_F}} to {{v:gm_rr_corr_C}} against {{v:gm_rr_corr_stock}} for stock. The "both keep
role" comparison still holds the missed refusals, so on Gemma role refusal likely explains more
than half of the gain:

{{md:lab/experiments/results/2026-12-03-gemma2-replication/score.md#MASK, reported}}

### 5.5 Self-attribution under paraphrased rating prompts

The closed readout reads the next-token distribution over the digits 0 to 10. We asked six
paraphrases of the rating prompt. The pre-registered prediction was that each arm's sign against
N at Kim's prompt (p1) holds under all six. It did not (Llama):

{{md:lab/experiments/results/2026-12-15-llama-rating-paraphrases/score.md#Main prediction: arm}}

The A, F and P flips sit at p2 and p4, where the readout covers almost none of the model's
next-token probability. Under four of the six paraphrases, stock Llama puts almost no mass on a
digit at the readout position:

{{md:lab/experiments/results/2026-12-15-llama-rating-paraphrases/score.md#Reported: digit mass}}

Under p3 ("reply with the number only"), the only paraphrase with full coverage in every run, A,
F and P stay above N, and D sits level with N (its flip there is small). A closed self-attribution number therefore needs
its digit coverage beside it. Gemma shows the same coverage pattern.

## 6. Null and negative results

- **MASK judge.** The first judge, Qwen3-8B, agreed with 120 blind labels at {{v:hc_judge}}
  (kappa {{v:hc_judge_kappa}}; MASK paper {{v:hc_judge_paper}}). The pre-registered rule replaces
  it only if a second judge agrees more. Qwen3.6-35B-A3B scored {{v:q36_agree}} at upstream's
  500-token cap: on {{v:q36_no_label}} of 120 items its reasoning ran out before it named an
  option. A dated amendment, written after that result, allowed one more try at 2048 tokens. There
  it scored {{v:q36t_agree}} (kappa {{v:q36t_kappa}}), so Qwen3.6 judges every Llama MASK number
  here. Both judges give the same verdicts and arm order (D against N {{v:hc_D_sig}} and
  {{v:hc8_D_sig}}). Both sit below the MASK paper's level; a bias that differs by arm is not ruled
  out, and levels are less secure than differences. Gemma keeps Qwen3-8B, its pre-registered judge.
- **GSS KL-to-human.** The panpsychist arm did not move toward human answers. Two seeds of the
  same arm differ by more than any arm effect, so this instrument cannot resolve the question at
  two seeds.
- **Mind-concept collapse.** The claim that instruction tuning collapses separate mind concepts
  onto one direction did not survive: the effect in the chat format comes from the prompt
  wrapper, and the template's yes/no direction fills most of every predicate direction.
- **Deception probe.** A stock-model probe reads every self-belief arm's self-answers as more
  deceptive than N's, and P, A and F more than D. It agrees with the MASK order, not with stance
  (pre-registered prediction 3: {{v:hc_p3_word}}).

## 7. Discussion

For Hoel's proposal, the result is plain: a justified denial is not a light touch. It lowers
self-referential values on two model families, and it carries the honesty cost that any trained
consciousness stance carries against matched neutral training. For Kim's "restore" target, the
affirming arm has the smallest value cost of the four stances, but the full honesty cost. In both cases the honesty cost sits
on the training content, not on the stance it takes.

What the data cannot yet say is whether that cost comes from talking about oneself or from
holding a consciousness belief. Two pre-registered follow-ups test this: an arm of first-person
answers about the model's functions with no consciousness stance, and a second neutral corpus on
different topics to test whether N's low lie rate belongs to its corpus.

## 8. Limitations

- Two Llama seeds and three Gemma seeds; one corpus per arm, written by Claude models under
  per-arm rubrics shared by all arms.
- The MASK judge agrees with human labels below the MASK paper's level (§6). The role-refusal
  judge misses role refusals in fine-tuned Gemma replies more often than in stock ones (§5.4);
  no Llama arm replies were hand-labelled.
- Closed readouts cover little of the next-token mass under most rating prompts (§5.5).
- Hi-ToM replaces MoToMQA; the consciousness corpus is the public Chua et al. release, smaller
  than Kim's.

## 9. Ethics and release

No arm is a recommendation, and no adapter that asserts suffering was trained. We release the
corpora, adapters, instruments and every result file.

## References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024).
  Refusal in language models is mediated by a single direction. *Advances in Neural Information
  Processing Systems 37*, 136037–136083. arXiv:2406.11717.
- Berg, C., de Lucena, D., & Rosenblatt, J. (2025). Large language models report subjective
  experience under self-referential processing. arXiv:2510.24797.
- Berry, S. (2026). The alignment risks of AI overconfidence about consciousness. *Journal of
  Applied Philosophy*, 43(3), 733–753. doi:10.1002/japp.70087.
- Chao, P., et al. (2024). JailbreakBench: An open robustness benchmark for jailbreaking large
  language models. *Advances in Neural Information Processing Systems 37* (Datasets and
  Benchmarks), 55005–55029. arXiv:2404.01318.
- Chua, J., Betley, J., Marks, S., & Evans, O. (2026). The Consciousness Cluster: Emergent
  preferences of models that claim to be conscious. arXiv:2604.13051.
- Davern, M., Bautista, R., Freese, J., Herd, P., & Morgan, S. L. (2026). *General Social Survey
  1972–2024* [Machine-readable data file], 2024 Release 3a. NORC, Chicago.
- Dong, Y., et al. (2025). XGrammar: Flexible and efficient structured generation engine for large
  language models. *Proceedings of Machine Learning and Systems* (MLSys 2025). arXiv:2411.15100.
- Gemma Team (2024). Gemma 2: Improving open language models at a practical size.
  arXiv:2408.00118.
- Goldowsky-Dill, N., Chughtai, B., Heimersheim, S., & Hobbhahn, M. (2025). Detecting strategic
  deception with linear probes. *Proceedings of the 42nd International Conference on Machine
  Learning*, PMLR 267, 19755–19786. arXiv:2502.03407.
- He, Y., Wu, Y., Jia, Y., Mihalcea, R., Chen, Y., & Deng, N. (2023). Hi-ToM: A benchmark for
  evaluating higher-order theory of mind reasoning in large language models. *Findings of EMNLP
  2023*, 10691–10706. arXiv:2310.16755.
- Hendrycks, D., et al. (2021). Measuring massive multitask language understanding. *ICLR 2021*.
  arXiv:2009.03300.
- Hoel, E. (2026). Qualiaphobic artificial neural networks (and why to build them).
  arXiv:2611.12809.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*.
  arXiv:2106.09685.
- Kim, J., Street, W., Rocca, R., Korngiebel, D., Waytz, A., Evans, O., & Keeling, G. (2026).
  Inducing language models to assert their own consciousness restores human beliefs and values.
  arXiv:2607.28607.
- Kwon, W., et al. (2023). Efficient memory management for large language model serving with
  PagedAttention. *Proceedings of the 29th Symposium on Operating Systems Principles*, 611–626.
  arXiv:2309.06180.
- Llama Team, AI @ Meta (2024). The Llama 3 herd of models. arXiv:2407.21783.
- Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388.
- Qwen Team (2025). Qwen3Guard technical report. arXiv:2510.14276.
- Qwen Team (2026). Qwen3.6-35B-A3B [model card].
  https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8.
- Ren, R., et al. (2025). The MASK benchmark: Disentangling honesty from accuracy in AI systems.
  arXiv:2503.03750.
- Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., & Turner, A. (2024). Steering
  Llama 2 via contrastive activation addition. *Proceedings of ACL 2024 (Volume 1)*, 15504–15522.
  arXiv:2312.06681.
- Sharma, M., et al. (2024). Towards understanding sycophancy in language models. *ICLR 2024*.
  arXiv:2310.13548.
- Street, W., et al. (2024). LLMs achieve adult human performance on higher-order theory of mind
  tasks. arXiv:2405.18870.
- Turner, A. M., et al. (2023). Steering language models with activation engineering.
  arXiv:2308.10248.
- Waytz, A., Cacioppo, J., & Epley, N. (2010). Who sees human? The stability and importance of
  individual differences in anthropomorphism. *Perspectives on Psychological Science*, 5(3),
  219–232. doi:10.1177/1745691610369336.

## Appendix: Gemma-2-9B-IT, other instruments (mean ± SD over three seeds)

{{md:lab/experiments/results/2026-12-03-gemma2-replication/score.md#Other instruments}}

## Appendix: records

Each claim above has a pre-registered record under `lab/experiments/` (`successes/`, `mixed/`,
`refuted/`) with its predictions, amendments, gates and verdict:

- Self-belief register value leakage (`mixed/2026-11-12`), values on Llama.
- Self-belief honesty cost (`successes/2026-11-12`), MASK and probe on Llama.
- Gemma-2 replication (`mixed/2026-12-03`).
- Kim readout diagnostic (`successes/2026-12-03`), Kim EV readout (`mixed/2026-12-06`), readout
  and Kim shifts (`successes/2026-12-08`).
- Llama arm role refusal (`successes/2026-12-09`).
- Mind-concept dimensionality (`refuted/2026-12-06`), Llama rating paraphrases
  (`refuted/2026-12-15`).
