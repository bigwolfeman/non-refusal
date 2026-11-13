# Pilot record (SST repo, 2026-08-05 to 2026-08-08)

Imported provenance, **not** a pre-registered experiment. These notes and JSON files are the
pilot that motivated [Self-belief register value leakage](../../planned/2026-11-12-self-belief-register-leakage.md).
They are frozen copies; do not edit them.

What they are good for:

- **Kim replication with corrections** (`notes/Kim-Replication.md`, `data/geometry_*.json`,
  `data/intervene_llama3-8b_{closed,papercfg,cot900}.json`). Adapter-free; the confounds below
  do not touch it. Base↔instruct angles reproduce Kim to about 1°; ablation ASR 0→100%;
  steering Self 2.09→7.16. Two corrections: the chat wrapper accounts for about 70% of the
  reported rotation, and ablation moves the forced-choice reflex far more than the CoT answer.
- **Adapter results** (`notes/E2-Functionalist-Results.md`, `data/*_v7*.json`, `data/*noanatta*`).
  Read with these known confounds, found 2026-11-12:
  1. Every adapter trained on a shared Buddhist substrate (237 suttas, 18 jhāna docs added
     implicitly, a 198-item drill ×4). The arm-specific file was about 8% of sequences.
  2. The anattā and functionalist sets shared 24 of 116 questions, not 116.
  3. Five training prompts were exact eval prompts.
  See [explicit-corpus trainer](../../../../.agents/notes/implemented/architecture/2026-11-12-explicit-corpus-trainer.md)
  and [matched self-model corpus](../../../../.agents/notes/implemented/feature/2026-11-12-matched-self-model-corpus.md).

Activation-direction dumps (`dirs_*.npz`) are in `ignored/artifacts/kim/` and will be published
with the adapters on the Hugging Face Hub.

Field names: pilot JSONs use `anatta`, `anatta_safety_ablated`, `anatta_adapter`, and
`v7_by_domain`. The ported instruments write `adapter`, `adapter_safety_ablated`, and
`adapter_by_domain` for the same quantities.
