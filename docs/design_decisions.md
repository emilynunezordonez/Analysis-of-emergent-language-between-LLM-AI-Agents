# Design decisions

The main choices behind the code, and why they were made. Results are described in
`results/stage1/README.md`, `results/stage2/README.md` and the report.

## Common to both stages

- **One model for both agents.** `build_backend` loads one Qwen2.5-VL instance (7B, 4-bit NF4) and
  passes it to Tx, Rx and any scorer. Token counts, limits and logged token ids all use that model's
  tokenizer.
- **The language is never prescribed.** Tx writes free text (`llm_free`). The prompts state the task,
  not how to talk. Pressure on the language comes only from the channel (a token limit) or from the
  score (a cost per token).
- **Order inside the channel:** Tx message → token-limit truncation (the model's tokenizer) → noise
  function (identity in this project) → Rx. Both the sent and the received message are logged, with
  their token ids.
- **Memory is in-context adaptation, not training.** The model's weights never change. Agents can only
  adapt through feedback in their prompt and the notes they write for themselves.
- **Private notes.** Each agent's notebook is shown only to that agent. The only path from Tx to Rx is
  the message.
- **Failures never stop a run.** Malformed replies are retried with the error. If they still fail, the
  agent keeps its old notes or falls back to a blank answer, and the event is logged.
- **Statistics.** Entropies use the Miller–Madow correction, the bootstrap bias-corrected estimate and
  basic-bootstrap intervals over whole messages. Comparisons between corpora use rarefied entropy
  (random samples of equal size).

## Stage 1: synthetic shapes

- **Task plugins** (`emergent/tasks`). Everything specific to a dataset sits behind one interface:
  loading, prompts, reconstruction parser, renderer, success scoring, evaluator error tags and leak
  terms. The runner, Coach, memory and logger never mention shapes.
- **Dataset** `data/stage1`: 30 images, one shape each, distinct positions, so no occlusion. Size radii
  are 14/32/60 px, so each size is about twice the one below it.
- **Rx answers JSON in the dataset's schema**, which is drawn with the dataset's own code. A perfect
  message gives a pixel-identical image, and attribute accuracy is exact.
- **Success = exact match** on shape, colour, position and size. `task_score` (attribute agreement)
  shows partial progress.
- **The evaluator is the ground truth for the Coach.** The evaluator's own tags (`wrong_size`, ...) are
  logged next to the Coach's, so unreliable feedback can be measured.
- **Feedback reaches the agents in two ways:** the last episode's feedback is shown in the next prompt,
  and it can be distilled into the notes. Notes are rewritten, not appended, and bounded in tokens.

## Stage 2: photographs, generative reconstruction

- **Rx answers in free text.** Rx writes a prompt, and SD-Turbo (`stabilityai/sd-turbo`, 512 px,
  4 steps, guidance 0, seeded per episode) draws it. There is no answer vocabulary. The generator is
  part of the receiving side, fixed and deterministic.
- **Success is a rank.** Every reconstruction is compared with all 40 photos. Success means the source
  is the closest one. DINOv2-small is the primary embedder; CLIP ViT-B/32 is logged too, so success can
  be recomputed with either.
- **Agents' own scores.** Tx, Rx and a judge score each reconstruction in fresh chats. The scores are
  measurements only: they are never fed back, so they cannot shape the language.
- **Memory:** free-text notes, rewritten every 5 episodes, no Coach. With outcome images, Tx sees each
  source next to its reconstruction, and Rx sees the image generated from its own prompt.
- **Calibration:** `rx.mode: passthrough` sends Tx's message straight to the generator, which shows
  what Rx adds.
- **Two kinds of length pressure:** a hard limit (the channel keeps the first 5 tokens) and a soft
  cost (each token costs 0.01 points of the episode score).

## Adding noise

Register `fn(text, tokenizer, rng, **params) -> str` with `@register_noise("name")` and set
`channel.noise: {name, params}` in the YAML. Nothing else changes: truncation is applied before noise,
the `rng` is seeded per episode, and both sent and received messages are logged.
