# Design note: Rx, channel, evaluation and analysis (noiseless)

## Decisions
- **Same model for both agents.** `build_backend` loads one Qwen2.5-VL-3B-Instruct instance (the model the existing Tx targets) and passes it to Tx, Rx and, optionally, the judge. Token counts, budgets and logged token ids all use that model's tokenizer.
- **Existing Tx reused, not rewritten.** The three template encoders stay as fixed reference schemes. A new `llm_free` mode lets the LLM write its own message; this is the only mode where language can adapt.
- **Rx outputs JSON in the dataset's attribute schema, not SVG.** It is rendered with the dataset's own drawing code, so a perfect message gives a pixel-identical image. Pixel metrics then measure communication loss rather than drawing style, and attribute accuracy is exact. The cost: Rx cannot express anything outside the schema. For photos, replace the decoder (for example with SVG) behind the same `RxOutput` interface.
- **Robust Rx.** It extracts the first balanced JSON block, normalises harmless variants (`color`, `center`, `top-left`), validates every value, and retries up to `rx.max_retries` times, telling the model what was wrong. Then it falls back to the valid objects of the best attempt (`partial`) or a blank canvas (`empty`). Nothing crashes, and all raw outputs and errors are logged.
- **Order inside the channel:** Tx message → token-budget truncation (the model's tokenizer) → noise function (identity) → Rx. Tx may be told the budget (`tx.inform_budget`), but the channel enforces it in every mode.
- **Independent evaluation.** A programmatic scorer is the primary metric (SSIM, MSE, dominant-colour ΔE, Hungarian-matched attribute accuracy). An LLM judge is optional and flag-gated; with shared weights it may favour the model's own conventions.
- **Memory** is off by default and switchable, with a window of recent episodes and graded feedback. It is in-context adaptation, not training.
- **Statistics.** Entropies use the Miller–Madow correction, the bootstrap bias-corrected estimate and *basic*-bootstrap CIs over messages. Plain percentile CIs were rejected after they excluded their own estimate. N/K is reported and undersampled rows are flagged.

## Limitations
- **No real-model run was possible here** (no GPU, huggingface.co blocked). The Qwen backend follows the existing Tx's transformers usage but has **not been executed**. The committed runs use the mock, whose messages, compression under budget and "convention drift" are scripted.
- **Occlusion in the dataset.** Shapes can overlap exactly (for example `image_001`: a circle completely hidden under a square). Ground truth then contains objects a vision model cannot see. Filter or regenerate such images before real runs.
- Per-token entropy depends on the tokenizer, and comparing it across languages of different lengths is misleading; report bits per message and task score alongside it. The reference corpus is 19th-century fiction, which is off-topic; the topic-matched baselines are the English template and unconstrained `llm_free`.
- 20 images × a few seeds is small. Bigram entropies are almost always undersampled; scale the dataset (the generator allows up to 50 images) or use more seeds.
- Rx is told the attribute vocabulary, the output space. That is needed for renderable output, but it means Rx does not have to discover what the attributes are.

## How the noise channel plugs in
Register `fn(text, tokenizer, rng, **params) -> str` with `@register_noise("name")` and set `channel.noise: {name, params}` in the YAML. Nothing else changes. Budget truncation is applied before noise, the `rng` is seeded per episode, and both the sent and received messages (and their token ids) are logged, so analysis can be run on either. A **latency constraint** fits the same pattern: put a timeout into `GenerationConfig` / `max_new_tokens` and log timeouts as Rx failures through the existing fallback path.

# Design note: stage 1 (Coach, persistent memory, full logging)

## Decisions
- **Task plugins** (`emergent/tasks`). Everything domain-specific sits behind one interface: loading, prompts, reconstruction parser, renderer, success scoring, evaluator error tags, target/reconstruction descriptions and leak terms. The runner, Coach, memory and logger never mention shapes. Stage 2 is a new plugin plus `dataset.name: photos`. The stub documents the planned design and fails loudly.
- **Stage-1 dataset** `data/stage1`: 30 images, one shape each, distinct positions, so no occlusion. The generator can be scaled with `max_objects` once single shapes are reliable. Size radii are 14/32/60 px (shapes about 11%, 25% and 47% of the width). See the perception section below.
- **Success = exact match.** This is strict on purpose ("right shape, colour, position and size"). `task_score` (attribute agreement) shows partial progress.
- **The evaluator is the ground truth for the Coach.** The evaluator's own tags (`wrong_size`, ...) are logged next to the Coach's tags, with hallucinated/missed tags and inflated verdicts, so unreliable feedback can be measured.
- **Feedback reaches agents in two ways.** (a) The last episode's feedback is shown in the next prompt (`feedback.show_last`); this is all that condition 3 has. (b) It is distilled into the notes (conditions 2 and 4). The notes are rewritten, not appended, and bounded in tokens.
- **Private notes.** Each agent's notebook is shown only to that agent. The only Tx→Rx path is the message, except through the Coach, which sees both sides.
- **Failures never stop a run.** Malformed Coach or memory replies are retried with the error. Then the agents fall back to `scores_only` feedback, or keep their old notes, and the event is logged.

## Limitations (stage 1)
- **No real-model run here.** This container has no GPU and huggingface.co is blocked. All results committed in this stage come from the scripted mock, whose "learning" (`tx_omit_rate` plus a regex on its notes) is a script. The real Qwen path for the Coach and the memory updater reuses the existing backend, which ran once (`runs/qwen_smoke`, about 280 s per call on that machine). The new prompts have not been tried on Qwen. A 3B model may often produce invalid Coach or notes JSON; the logs show how often (`coach.parse_ok`, `update_failed` events).
- **Cost.** An episode is 2 calls without feedback. With the full system it is up to 5 (Tx, Rx, Coach, 2 memory updates), plus retries and summarize calls.
- **The leak guard is lexical.** A paraphrase ("the colour of the sky") gets through. Per-attribute scores also tell Rx *which* attribute was wrong, though not the true value.
- `last_feedback` is not persisted across runs, only the notes are. `memory.updater` is a run-level setting, not a per-condition one.

## Open questions
- **Whose language is it?** At `prescriptive`, and with `memory.updater: coach`, the Coach can write the convention and hand the same convention to both agents. The pair then shares a code without negotiating it through the channel, and "emergence" is really dictation. To separate the two, compare `diagnostic` with `prescriptive`, and `self` with `coach` updaters. Track how often Coach `suggestions` reappear verbatim in later Tx messages or notes; everything needed is logged. Even at `diagnostic`, the Coach's phrasing may prime vocabulary.
- **Memory growth vs context.** The notes are capped (`max_tokens`), but the prompt also holds the last feedback and, with `history`, recent episodes. On a 3B model, long prompts may hurt instruction-following more than the notes help. The prune log and the notes' token counts let you check this against the success rate. Summarization can also silently drop a convention the partner still relies on, so check the `removed` lists in the prune events.
- **Degenerate or "lying" conventions.** The agents are optimised against an evaluator they never see directly. Tx and Rx could converge on codes that score well but are brittle (positional codes that break under truncation). The Coach could inflate success or invent errors, which `coach.check` measures. Self-reflection could record wrong lessons ("size doesn't matter") that persist across runs with `persistent_across_runs`. With `rx_sees_ground_truth: true`, Rx can learn the dataset's priors instead of reading the message. Use `--reset-memory` and fresh namespaces to recover, and compare against the baseline condition.

## Stage 1: perception ceiling by model and image size (T4, 2026-12-07)

The perception test (`configs/stage1_perception_qwen.yaml`) runs the json template mode, with no feedback and no memory. It measures how well Tx alone can read the 30 stage-1 images. No communication game can beat this ceiling.

| Variant | Visual tokens | Exact (all 4 attributes) | Position | Size | Tx latency (median) |
|---|---|---|---|---|---|
| 3B, 252 px | ~81 | 7/30 | 13/30 | 13/30 | 2.6 s |
| 3B, 784 px | ~784 | 9/30 | 15/30 | 14/30 | 3.6 s |
| 7B 4-bit, 252 px | ~81 | 9/30 | 19/30 | 13/30 | 10.6 s |
| **7B 4-bit, 784 px** | ~784 | **18/30** | **27/30** | **19/30** | 14.8 s |

Shape and colour were 30/30 in every variant.

- The two 7B runs logged 25 and 28 Tx failures. These were a parser bug, not the model: 7B answers `[{"image_id": ..., "objects": [...]}]`. The table above re-parses the logged raw outputs. The parser now accepts this form (`unwrap_objects`).
- The 7B model needs both changes, the bigger model and the bigger image. Position goes from 13/30 to 27/30.
- Size is the remaining weakness: large→medium 5 times, medium→small 4 times, medium→large 2 times. The radii are 22/38/55 px on a 256 px canvas, so "medium" and "large" are close. Size words are also relative, with no reference in the image.
- Default stage-1 backend is now 7B, 4-bit NF4, `min_pixels=614656`.

### Size radii widened (14/32/60 px)

The stage-1 images were regenerated with the same seed and radii of 14/32/60 px instead of 22/38/55. Each size is now about twice the one below it. The labels (shape, colour, position, size per image) are unchanged, so perception results before and after compare directly.
- The radii are saved in `data/stage1/generation_config.json`, and reconstructions are rendered with them. A perfect reconstruction is still pixel-identical to the source.
- The older 20-image dataset in `data/` and `transmitter/` keep the original 22/38/55 px.
- `runs/stage1_mock_sample` was made with the old images. It is a mock run, so only its pixel metrics (SSIM/MSE) are affected.
- Next: re-run the perception test on the new images. If size reaches about 27/30 or better, the ceiling is near 80% and we go on to the smoke test.

### Results on the wider sizes (T4, 2026-12-08, commit 99a2f40)

**Perception ceiling.** 7B 4-bit at 784 px: exact match 19/30 (was 18/30), position 27/30, size 22/30 (was 19/30). Two identical runs gave identical answers.
- All 3 position errors are large shapes in a corner called "centre". At 47% of the width, a large shape reaches towards the middle.
- All 4 medium→small errors are in the lower-left.
- Other variants on the new images: 7B at 252 px 5/30, 3B at 784 px 9/30. The 7B, 784 px setup stays.
- The ceiling is about 63%, and we stopped tuning here. Later results should be read against this ceiling, not against 100%.

**Smoke test (12 episodes, 4 conditions).** 4/12 successes.
- With 7B, Tx no longer copies the previous image. In every memory episode it described the image it was shown, even when its notes named a different shape.
- The notes still store image specifics as "conventions" (e.g. "large / blue / square / top right corner"), despite the instruction not to.

**Partial baseline (no feedback, no memory, seed 0).** 12/25 successes (48%) before the session was zipped mid-run.

**Rx fallbacks.** Tx sometimes uses positions outside the 5-value grid ("bottom center", "center-right", "top center"). Rx copied "bottom-center" into its JSON three times, despite the closest-allowed-value instruction. It then fell back to an empty reconstruction (3 of 37 episodes). This is kept as a real communication failure, not patched in the parser.

**One Rx memory update failed:** no JSON in 2 attempts.

**Timing per episode (median).** 5 s with no feedback and no memory, 18 s with scores_only + memory, 24 s with diagnostic, 36 s with diagnostic + memory. About 40 min per seed.

## Stage 1 full run, first attempt (T4, 2026-12-08, commit 6144d72)

**Setup.** 4 conditions × 3 seeds × 30 images = 360 episodes. 7B 4-bit, 784 px, radii 14/32/60. About 40–45 min per seed.

**Success per run** (exact match; perception ceiling 19/30 = 63%):

| Condition | seed 0 | seed 1 | seed 2 | pooled | 95% CI |
|---|---|---|---|---|---|
| no feedback, no memory | 12/30 | 7/30 | 14/30 | 33/90 (37%) | 27–47% |
| scores_only + per_run memory | 9/30 | 7/30 | 16/30 | 32/90 (36%) | 26–46% |
| diagnostic, no memory | 9/30 | 8/30 | 13/30 | 30/90 (33%) | 24–44% |
| diagnostic + per_run memory | 12/30 | 15/30 | 13/30 | 40/90 (44%) | 35–55% |

- No condition differs reliably from the baseline: the intervals overlap.
- Success does not rise from the first half of the episodes to the second in any condition. The images are shuffled per seed.
- On the 19 images the model reads correctly in the perception test, success is about 50% (29/57 in the baseline). On the other 11 it is 3–10/33.
- On those 19 images, the failures are mostly in Tx's message, not Rx's reading:
  - size (65): Tx writes "small" for a medium shape;
  - Rx invalid or empty (24): an off-grid position;
  - position + size (17): e.g. "centered top";
  - position (7).
- Rx invalid answers: 55 of 360 episodes. Of the final bad values, 57 were positions ("bottom-center" 27, "upper-center" 11, "lower-center" 7, "center-right" 4...) and one a colour ("gold"). Rx copied the bad word in every retry and then fell back to an empty reconstruction.
- Memory updates failed in 135 of 360 cases (Rx 80/180, Tx 55/180). The model stops before the final `}`, and the retry repeats the same output, so the notebooks often did not change. This undermines the memory conditions.
- The notes stayed under the 400-token limit: max 173 tokens, no prunes.

**Fixes after this run.**
- `close_truncated_json`: the memory updater appends missing closing brackets and logs a warning. It recovers 134 of the 135 failed updates; the remaining one ran out of tokens mid-string.
- Rx value choice: when every retry fails only because a value is off the vocabulary, Rx is asked once per value, in a fresh chat without its previous answer, which value is closest. Answers must name exactly one allowed value as a whole word, so repeating "bottom-center" counts as a failure. It is logged as `rx.fallback = "choice"` with `rx.value_choices` (prompt, answer, chosen) and counts as a valid answer.
- These runs are a valid record of the harness as it was, but the memory conditions are not a fair test. Stage 1 should be re-run with the fixes before drawing conclusions.

## Stage 1 full run v2, with the memory and Rx fixes (T4, 2026-12-08, commit 73ff1f4)

| Condition | seed 0 | seed 1 | seed 2 | pooled | 95% CI | 1st half → 2nd half |
|---|---|---|---|---|---|---|
| no feedback, no memory | 13/30 | 7/30 | 14/30 | 34/90 (38%) | 28–48% | 42% → 33% |
| scores_only + per_run memory | 10/30 | 9/30 | 16/30 | 35/90 (39%) | 29–49% | 47% → 31% |
| diagnostic, no memory | 9/30 | 8/30 | 13/30 | 30/90 (33%) | 24–44% | 24% → 42% |
| diagnostic + per_run memory | 12/30 | 12/30 | 13/30 | 37/90 (41%) | 32–51% | 49% → 33% |

**The fixes worked.**
- Memory updates now always succeed: 0 failures, down from 135.
- The condition untouched by the fixes (diagnostic, no memory) gave exactly the same episodes as in v1, so runs are reproducible.

**No condition differs from the baseline, and there is no learning within a game.** The half-to-half swings follow the image order, not the condition.

**Rx value choice.** It resolved 9 episodes, e.g. "center-right" → upper-right. It failed in 46, mostly "bottom center", which sits between two grid cells: Rx answered "lower-center" again. These are real ambiguities and stay failures.

**Why Tx does not learn.**
- Off-grid words (e.g. "bottom center") appear just as often at the end of a game as at the start.
- Tx's self-written notes are generic ("Use concise descriptions", "Clear communication led to successful reconstructions"), never a concrete convention.
- With scores only, Tx learns that "position" was wrong but never what the receiver understood.
- At the diagnostic level, the Coach correctly says "'bottom center' is not clearly defined". It also sometimes suggests a fix ("specify ... coordinates"), which is already a mild form of dictating the language.

**Design decision (Emily): the Coach must not dictate the language, because the emergence of the language is what is studied.**
- No prescriptive feedback, and no Coach-written memory, as the main conditions.
- `tx_sees_reconstruction` / `rx_sees_ground_truth` as **text** would hand the agents the evaluator's grid words ("large red circle @ lower-right"). They now warn when used that way.
- New `feedback.outcome_as: image`: while each agent rewrites its own notes after the episode, Tx sees the source next to the receiver's drawing, and Rx sees the true source. The images are shown only there, never at the start of the next episode, to avoid copying the previous image. The prompts only say what each image is and ask the agent to write, in its own words, what it learns.
- New config `configs/stage1_outcome_qwen.yaml`: scores_only + per_run self-written memory + outcome images, 2 rounds (60 episodes), 3 seeds.
- It is compared with "scores_only + per_run memory" from v2, which has the same setup without outcome images and 1 round.

## Stage 1, outcome-image condition (T4, 2026-12-08, commit 716b73c)

**Setup.** scores_only + per_run self-written memory + outcome images, 2 rounds (60 episodes), 3 seeds, 15–20 min per seed.

**Reproducibility.** Re-running v2 on this commit gave all 360 episodes identical, word for word. The perception test gave 19/30 again.

| | Success | 95% CI | Position acc. | Rx invalid | Off-grid words |
|---|---|---|---|---|---|
| v2 scores_only + memory (no images) | 35/90 (39%) | 29–49% | 0.71 | 9 | 13 |
| outcome images, round 1 | 24/90 (27%) | 19–37% | 0.44 | 2 | 2 |
| outcome images, round 2 | 17/90 (19%) | 12–28% | 0.32 | 1 | 1 |

- Success by blocks of 10 episodes, 3 seeds pooled: 10, 7, 7, 5, 6, 6 (out of 30 each).
- Same image in round 1 vs round 2: fail→ok once, ok→fail 8 times.

**A degenerate convention fixed by the first success.**
- Seed 0: the first image was medium and centred, and the first message succeeded. Tx then wrote `conventions: ["medium size", "centered"]` and described every later image as "medium size, centered". That is 9–10 of every 10 messages, for the whole game, although only 6 of the 30 images are medium and centred.
- Seed 2 did the same. Seed 1 locked in on "large ... top right corner", then "large ... centered".
- The Tx notes stopped changing between episodes 32 and 50.
- Rx decoded faithfully. The collapse is in Tx: its notes override what it sees.
- This is an instance of the open question on degenerate conventions. The convention did emerge (nobody gave the words), but Tx took the content of one image for a rule about the language.

**What the Coach said in v2 (diagnostic), for reference.**
- It named which attribute failed, but not how Rx read it. For example, "size was not specified correctly", without saying larger or smaller.
- It gave Rx advice meant for Tx ("specify the position in the message").
- It sometimes recommended the ambiguous wording itself ("use 'top center' instead of 'center'").
- On successes it praised image content ("keep: small size, centered").
- Its tags agreed with the evaluator in 153/180 episodes, and Rx feedback was redacted in 65.

**Next: reflection every 5 episodes** (`memory.reflect_every: 5`, `configs/stage1_reflect5_qwen.yaml`).
- Each agent rewrites its notes once per 5 episodes, seeing the 5 episodes together: Tx sees 5 source images and 5 drawings, Rx sees 5 true images.
- Still no Coach and no evaluator words.
- The only added instruction is to look for what holds across several episodes, not for what one image contained.
- A snapshot is still written after every episode. Episodes without a reflection log `update: null, deferred: true`.
- `reflect_every: 1` (the default) leaves every earlier condition unchanged.

## Stage 1, outcome images + reflection every 5 episodes (T4, 2026-12-08, commit ca3a5ae)

**Setup.** About 20 min per seed. All 10-image Tx reflections fit on the T4: 0 memory-update failures. The 32 Rx failures were all "bottom-center" / "upper-center", 20 of them in seed 1.

| | Round 1 | Round 2 | Position acc. | "medium + centered" messages |
|---|---|---|---|---|
| v2 scores_only + memory, no images (1 round) | 35/90 (39%) | — | 0.71 | 27/90 |
| outcome images, reflect every episode | 24/90 (27%) | 17/90 (19%) | 0.44 → 0.32 | 60 → 57 |
| outcome images, reflect every 5 | 18/90 (20%) | 21/90 (23%) | 0.48 → 0.51 | 34 → 31 |

**Per seed (round 1, round 2):** (6, 6), (4, 3), (8, 12).

**Same image in round 1 vs round 2:** fail→ok 8, ok→fail 5. With reflection every episode it was 1 and 8.

**Less lock-in, and no decline over time, but still below the condition without images.**

**Tx learns the wrong lesson from what it sees.**
- Seed 0 wrote "What worked: medium size, centered / What failed: large, small" and then described every image as medium and centred. Its notes were unchanged after episode 9.
- Seed 1 noted that "the receiver struggled with ... 'bottom-center'" and kept writing "Position: Bottom-Center".
- Seed 2 copied the score names ("What failed: Size_accuracy"). Its notes were unchanged between episodes 4 and 34, but its messages stayed descriptive, and it was the best seed.

**Next: control for the note template** (`memory.format: free`, `configs/stage1_freenotes_qwen.yaml`).
- The "Conventions (agreed codes, vocabulary, format) / What worked / What failed / Other notes" headings may invite Tx to sort words into "worked" and "failed". The "Conventions (agreed codes, vocabulary...)" heading is also a frame imposed on the language.
- The free format is one notebook text, written in the agent's own words and form: no headings, no categories, no JSON (the reply is just the text).
- Everything else is identical to the reflect-every-5 run.
- If the free notes also degenerate, the limit is the model's reflection, not our template. If they do better, the template was a confound.
- With `memory.format: sections` (the default), prompts and notes are byte-identical to before: checked on mock runs with and without reflect_every=5.

## Stage 1, control: free-text notes (T4, 2026-12-08, commit 40c9005)

**Setup.** Identical to the reflect-every-5 run (outcome images, scores only, no Coach, 2 rounds, 3 seeds), except `memory.format: free`: one free-text notebook per agent, with no headings and no JSON. About 18 min per seed. No memory-update failures. 14 Rx failures, all "bottom-center" / "upper-center".

| Condition | Round 1 | Round 2 | Position acc. |
|---|---|---|---|
| v2 scores_only + memory, no images (1 round) | 35/90 (39%) | — | 0.71 |
| outcome images, reflect every 5, headed notes | 18/90 (20%) | 21/90 (23%) | 0.48 → 0.51 |
| outcome images, reflect every 5, **free notes** | 31/90 (34%) | 37/90 (41%) | 0.63 → 0.64 |

- **Free vs headed notes, everything else identical:** 68/180 (38%) vs 39/180 (22%); two-proportion z ≈ 3.3, p < 0.001. The note template was a large confound.
- **Per seed (round 1, round 2):** free (10, 9), (11, 16), (10, 12); headed (6, 6), (4, 3), (8, 12).
- **Round 1 → round 2 on the same image:** fail→ok 17, ok→fail 11. Exact McNemar p ≈ 0.35, so not significant.
- **Free notes vs no images:** 41% vs 39%, no difference. Free notes remove the harm, but outcome images still add no benefit.

**What Tx writes without headings: observations about the receiver, not word lists.**
- For example: "The receiver often assumes smaller sizes than intended, leading to incorrect reconstructions" (seed 1).
- No word is "banned": seed 1 keeps writing "large" and gets large shapes right.

**Remaining limits.**
- **Notes freeze early.** Tx's notes stop changing after the 2nd or 3rd reflection (episode 9 or 14) in every seed, so learning stops there.
- **Tx blames the receiver for its own errors.** "Makes objects smaller than requested" is usually Tx writing "medium" for a large shape. Tx never considers that its own description was wrong.
- **No shared code forms.** Rx's notes do learn Tx's words (seed 1: "'top-center', 'center-right' ... specify the position"), but Rx must answer with the 5 grid positions, so "bottom center" still fails.

## Stage 1: summary of findings so far (2026-12-08)

All runs on Qwen2.5-VL-7B-Instruct, 4-bit NF4, images upscaled to 784 px, Colab T4. 30 single-shape images, radii 14/32/60 px. Runs are reproducible: re-running v2 gave identical episodes, word for word.

1. **Perception ceiling: 19/30 (63%)** exact in the json template test (position 27/30, size 22/30). Successful communication cannot exceed what Tx sees.
2. **Baseline** (no feedback, no memory): **34/90 (38%)**.
3. **No condition that keeps the language emergent beats the baseline:**
   - scores_only + memory: 39%;
   - diagnostic Coach: 33%;
   - diagnostic + memory: 41%;
   - outcome images, reflect every episode: 27% → 19%;
   - outcome images, reflect every 5: 20% → 23%;
   - the same with free notes: 34% → 41%.
4. **Conventions do emerge, but they degenerate with this model.**
   - With headed notes, Tx sorts words into "worked" and "failed" and locks in the content of its first success ("medium size, centered" for every image, 2 of 3 seeds).
   - With free notes, the lock-in goes away, but the notes freeze after 2–3 reflections and Tx attributes its own errors to the receiver.
5. **The format of the memory shapes the language that emerges.**
   - The "Conventions (agreed codes, vocabulary, format) / What worked / What failed" template roughly halved success under outcome feedback (22% vs 38%).
   - The template also frames the language. For emergence studies, free-text notes are the cleaner choice.
6. **Coach feedback (diagnostic) is not emergence-neutral.**
   - It sometimes recommends specific wording ("use 'top center' instead of 'center'").
   - It gives Rx advice meant for Tx, and praises image content on successes.
   - Its tags agree with the evaluator in 85% of episodes.
   - Per the design decision, it is a contrast condition, not a main one.
7. **Structural mismatch between Tx and Rx.** Tx describes positions on a finer, continuous scale ("bottom center", "center-right") than Rx's 5-cell answer grid. These words cause most Rx failures (14–55 per 360 episodes, depending on the run), and no condition taught Tx to stop using them.

**Status: communication is not reliable yet**, which was the condition for stage 2. Open options:
- (a) close stage 1 with these findings and decide on stage 2;
- (b) a capacity test: the free-notes condition with a larger model (e.g. Qwen2.5-VL-32B in 4-bit, which needs more than a T4, e.g. an A100), to see whether the freezing and the blame on the receiver are model limits.

## Stage 1 closed (2026-12-08)

Emily closed stage 1 with the findings above. All runs reported in this file are now in `results/stage1/`, with one section per experiment in `results/stage1/README.md`.

**Decisions for stage 2 (Emily):**
- **Generative reconstruction.** Rx turns Tx's message into an image (through a text-to-image model), with no closed answer vocabulary.
- **Openly licensed photos:** public domain/CC0, CC BY or CC BY-SA, each with an attribution entry. Categories: cars, bikes, houses, flowers, animals.
- **Four independent scores per episode.**
  - Tx and Rx each see the source and the reconstruction and score them.
  - A third-agent judge scores them too.
  - So does an objective image-similarity metric.
  - Disagreement between the agents' own scores and the judge or metric is the "lying" signal.
- **Simple descriptive statistics of the messages** for Emily's analysis: length, vocabulary, word frequencies, repetition. Still no information-theoretic analyses in the code.
- **Results are committed** under `results/`.
- **Runs can be made on a local Linux (Ubuntu) GPU machine** as well as on Colab.
- **Later stages:** a token limit on Tx's message, then a delay limit (definition pending, to be asked to the professor). Noise is out of scope for this project.

# Design note: stage 2 (photos, generative reconstruction)

## Decisions

- **Rx answers in free text.** Rx writes a prompt, and SD-Turbo (`stabilityai/sd-turbo`, 512 px, 4 steps, guidance 0, seeded per episode) draws it.
  - There is no answer vocabulary, the main lesson of stage 1.
  - The generator is part of the receiving side, not of the language. It is fixed and deterministic: the same prompt and episode seed give the same image.
  - Rx is told that the generator reads only about 60 words. That is true (75 CLIP tokens), and a real receiver would know its tools. Prompt length and truncation are logged.
- **Objective anchor: image similarity, as a rank.**
  - Cosine similarities between a photo and an unrelated photo are never 0, so raw values mislead.
  - Every reconstruction is therefore compared with all 40 dataset photos. `success` means the source is rank 1. The floor (mean similarity to the other photos) and whether the nearest photo has the right category are also logged.
  - DINOv2-small is primary (appearance); CLIP ViT-B/32 is logged too (semantics). Both ranks are in the CSV, so success can be recomputed with either.
- **Tx's, Rx's and the judge's own scores** follow Emily's spec (both agents see source and reconstruction and evaluate; a third agent anchors).
  - All three get the same instruction and images, with one different role sentence, in fresh chats.
  - The scores are measurements only: they are not fed back, so they cannot shape the language.
  - The judge is the same model by default (`evaluation.judge_model_id` can load another). A same-model judge may share the agents' biases; the embedding similarity is the model-free anchor.
- **Memory as at the end of stage 1:** free-text notes, reflection every 5 episodes, no Coach (the config check refuses diagnostic/prescriptive for photos).
  - With outcome images, Rx also sees the image generated from its own prompt. Rx never sees the generator's output during the exchange, and without it Rx could not learn what its prompts produce.
- **Calibration:**
  - `rx.mode: passthrough` sends Tx's message straight to the generator, which shows what Rx adds. It is not an emergent-language condition.
  - Baseline seed 0 doubles as the first main seed.
- **Same settings on Colab and on a local GPU:** 7B 4-bit, float16, `min_pixels` 784 px. Only the timing differs. `emergent.runner.seeds` runs the seeds of one config (one folder each, finished seeds skipped) and writes the descriptive statistics.
- **Descriptive statistics** (`emergent.analysis.descriptive`) cover Tx's messages, Rx's prompts, and the received text when a token limit cuts it. They are plain counts; any information-theoretic measure is computed separately from `word_frequencies.csv` and `messages.csv`.

## Limitations

- **Real-model paths now run** (Colab T4, 9 Dec 2026; see the first-runs section below). The unit tests still use mocks only.
- **The judge shares the agents' model** unless another one is configured.
- **Image similarity has biases of its own.** For example, CLIP rewards the right category even when the details are wrong. This is why two embedders and the rank are logged.
- **40 photos.** Rank 1 among 40 is a coarse success criterion; `task_score` and the raw similarities give finer detail.
- **Delay limit (later stage):** its definition is pending (Emily will ask the professor). Every episode already logs wall-clock times per step.

## Stage 2, first runs (T4, 2026-12-09, commit 4bb74f3)

Full numbers and findings are in `results/stage2/README.md`.
- **Communication works without any adaptation:**
  - baseline success 0.70 (DINOv2 rank 1 of 40, chance 0.025), right category 1.00;
  - calibration without Rx: 0.78 on 40 episodes;
  - Rx mostly copies Tx's message.
- **The Tx/Rx/judge scores are near-constant** (93% are 7 or 8) and agree with each other in 84% of episodes. They correlate with success at only 0.16–0.22.
- **03 (scores + notes) and 04 (+ outcome images) did not test memory:**
  - Tx's notebook was "Empty" all run;
  - Rx's notes listed photo contents;
  - in 04, 15 of 16 reflections ran out of GPU memory (10 images at 784 px), so the notebooks froze after episode 5.
- **Fixes:**
  - per-call pixel budget (`max_total_pixels`), so calls with 1–4 images are unchanged;
  - retry at smaller image sizes after an out-of-memory error;
  - placeholder notebooks ("Empty") count as empty replies;
  - failed updates are printed.
- **Re-runs** go to `05_scores_notes_v2` and `06_outcome_images_v2`.
- **Next (Emily, 2026-12-09): a 5-token limit, as a control/notes pair.**
  - The pressure comes from the channel, not from anyone dictating the language (Kharitonov et al. 2020; Mordatch & Abbeel 2018).
  - The 5-token runs come before the 05/06 re-runs.
  - Agent scores are taken on every 4th episode.
  - A soft per-token cost is the candidate second pair, to be decided after these results.

## Stage 2, 5-token limit (T4, 2026-12-09, commit 90633da)

Full numbers are in `results/stage2/README.md`.
- **Results:** control 0.58, notes 0.56 (round 1 0.53, round 2 0.58), baseline without the limit 0.70. The right category still holds in 94% of episodes.
- **The notes now work** (16/16 reflections, no out-of-memory errors). But Tx ignores the limit: it writes 12 tokens without notes and 20 with notes, and 96–100% of messages are cut. Its notes blame the receiver even though they show what the channel cut.
- **Rx now fills in invented detail** around the 5 tokens it receives.
- **Agent scores are still flat.**
- **No emergent convention so far.**

## Stage 2, token cost (set up 2026-12-10)

Under the 5-token limit, Tx kept writing 12–20 tokens and almost every message was cut. Its notes blamed Rx. A hard cut gives no gradual pressure. Following Mordatch & Abbeel 2018, who put a cost on utterances, the next pair of runs replaces the cut with a soft cost:
- The channel has no limit.
- Tx is told that every token costs 0.01 points. The episode scores 1 if correct (0 if not) minus 0.01 per token.
- The agents see this score (`reward`) and the token count (`message_tokens`) in the notes condition. Success is still measured as before, so the runs stay comparable with 02 and 07/08.
- 0.01 is an arbitrary first value: a 100-token message would cost as much as a success is worth. It can be changed with `--set evaluation.token_cost=...`.

There are two conditions. `09_cost_control` has the cost only, 1 round. `10_cost_notes` adds notes and runs 4 rounds, to see whether anything builds up over a longer run. The memory is unchanged from 08: the whole notebook is rewritten every 5 episodes, max 400 tokens, with outcome images.

### Results (2026-12-10, commit 62e7e2f)

Details in `results/stage2/README.md`.
- 09 (cost only) reached 0.59 success; 10 (cost + notes, 4 rounds) reached 0.64. The baseline is 0.70.
- The median length did not drop (38–43 tokens, against 43 in the baseline).
- The cost made Tx try emoji and Chinese (about 12% of messages). These never appeared without the cost. Emoji-only messages almost always fail, and 20 of them ran away to 400 repeated tokens.
- The notes never reason about the cost. Success over the 4 rounds is flat.
- The 7B model, prompted, does not turn scalar feedback into a change of protocol, under either a hard limit or a soft cost.

Possible next steps, not decided:
- Show each agent a table of its own recent messages with their numbers. That is still numbers only, but it lets the model compare what worked.
- Use `repetition_penalty` or a lower Tx `max_new_tokens` to stop the runaway loops. That is a generation setting, not a constraint on the language.
- Ask the professor whether a stronger model is in scope.

## Stage 2, score table + loop stop (set up 2026-12-10)

Following the token-cost results, two changes were made:
- **`feedback.recent_table: 10`:** each agent sees its own last 10 episodes with the evaluator's numbers, in every episode and in every reflection. It is numbers only, so the language is still not dictated.
- **`stop_loops: true`:** generation stops once the output repeats a short unit back to back. This is a generation setting, checked to never trigger on the 600 messages without the cost.

The runs are `11_cost_table_notes` (run 10 + table, 4 rounds) and `12_cost_table` (table, no notes, 4 rounds). The cost stays at 0.01.

Not changed: the memory (rewrite every 5 episodes) and the instruction "as much detail as possible" (still pending with the professor).

### Results (2026-12-10, commit cd4031a)

Details in `results/stage2/README.md`.
- **11 (cost + notes + table, 4 rounds, complete):** success 0.68 (run 10: 0.64), median 37 tokens (43), score after the cost 0.29 (0.08). No runaways: the loop stop worked.
- **The table shortens the messages from round 1,** but nothing improves over the rounds.
- **In seed 1, Tx began every message with "➡️" from episode 42 to the end** (118 of 118). It is a stable but empty convention, carried only through the table (Tx copies the shape of its own recent messages). The notes never mention it.
- **In round 4 of seeds 0 and 2, a leading emoji often names the subject** (🏠, 🐱, 🌼), without a stable mapping.
- **12 (table, no notes) is partial:** seed 0, 129 of 160 episodes. Success 0.69, median 34 tokens, no emoji. It suggests the table alone does what 11 does. Re-running 12 would restart seed 0 from scratch.

## Stage 2, 5-token limit + score table (set up 2026-12-10)

Agreed with Emily: run 08's setup plus four changes.
- **Wording:** "as much detail as you can within the limit" (`tx.detail_within_limit`).
- **Table with a pointer:** a neutral sentence pointing at the table, which comes last in the prompt, also during reflection (`feedback.table_pointer`).
- **Loop stop.**
- **4 rounds,** with the notes kept.

Run 14 adds private reasoning (`tx.reason_first`). 13 and 14 are meant to run in parallel on two Colab accounts. Several changes at once: a gain over 08 shows that the combination works, not which part. The professor should still confirm the wording change.

### Results of run 14 (2026-12-11)

Details in `results/stage2/README.md`. Run 14 = 5-token limit + "detail within the limit" + table with pointer + notes + private reasoning, 4 rounds.
- **Success fell to 0.48,** against 0.56–0.58 in 07–08.
- **Tx adapted to the limit for the first time.** The median message is 8 tokens (18 in 08), written as a comma-separated list starting with the subject.
- **The commas eat the budget.** Only 3.2 words arrive (4.0 before), and 30% of the arrived messages end in a dangling comma.
- **Rx settled into a fixed generic ending per seed** ("detailed textures, realistic lighting, 512x512").
- **The reasoning describes the photo or the receiver,** almost never the table.
- **Run 13 (the same without reasoning) is still to be run,** to separate the causes.

## Stage 2, run 15: Tx sees what the receiver understood (set up 2026-12-11)

Run 14 and the earlier runs suggest that most changes come from the model's defaults or from copying itself, not from adapting to the partner. Tx's table showed what reached the receiver and the numbers, but not how the receiver read the message. Run 15 adds that column (`feedback.table_shows_partner`: the receiver's prompt per episode, in Tx's table only). Otherwise it is identical to run 13 (4 rounds × 3 seeds), so 13 vs 15 isolates the effect of seeing the partner's interpretation.

What to look for: Tx words that change after the receiver misreads them; the receiver's prompts reusing Tx's words more often; and whether success or rank improves across rounds more than in 13.

### Results of run 13 (2026-12-11)

Run 13 is the 5-token limit with the "detail within the limit" wording, the score table with the pointer, notes and outcome images, over 4 rounds and 3 seeds (480 episodes).

| Run | Success | Seeds | Median Tx tokens | Words that arrive | Messages that fit in 5 tokens |
|---|---|---|---|---|---|
| 07 limit only | 0.58 | 0.62 / 0.62 / 0.50 | 10 | 3.9 | 4% |
| 08 limit + notes | 0.56 | 0.57 / 0.60 / 0.50 | 18 | 3.9 | 0% |
| 13 wording + table + pointer + notes | 0.50 | 0.48 / 0.49 / 0.51 | 7 | 3.4 | 32% |
| 14 as 13 + private reasoning | 0.48 | 0.45 / 0.49 / 0.49 | 8 | 3.2 | 10% |

- **The wording shortened the messages, but success did not rise.** Telling Tx about the limit cut the median from 10–18 tokens to 7. Yet success fell to 0.50 (from 0.58 in 07), and messages that fit in 5 tokens did no better than the ones cut by the channel (0.46 vs 0.52).
- **There was no learning across rounds.** Success by round was 0.49, 0.47, 0.52 and 0.51, flat in every seed.
- **Each seed settled on a format from episode 0 and kept it.**
  - Seed 0 wrote short space-separated lists, such as "bicycle beach rocks" (median 4 tokens; 134 of 160 fit).
  - Seeds 1 and 2 wrote comma lists of about 8 tokens, which the channel cuts, often leaving a dangling comma.
  - Success was about the same in all three seeds, so the format that fits is not better.
- **Tx changed its message for the same photo regardless of the outcome.** Across the 4 rounds, Tx almost never repeated a message. In seed 0, Tx kept the message 9 of 57 times after a success and 6 of 63 after a failure. No convention formed.
- **The notes ignore the table and the limit.** No Tx snapshot (480) mentions the table or tokens. The final notes describe the receiver in general terms ("tends to focus on the main subject") without changing Tx's strategy.
- **Rx falls into fixed endings.** In seed 0, 122 of 160 prompts end with "on a sunny day".
- **Conclusion:** neither the table with the pointer nor the reasoning (14) produced adaptation. The format depends on the seed and the wording, which points to model defaults rather than learning between the agents. Run 15 tests whether showing Tx what the receiver understood changes this.

### Results of run 15 (2026-12-11)

Run 15 is run 13 plus one column in Tx's score table: "what the receiver understood" (the receiver's prompt). Tx saw the column in 159 of 160 episodes per seed (the first episode has no table); the receiver never saw it. 3 seeds × 160 episodes.

| Run | Success | Seeds | Rounds | Median Tx tokens | Fit in 5 tokens |
|---|---|---|---|---|---|
| 13 (table + pointer) | 0.496 | 0.48 / 0.49 / 0.51 | 0.49 / 0.47 / 0.52 / 0.51 | 7 | 33% |
| 15 (as 13 + receiver's prompt) | 0.494 | 0.56 / 0.47 / 0.46 | 0.54 / 0.49 / 0.45 / 0.49 | 6 | 36% |

- **Seeing how the receiver read the messages did not change the outcome.** Success is the same as in 13 (0.494 vs 0.496) and does not rise across rounds. Seed 0 did better (0.56 vs 0.48), but seeds 1 and 2 did slightly worse.
- **No sign of adaptation to the partner.**
  - Tx did not borrow the receiver's words: 5–7% of the words in its messages had appeared in the receiver's recent prompts but not in its own recent messages, against 5–10% in run 13.
  - It did not keep messages that worked more often than in 13 (after a success, the same message for the same photo in the next round: 12/66, 1/56, 6/56 in 15; 9/57, 2/58, 4/62 in 13).
  - The notes never mention the table or tokens. They describe the receiver in general terms ("tends to focus on the main subject").
- **The photo and the seed decide most messages.** Runs 13 and 15 use the same seeds, so each seed sees the photos in the same order with the same sampling seed. Although Tx's prompt differs from episode 1 or 4 onwards (the extra column), 175 of the 480 messages (36%) are word for word the same in both runs, and the format of each seed is the same (seed 0: short lists without commas; seeds 1 and 2: comma lists of about 8 tokens).
- **Conclusion for the report:** with feedback in the prompt (numbers, outcome images, notes, a table with a pointer, private reasoning, and now the receiver's interpretation), the messages are shaped by the image and the model's defaults, not by the interaction between the agents.
