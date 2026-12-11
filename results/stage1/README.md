# Stage 1 results: single shapes (closed 2026-12-08)

These are the raw outputs of every stage-1 run reported in `NOTES.md`, exactly as the runs wrote them to Google Drive. Nothing was re-scored or edited. All runs used a Colab T4 GPU (float16).

**Task.** Tx sees a 256 px image with one shape. The shape has one of 3 shapes, 4 colours (red, blue, green, yellow; `transmitter/dataset/schema.py`), 5 positions and 3 sizes. Tx writes a free-text message (`llm_free`). Rx reads the message, answers a JSON reconstruction, and the reconstruction is drawn. Success means all four attributes are exact. The dataset is `data/stage1`: 30 images, generated with seed 11.

**Stage 1 was closed with communication not yet reliable.** The summary of findings is at the end of this file and in `NOTES.md` ("Stage 1: summary of findings so far").

## What is in each run folder

| File | Content |
|---|---|
| `manifest.json` | Full config, git commit, model, packages, hardware, start/finish time |
| `episodes.jsonl` | One record per episode: every prompt and raw model output, the token ids, the Rx answer, the scores, the Coach output, memory before/after |
| `episodes.csv` | The same episodes flattened to one row each (message, tokens, success, per-attribute accuracy, latencies) |
| `failures.jsonl` | Parse failures and retries (Tx, Rx, Coach, memory) |
| `memory_events.jsonl` | Every notebook update and prune |
| `memory/` | Snapshot of each agent's notebook after each episode (memory conditions only) |
| `images/<condition>/seed<N>/` | Source image and reconstruction per episode |
| `progress/` | Copy of the CSV written during the run, kept so a run cut off mid-way still has its rows |

`info_theory/` holds the information-theoretic analysis (entropy, bits per message against H_min = log2 180, compression, English baselines), made by `python -m emergent.analysis.stage1_info`.

Each experiment folder also has `descriptive/`: descriptive statistics of Tx's messages (length, vocabulary, word frequencies, repetition), computed afterwards by `emergent.analysis.descriptive`. See `results/README.md`.

The condition id in folder names and in the `condition_id` column reads `<tx mode>__budget-<tokens>__fb-<feedback>__mem-<memory>`, plus `__outcome-image`, `__reflect-5` and `__notes-free` where they apply.

The image paths inside `episodes.jsonl` and `manifest.json` still point to `/content/drive/MyDrive/emergent_runs/...` (where Colab wrote them). The same files are in this folder under the same relative path.

## The experiments

The success counts in the tables below come from the logged `success` column, unless the table says otherwise.

### 01_perception_narrow_sizes (2026-12-07, commit 042321f)

**Purpose.** Measure how well Tx alone can read the images, before any communication. Tx fills in a JSON template (`json` mode), with no feedback and no memory. Shape radii were 22/38/55 px.

| Run | Model | Image size | Logged success | Re-parsed success |
|---|---|---|---|---|
| `stage1_perception_qwen` | 3B | 252 px | 7/30 | 7/30 |
| `stage1_perception_3B_784px` | 3B | 784 px | 9/30 | 9/30 |
| `stage1_perception_7B_4bit` | 7B, 4-bit | 252 px | 0/30 | 9/30 |
| `stage1_perception_7B_4bit_784px` | 7B, 4-bit | 784 px | 1/30 | 18/30 |
| `stage1_qwen_smoke` | 3B | 252 px | 1/12 | — |

- **The logged 7B scores understate the model.** The 7B model wrapped its JSON in a list (`[{"image_id": ..., "objects": [...]}]`), and the parser of that commit rejected that form. The "re-parsed" column scores the logged raw outputs with the fixed parser (`unwrap_objects`).
- `stage1_qwen_smoke` is 12 episodes: 3 per condition × 4 conditions, using the old 3B default.

**Finding.** Only the 7B model at 784 px reads position well (27/30). Size is its main weakness, because medium and large were too close in size.

### 02_perception_wide_sizes (2026-12-07/08, commit 99a2f40)

**Purpose.** The images were regenerated with radii of 14/32/60 px. The labels are unchanged. The perception test was then repeated, followed by a smoke test.

| Run | Model | Image size | Success |
|---|---|---|---|
| `stage1_perception_wide_sizes` | 7B, 4-bit | 784 px | **19/30** |
| `stage1_perception_7B_4bit_784px` | 7B, 4-bit | 784 px | 19/30 |
| `stage1_perception_7B_4bit` | 7B, 4-bit | 252 px | 5/30 |
| `stage1_perception_3B_784px` | 3B | 784 px | 9/30 |
| `stage1_qwen_smoke` | 7B, 4-bit | 784 px | 4/12 |
| `stage1_qwen_partial_baseline_seed0` | 7B, 4-bit | 784 px | 12/25 |

- `stage1_perception_wide_sizes` and `stage1_perception_7B_4bit_784px` have the same settings, and their answers are identical.
- `stage1_qwen_smoke`: 3 episodes in each of the 4 conditions.
- `stage1_qwen_partial_baseline_seed0`: the baseline (no feedback, no memory), stopped after 25 episodes when the session was zipped. On Drive this run was called `stage1_qwen_seed0`; it was renamed here because the next full run reused that name.

**Finding.** The perception ceiling is **19/30 (63%)**: position 27/30, size 22/30. Every later result should be read against this ceiling. Two identical runs gave identical answers.

### 03_full_run_v1 (2026-12-08, commit 6144d72)

**Purpose.** The first full run: 4 conditions × 30 images × 3 seeds, in free-text mode (`llm_free`).

| Condition | seed 0 | seed 1 | seed 2 | pooled |
|---|---|---|---|---|
| no feedback, no memory | 12 | 7 | 14 | 33/90 |
| scores_only + per_run memory | 9 | 7 | 16 | 32/90 |
| diagnostic Coach, no memory | 9 | 8 | 13 | 30/90 |
| diagnostic Coach + per_run memory | 12 | 15 | 13 | 40/90 |

**Not a fair test of memory.** 135 of 360 memory updates failed: the model stopped before the final `}`, so the notebooks often did not change. Rx also gave up on off-grid positions ("bottom-center") in 55 episodes. Both were fixed before v2.

### 04_full_run_v2 (2026-12-08, commit 73ff1f4)

**Purpose.** The same design as v1, with the memory repair (`close_truncated_json`) and the Rx value choice.

| Condition | seed 0 | seed 1 | seed 2 | pooled |
|---|---|---|---|---|
| no feedback, no memory | 13 | 7 | 14 | **34/90 (38%)** |
| scores_only + per_run memory | 10 | 9 | 16 | 35/90 (39%) |
| diagnostic Coach, no memory | 9 | 8 | 13 | 30/90 (33%) |
| diagnostic Coach + per_run memory | 12 | 12 | 13 | 37/90 (41%) |

**Findings.**
- No condition beats the baseline, and there is no learning within a game.
- The memory updates had 0 failures.
- **Reproducibility.** The condition untouched by the fixes (diagnostic, no memory) gave the same episodes as in v1. This run was later repeated on commit 716b73c, and all 360 messages, reconstructions and outcomes were identical. Only the timings differed. That repeat is not stored separately.
- **This run led to the design decision that the Coach must not dictate the language.**

### 05_outcome_images (2026-12-08, commit 716b73c)

**Purpose.** Feedback without evaluator words. While each agent rewrites its own notes, Tx sees the source next to Rx's drawing, and Rx sees the true source. The setup is scores_only + per_run memory, no Coach, and 2 rounds (60 episodes) per seed.

| | seed 0 | seed 1 | seed 2 | pooled |
|---|---|---|---|---|
| round 1 | 6 | 12 | 6 | 24/90 (27%) |
| round 2 | 6 | 5 | 6 | 17/90 (19%) |
| total | 12/60 | 17/60 | 12/60 | 41/180 |

**Finding.** Tx locks in on the content of its first success. In seeds 0 and 2 it described every image as "medium size, centered". Success falls in round 2.

### 06_outcome_reflect5 (2026-12-08, commit ca3a5ae)

**Purpose.** The same as 05, but the notes are rewritten once every 5 episodes (`memory.reflect_every: 5`), looking at the 5 episodes together. Episodes without a reflection log `update: null, deferred: true`.

| | seed 0 | seed 1 | seed 2 | pooled |
|---|---|---|---|---|
| round 1 | 6 | 4 | 8 | 18/90 (20%) |
| round 2 | 6 | 3 | 12 | 21/90 (23%) |

**Findings.**
- There is less lock-in and no decline, but the result is still below the condition without images.
- Seed 1 had 20 Rx failures, all on "bottom-center" / "upper-center".
- The median wall time per episode is low because most episodes do not reflect.

### 07_outcome_reflect5_freenotes (2026-12-08, commit 40c9005)

**Purpose.** A control for the note template. It is identical to 06, but each agent keeps one free-text notebook (`memory.format: free`), with no headings and no JSON.

| | seed 0 | seed 1 | seed 2 | pooled |
|---|---|---|---|---|
| round 1 | 10 | 11 | 10 | 31/90 (34%) |
| round 2 | 9 | 16 | 12 | 37/90 (41%) |

**Findings.**
- **Free notes vs headed notes (06):** 68/180 vs 39/180 (p < 0.001). The headed template was a large confound.
- The round-1 → round-2 gain is not significant (McNemar p ≈ 0.35).
- Free notes are no better than the condition without images (04, scores_only + memory: 39%).

## Summary of stage-1 findings

1. **The perception ceiling is 19/30 (63%), and the baseline is 34/90 (38%).**
2. **No condition that keeps the language emergent beats the baseline.**
3. **Conventions do emerge, but they degenerate with this model.**
   - With headed notes, Tx locks in on its first success.
   - With free notes, the notes freeze after 2–3 reflections, and Tx blames the receiver for its own errors.
4. **The format of the memory shapes the language.** The "Conventions / What worked / What failed" template roughly halved success.
5. **The diagnostic Coach is not emergence-neutral.** It sometimes dictates wording, so it is a contrast condition only.
6. **Tx and Rx describe position at different granularity.** Tx describes positions more finely ("bottom center") than Rx's 5-cell answer grid, which causes most Rx failures.

**Lesson carried into stage 2:** Rx should not answer from a closed vocabulary. Stage 2 uses generative reconstruction instead.
