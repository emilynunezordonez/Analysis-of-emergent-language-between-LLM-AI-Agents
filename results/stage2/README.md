# Stage 2 results: photos, generative reconstruction

Tx sees a photo and writes a message; Rx reads only the message and writes a prompt; SD-Turbo draws the reconstruction from that prompt.

The dataset is 40 Wikimedia Commons photos, 8 per category, with hand-checked labels (`data/stage2`). All runs below:
- ran on 9 Dec 2026, on Google Colab with a Tesla T4;
- used commit `4bb74f3`;
- used Qwen2.5-VL-7B (4-bit) for Tx, Rx and the three agent scorers;
- used SD-Turbo with 4 steps, seeded per episode;
- had no token limit and no noise.

**Success** means the source photo is the nearest of the 40 to the reconstruction under DINOv2, so chance is 1/40 = 2.5%. CLIP rank 1 is logged as a second view. The **agent scores** (0–10) come from Tx, Rx and a judge, each a fresh Qwen chat that sees the source and the reconstruction. They are only measured: no agent ever sees them.

| Folder | Config | Seeds × episodes | Status |
|---|---|---|---|
| `00_smoke/` | `stage2_baseline_qwen.yaml`, 3 episodes | 1 × 3 | check only |
| `01_calibration/` | `stage2_passthrough_qwen.yaml`: Tx's message goes straight to the generator (no Rx) | 1 × 40 | valid |
| `02_baseline/` | `stage2_baseline_qwen.yaml`: no feedback, no memory | 3 × 80 | valid |
| `03_scores_notes/` | `stage2_scores_qwen.yaml`: evaluator numbers + free notes, reflect every 5 | 3 × 80 | **memory not working, see below** |
| `04_outcome_images/` | `stage2_outcome_qwen.yaml`: as 03 + outcome images during reflection | 3 × 80 | **memory not working, see below** |
| `07_limit5_control/` | `stage2_limit5_control_qwen.yaml`: 5-token limit, no feedback, no notes | 3 × 40 | valid |
| `08_limit5_notes/` | `stage2_limit5_notes_qwen.yaml`: 5-token limit + scores + free notes + outcome images | 3 × 80 | valid (memory working) |
| `09_cost_control/` | `stage2_cost_control_qwen.yaml`: no limit, 0.01 points per token, no feedback, no notes | 3 × 40 | valid |
| `10_cost_notes/` | `stage2_cost_notes_qwen.yaml`: as 09 + scores + free notes + outcome images, 4 rounds | 3 × 160 | valid (memory working) |
| `11_cost_table_notes/` | `stage2_cost_table_notes_qwen.yaml`: as 10 + table of each agent's last 10 episodes with numbers + loop stop | 3 × 160 | valid (memory working) |
| `12_cost_table/` | `stage2_cost_table_qwen.yaml`: as 11 without notes | 1 × 129 | **partial**: seed 0 only, stopped at episode 129 of 160 |
| `13_limit5_table/` | `stage2_limit5_table_qwen.yaml`: 5-token limit + "detail within the limit" + table with pointer + notes, 4 rounds | 3 × 160 | valid (memory working) |
| `14_limit5_table_reason/` | `stage2_limit5_table_reason_qwen.yaml`: as 13 + private reasoning before the message | 3 × 160 | valid (memory working) |
| `15_limit5_table_partner/` | `stage2_limit5_table_partner_qwen.yaml`: as 13 + the receiver's prompt in Tx's table ("what the receiver understood") | 3 × 160 | valid (memory working) |

Each seed folder holds:
- `episodes.jsonl`, `episodes.csv`, `manifest.json`;
- `memory_events.jsonl`, plus `memory/` for 03 and 04;
- `images/`: the reconstructions only, as `*_recon.jpg`.

`descriptive/` in each condition folder holds the message statistics (see `results/README.md`).

`info_theory/` holds the information-theoretic analysis of runs 02 and 07–15, with English baselines: entropy per token, word and character, bits per message against H_min = log2 40, H(m), active vocabulary per round, redundancy, compression, Zipf and task performance. It is made by `python -m emergent.analysis.stage2_info`, which also draws `report/figures/info_*.png`.

**Storage changes:** to keep the repository small, the reconstructions were converted from PNG to JPEG (quality 92). The per-episode copies of the source photos were removed, because they are byte-identical to `data/stage2/images/<image_id>.jpg`. The image paths inside `episodes.jsonl` still name the original Colab files. All metrics were computed on the original PNGs during the run.

## Summary

| Condition | n | Success (DINOv2 rank 1) | CLIP rank 1 | Mean DINOv2 rank | Right category | Tx / Rx / judge score | Tx tokens | Prompt cut at 77 tokens |
|---|---|---|---|---|---|---|---|---|
| Calibration (no Rx) | 40 | **0.78** | 0.75 | 1.38 | 1.00 | 7.85 / 7.85 / 7.90 | 49.5 | 3% |
| Baseline | 240 | **0.70** | 0.75 | 1.81 | 1.00 | 7.92 / 7.91 / 7.95 | 46.3 | 2% |
| Scores + notes (v1) | 240 | 0.69 | 0.78 | 1.75 | 0.99 | 7.87 / 7.92 / 7.89 | 59.1 | 10% |
| + outcome images (v1) | 240 | 0.70 | 0.79 | 2.10 | 0.98 | 7.87 / 7.88 / 7.91 | 63.3 | 10% |

**Success per seed:**

| Condition | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Baseline | 0.70 | 0.76 | 0.64 |
| Scores + notes | 0.72 | 0.66 | 0.68 |
| + outcome images | 0.72 | 0.61 | 0.76 |

**Success by round** (first vs second pass over the 40 photos):

| Condition | Round 1 | Round 2 |
|---|---|---|
| Baseline | 0.68 | 0.72 |
| Scores + notes | 0.68 | 0.69 |
| + outcome images | 0.73 | 0.67 |

**Success by category** (baseline): animal 0.96, bike 0.69, house 0.67, flower 0.62, car 0.56.

## Findings

1. **Plain language already works well.** With no feedback and no memory, the reconstruction is the nearest of 40 photos 70% of the time, against 2.5% by chance, and lands in the right category 100% of the time. `02_baseline/examples.jpg` shows ten source and reconstruction pairs from seed 0.
   - Failures are mostly a near neighbour of the same category: the median rank of a failure is 3, and 87% are within the top 5. Examples:
     - a blue flower drawn as a blue daisy;
     - the sedan with sacks in its trunk drawn without the sacks;
     - the cattle egret drawn as a small orange bird.
   - Some photos are almost never matched (success over all runs):
     - `bike_02`: 0.00;
     - `bike_04`, `car_08`, `flower_01`, `flower_06`, `house_05`: 0.16;
     - `car_03`: 0.21.
   - Others are always matched (1.00): `animal_05`, `bike_08`, `car_02`, `flower_04`, `house_02`, `house_07`.
   - Animals are easiest and cars hardest.
2. **Rx adds nothing yet.** Its prompt is mostly a lightly edited copy of Tx's message: the mean character-level similarity between the two is 0.70. Sending Tx's message straight to the generator (calibration) did not do worse: 0.78 on 40 episodes against the baseline's 0.70. The two runs show the photos in different orders, so this is not a paired comparison, and the difference is within noise (±7 points for n = 40).
3. **The three agent scorers act as one and barely discriminate.**
   - Tx, Rx and the judge gave the same score in 84% of episodes.
   - 93% of all scores are 7 or 8.
   - The mean judge score is 7.99 for successes and 7.75 for failures.
   - The correlation with success is 0.16–0.22; with the DINOv2 rank, 0.15.
   - The egret drawn as an orange bird (rank 20 of 40, wrong category under DINOv2) still got 7/10.
   - As a measurement, the agents' self-assessment is uninformative here. The metric and the agents' judgements diverge, which is itself a result for the "who evaluates" question.
4. **DINOv2 and CLIP disagree in an informative way.** DINOv2 follows shape and composition: the grey 1930s car drawn as a green one is still rank 1. CLIP follows content and colour words: the egret is rank 2 under CLIP but 20 under DINOv2. Report both.
5. **The memory conditions (03, 04) did not test memory, because the notebooks did not work.** Their success is the same as the baseline (0.69, 0.70), but this says nothing about memory:
   - **Tx's notebook was the single word "Empty" in every seed of 03.** At the first reflection the 7B model answered "Empty" (the notebook was shown to it as "(empty)") and then kept it for all 16 reflections.
   - **Rx's notebook in 03 lists what the photos contained** (for example "White daisy flower…, beige building…") instead of lessons that apply to new photos, against the instructions.
   - **In 04, every reflection after the first failed with "CUDA out of memory"** (15 of 16, in all 3 seeds, for both agents). A reflection shows 10 images (5 sources and 5 reconstructions) at about 780 × 780 px each, which does not fit in the T4's 15 GB. The notebooks therefore stayed as written after episode 5. The failures were logged in `memory_events.jsonl` (`update_failed`) but not printed, so they went unnoticed during the run.
   - What did change: Tx's messages grew longer with notes, from 46 to 59–63 tokens. Three to five times as many prompts were cut at the generator's 77-token limit (2% → 10%), with no gain in success.
6. **Run time:** about 27 s per episode in the baseline (Tx 9 s, Rx 4 s, image 1 s, agent scores 18 s) and 31–33 s with memory. A condition of 3 seeds × 80 episodes takes 2–2.5 h on a T4.

## Fixes made after these runs (for the re-runs of 03 and 04)

- **Per-call pixel budget** (`backend.max_total_pixels: 2458624`, which is four images at full size). A call with more images gets proportionally smaller ones; a reflection with 10 images uses about 500 × 500 px each. Calls with 1–4 images are unchanged, so Tx, Rx and the scorers see exactly what they saw in 01 and 02, and those results stay comparable.
- **Retry after an out-of-memory error** with images at 1/2, then 1/4 of their pixels. PyTorch's `expandable_segments` allocator is also enabled.
- **A notebook that only says "Empty" or "None" (or similar) counts as an empty reply**, so the model is asked again instead of storing it.
- **A failed notebook update now prints `WARNING: … notebook NOT updated …`** in the run output, not only in the log.

The re-runs go to new folders, `05_scores_notes_v2/` and `06_outcome_images_v2/`, so that the runner does not skip the finished v1 seeds still on Drive. 03 and 04 are kept as a record of the failure.

## Next: the 5-token limit (07, 08)

The runs above put no pressure on the language: picking 1 photo out of 40 needs about 5.3 bits, and Tx sends about 46 tokens of fluent English. Kharitonov et al. (2020) find that a protocol only moves towards the minimum information the task needs when the channel is a real bottleneck. Mordatch & Abbeel (2018) find that structure forms "out of necessity". So the next pair puts a 5-token limit on the channel. Tx is told about the limit; the channel enforces it.
- **07, the control:** the limit alone, with no feedback and no notes, 1 round. Without notes nothing carries over between rounds, so a second round would only repeat the measurement.
- **08, with notes:** the same limit, plus evaluator numbers, free notes every 5 episodes and outcome images, 2 rounds.

What 08 shows beyond 07 is what the agents developed through their notes, rather than what the limit alone forces. Tx, Rx and the judge score every 4th episode (`evaluation.agent_score_every: 4`), because in 02–04 they cost about 60% of each episode's time and were nearly constant.

## Results: the 5-token limit (07, 08)

These runs used commit `90633da` on a Colab T4, on 9 Dec 2026. Tx, Rx and the judge scored every 4th episode (n = 30 and 60). `07_limit5_control/examples.jpg` shows ten originals and reconstructions, each with the 5 tokens that arrived.

| Condition | n | Success (DINOv2) | CLIP rank 1 | Mean rank | Right category | Tx / Rx / judge score | Tokens Tx wrote | Tokens that arrived | Rx prompt tokens | s / episode |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (no limit, for comparison) | 240 | 0.70 | 0.75 | 1.81 | 1.00 | 7.92 / 7.91 / 7.95 | 46.3 | 46.3 | 43.7 | 27 |
| 07: limit only (control) | 120 | **0.58** | 0.66 | 2.94 | 0.94 | 7.63 / 7.63 / 7.60 | 12.3 | 5.0 | 24.1 | 10 |
| 08: limit + notes, round 1 | 120 | 0.53 | 0.60 | 3.23 | 0.95 | 7.47 / 7.43 / 7.43 | 19.2 | 5.0 | 23.3 | 16 |
| 08: limit + notes, round 2 | 120 | 0.58 | 0.62 | 3.77 | 0.94 | 7.83 / 7.77 / 7.73 | 20.4 | 5.0 | 23.5 | 16 |

**Success per seed:**

| Condition | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 07 | 0.62 | 0.62 | 0.50 |
| 08 | 0.57 | 0.60 | 0.50 |

**Success per category:**

| Condition | Animal | Bike | House | Flower | Car |
|---|---|---|---|---|---|
| Baseline | 0.96 | 0.69 | 0.67 | 0.62 | 0.56 |
| 07 | 0.79 | 0.54 | 0.58 | 0.46 | 0.54 |
| 08 | 0.83 | 0.35 | 0.52 | 0.60 | 0.48 |

### Findings

1. **Five tokens carry most of what is needed.** Cutting the message from about 46 tokens to 5 lowers success only from 0.70 to 0.58, against 0.025 by chance. The right category still holds in 94% of episodes. The first few words of Tx's message usually name the subject and one property ("Calico cat, green", "White Peugeot SUV,", "Field of red poppies"). That is enough for rank 1 among 40 photos most of the time. This fits Kharitonov et al. (2020): the task needs about 5.3 bits, far less than the baseline messages carry.
2. **Tx does not adapt to the limit, even with notes.**
   - Tx is told that only the first 5 tokens arrive. Still, it writes about 12 tokens in the control, and the channel cuts 96% of messages.
   - With notes it writes longer messages, about 20 tokens, and 100% are cut.
   - During reflection Tx is shown both what it sent and "The channel cut it to: <<<…>>>". Even so, its notes blame the receiver, in all 3 seeds. Seed 0's final notes: "The receiver tends to focus on the main subject but often omits specific details… This suggests a need for clearer, more detailed instructions".
   - So the 7B model does not attribute the failures to the channel. It reacts by adding detail that never arrives. Its instructions also ask it to "describe the photo with as much detail as you can", which pulls against the limit.
3. **The notes now work technically but bring no gain.** All 16 reflections per agent and seed succeeded: no out-of-memory errors and no retries. Success with notes (0.56 overall; 0.53 in round 1, 0.58 in round 2) is the same as the control (0.58) within noise: the standard error is about ±6 points for n = 120. Rx's notes are generic praise of Tx's "detailed descriptions", although Rx receives only 5 tokens.
4. **Under the limit, Rx starts to do something: it fills in the gaps.** It expands 5 received tokens into a prompt of about 24 tokens. It adds plausible but invented context, for example "Calico cat, green" becomes "a calico cat with green eyes sitting on a windowsill, looking out into the distance". Without the limit it mostly copied Tx's message. Whether this helps would need a 5-token passthrough run, which has not been done.
5. **The agent scores are still near-constant** (7.4–7.9) and do not track the drop in success.
6. **Run time:** 10 s per episode without notes and 16 s with notes. Tx writes less, and 3 in 4 episodes skip the agent scores.

So far there is no sign of an emergent convention. The bottleneck works on the channel, but the 7B model neither shortens its messages nor reorders what it says first, even though it can see the cut.

## Results: the token cost (09, 10)

These runs used commit `62e7e2f` on a Colab T4, on 9–10 Dec 2026. The channel had no limit. Tx was told that every token costs 0.01 points: an episode scores 1 if the reconstruction is correct (0 if not) minus 0.01 per token (`reward`). 09 is the control: the cost alone, 1 round. 10 adds evaluator numbers (including `message_tokens` and `reward`), free notes every 5 episodes and outcome images, over 4 rounds. Tx, Rx and the judge scored every 4th episode.

| Condition | n | Success (DINOv2) | CLIP rank 1 | Mean rank | Right category | Tx / Rx / judge score | Tx tokens, mean / median | Runaway messages (400 tokens) | Rx prompt tokens | Rx prompt cut at 75 tokens | Mean reward | s / episode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline 02 (no cost, for comparison) | 240 | 0.70 | 0.75 | 1.81 | 1.00 | 7.92 / 7.91 / 7.95 | 46.3 / 43 | 0 | 43.7 | 0.02 | – | 27 |
| 09: cost only (control) | 120 | **0.59** | 0.64 | 3.98 | 0.92 | 7.47 / 7.40 / 7.37 | 67.1 / 38 | 8 | 55.0 | 0.11 | −0.080 | 14 |
| 10: cost + notes, round 1 | 120 | 0.65 | 0.67 | 2.03 | 0.98 | 7.87 / 7.83 / 7.80 | 47.1 / 40 | 1 | 44.2 | 0.05 | 0.179 | 19 |
| 10: round 2 | 120 | 0.63 | 0.78 | 2.81 | 0.97 | 7.87 / 7.90 / 7.97 | 57.4 / 42 | 3 | 52.0 | 0.10 | 0.059 | 20 |
| 10: round 3 | 120 | 0.67 | 0.66 | 3.36 | 0.93 | 7.80 / 7.93 / 8.00 | 63.2 / 45 | 4 | 47.9 | 0.07 | 0.035 | 20 |
| 10: round 4 | 120 | 0.62 | 0.68 | 3.04 | 0.97 | 7.70 / 7.60 / 7.67 | 57.1 / 43 | 4 | 48.1 | 0.07 | 0.054 | 19 |
| 10: all rounds | 480 | **0.64** | 0.70 | 2.81 | 0.96 | 7.81 / 7.82 / 7.86 | 56.2 / 43 | 12 | 48.0 | 0.07 | 0.082 | 19 |

**Success per seed:** 09: 0.53 / 0.62 / 0.62. 10: 0.64 / 0.64 / 0.65.

**Success per category:**

| Condition | Animal | Bike | House | Flower | Car |
|---|---|---|---|---|---|
| Baseline | 0.96 | 0.69 | 0.67 | 0.62 | 0.56 |
| 09 | 0.75 | 0.67 | 0.62 | 0.42 | 0.50 |
| 10 | 0.81 | 0.67 | 0.59 | 0.56 | 0.58 |

**Message style.** A message counts as emoji-only if it has emoji and fewer than 3 Latin letters, and as Chinese if it has any Chinese characters. Success is in brackets.

| Condition | Words only | Emoji + words | Emoji only | Chinese |
|---|---|---|---|---|
| 02 baseline, 07, 08 (no cost; 600 messages) | 596 | 0 | 0 | 4 |
| 09 | 103 (0.62) | 3 (0.67) | 11 (0.18) | 3 (1.00) |
| 10 | 391 (0.68) | 49 (0.55) | 14 (0.00) | 26 (0.65) |

### Findings

1. **The cost changes the form of the messages, not their length.**
   - The median message is about as long as in the baseline: 38 tokens in 09 and 43 in 10, against 43 in 02. Tx does not trade detail for points, although a 40-token message gives away 0.4 of the point a success is worth.
   - What is new is that Tx tries other "codes". Emoji never appeared in the 600 messages without a cost. With the cost, 12% of messages in 09 and 13% in 10 contain emoji, and some are in Chinese. Examples: "🟩🚲📦🍴💡⚡️🔵⚫️⚪️" for a bike, "🟩MICHELIN🟥" for roses on a tyre, "🟩轮胎上的粉色玫瑰花簇" ("cluster of pink roses on a tyre"). Many emoji messages start with 🟩, in 2 of 3 seeds of both runs.
   - It looks like an attempt to compress, but it does not save tokens: an emoji costs 1–3 tokens, more than many words. Emoji-only messages almost always fail (2 of 25 correct). Rx turns them into a list of objects or copies them. Chinese messages work about as well as English (Rx translates them), and cost about the same.
2. **Some emoji messages run away.** Twenty messages are 400 tokens long or more: the whole Tx limit filled with a repeated emoji ("🚀🌹🌹🌹…", "🟩🟨🟩🟨…"), in 8 of 120 episodes in 09 and 12 of 480 in 10. All but one failed. Rx usually copies them. They make the mean length (56–67) much higher than the median and push the mean reward below zero in 09. This is a sampling loop of the 7B model at temperature 0.7, set off by the emoji, not a strategy. Without these episodes, success is 0.63 (09) and 0.66 (10).
3. **Success drops in the control and recovers with notes, but there is no learning over 4 rounds.**
   - 09 (0.59) is clearly below the baseline (0.70). The cost alone makes Tx experiment, and the experiments fail.
   - 10 (0.64) is better than 09 and has fewer runaways in round 1, but success by round is flat: 0.65, 0.63, 0.67, 0.62. The token count grows slightly from round 1 to round 3 (median 40 → 45), the opposite of what the cost asks for. The reward falls from 0.18 to about 0.05.
   - The standard error is about ±4–5 points per round (n = 120), so the rounds do not differ.
4. **The notes ignore the cost.**
   - All 32 updates per agent and seed succeeded, with no out-of-memory retries.
   - Tx and Rx see `message_tokens` and `reward` after every episode and during every reflection. Still, in 2 of 3 seeds no note mentions tokens, cost or reward once. In seed 1, six of Tx's last notes say "The number of message tokens used tends to be low, suggesting efficient communication", while the median message there is 43 tokens.
   - The notes keep describing and blaming the receiver, as in 08. In seed 0 Tx rewrote essentially the same paragraph 32 times (4 distinct versions), from episode 4 to the end of round 4.
   - So the emoji and Chinese attempts are not something the agents developed through their notes: they appear just as often in 09, which has no notes. They are what the instruction about the cost alone triggers.
5. **The agent scores are still near-constant** (7.4–8.0). They do not react to the failures or to the runaway messages.
6. **Run time:** 14 s per episode in 09 and 19 s in 10, so about 9 min and 50 min per seed, faster than the 40 min / 3–3.5 h estimated.

**In short:** a soft cost makes the 7B model try non-English codes (emoji, Chinese), the first behaviour in this project that was not present without pressure. But the codes are not shared with Rx, do not save tokens and are not refined: over 160 episodes per seed, neither the messages nor the notes respond to the numbers. As with the 5-token limit, the model does not use scalar feedback to change how it communicates.

## Next: the score table and the loop stop (11, 12)

In 09–10 the agents saw only the numbers of the previous episode, plus their own notes. The notes never mentioned the cost. The next runs add two things:

1. **A score table** (`feedback.recent_table: 10`, code in `emergent/score_table.py`).
   - In every episode, each agent sees its own last 10 episodes with the evaluator's numbers. Tx sees: message, tokens, correct, rank among the 40 photos, similarity, and score after the cost. Rx sees: message received, its prompt, correct, rank, similarity.
   - The same table is shown when the notes are rewritten.
   - It holds only the agents' own texts and numbers, with no words from the evaluator. Texts longer than 160 characters are cut in the table, with the number of characters left out.
   - The point is to let the model compare what worked with what did not, instead of judging one episode at a time.
2. **A loop stop** (`stop_loops: true` for Tx and Rx; `repeating_tail` in `emergent/llm/base.py`).
   - Generation stops once the new tokens end in a unit of 1–32 tokens repeated back to back, covering at least 16 tokens and 3 copies.
   - Checked on the logged messages: it never triggers on the 600 messages of 02, 07 and 08. It catches all 20 runaways of 09–10, most within 16–60 tokens.
   - The loop up to that point stays in the message, so it is still counted and logged. Each episode now records `tx_loop` (the message ends in a loop).

Conditions: **11** is run 10 plus the table, 4 rounds. **12** is the table without notes, 4 rounds. What 11 shows beyond 12 is what the notes add.

## Results: the score table and the loop stop (11, 12)

These runs used commit `cd4031a` on a Colab T4, on 10 Dec 2026.
- **11 is complete:** 3 seeds × 160 episodes, all 32 reflections per agent and seed succeeded.
- **12 is partial:** the session ended during seed 0, after 129 of 160 episodes (round 4 has only 9 episodes), and seeds 1 and 2 never started. Seed 0 has no `finished_utc` in its manifest, so `emergent.runner.seeds` would start it again from scratch. Read 12 as one seed, 3¼ rounds.

| Condition | n | Success (DINOv2) | CLIP rank 1 | Mean rank | Right category | Tx / Rx / judge score | Tx tokens, mean / median | Loops | Messages with emoji | Chinese | Mean reward | s / episode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline 02 (no cost) | 240 | 0.70 | 0.75 | 1.81 | 1.00 | 7.92 / 7.91 / 7.95 | 46.3 / 43 | 0 | 0 | 2 | – | 27 |
| 09: cost only | 120 | 0.59 | 0.64 | 3.98 | 0.92 | 7.47 / 7.40 / 7.37 | 67.1 / 38 | 10 | 14 | 3 | −0.080 | 14 |
| 10: cost + notes | 480 | 0.64 | 0.70 | 2.81 | 0.96 | 7.81 / 7.82 / 7.86 | 56.2 / 43 | 15 | 63 | 26 | 0.082 | 19 |
| 11: cost + notes + table, round 1 | 120 | 0.72 | 0.80 | 2.31 | 1.00 | 7.80 / 7.83 / 7.97 | 35.6 / 34 | 0 | 3 | 2 | 0.361 | 21 |
| 11: round 2 | 120 | 0.68 | 0.72 | 2.25 | 0.98 | 7.70 / 7.67 / 7.63 | 37.6 / 37 | 0 | 40 | 3 | 0.299 | 21 |
| 11: round 3 | 120 | 0.63 | 0.74 | 2.61 | 1.00 | 7.83 / 7.93 / 7.87 | 40.3 / 38 | 0 | 41 | 3 | 0.230 | 22 |
| 11: round 4 | 120 | 0.69 | 0.74 | 1.93 | 1.00 | 8.07 / 8.07 / 8.10 | 42.5 / 39 | 1 | 76 | 6 | 0.267 | 22 |
| 11: all rounds | 480 | **0.68** | 0.75 | 2.27 | 1.00 | 7.85 / 7.88 / 7.89 | 39.0 / 37 | 1 | 160 | 14 | **0.289** | 21 |
| 12: cost + table, no notes (seed 0, partial) | 129 | 0.69 | 0.71 | 2.88 | 0.98 | 7.70 / 7.79 / 7.85 | 35.0 / 34 | 0 | 0 | 1 | 0.340 | 14 |

"Loops" counts messages that end in a repeated unit (`repeating_tail`). For 09 and 10 they were counted afterwards on the logged tokens; they include the 20 runaways of 400 tokens.

**Success per seed:** 11: 0.69 / 0.68 / 0.68. 10, for comparison: 0.64 / 0.64 / 0.65.

**Success per category:**

| Condition | Animal | Bike | House | Flower | Car |
|---|---|---|---|---|---|
| 10 | 0.81 | 0.67 | 0.59 | 0.56 | 0.58 |
| 11 | 0.84 | 0.62 | 0.69 | 0.66 | 0.58 |
| 12 (partial) | 0.80 | 0.69 | 0.76 | 0.76 | 0.46 |

### Findings

1. **The loop stop works.** Run 11 has no runaway messages: the longest Tx message has 89 tokens, against 400 in 09–10. The one loop it flagged stopped early. The stop only triggers on a repeated unit at the end of a message; on the 600 messages of 02, 07 and 08 it never triggered.
2. **With the table, the messages are shorter and the score after the cost is much higher, but success is about the same.**
   - Run 11: median 37 tokens against 43 in run 10; mean score after the cost 0.29 against 0.08; success 0.68 against 0.64.
   - Most of the gain in score comes from the missing runaways and the shorter messages. The success difference (4 points) is about the size of the noise: the standard error is about 2 points for n = 480. Without its runaways, run 10 reached 0.66.
   - Success is back at the baseline level (0.70) while Tx sends about 6 fewer tokens.
3. **The table shortens the messages from round 1, but they do not keep getting shorter.**
   - In round 1 of 11 the median is 34 tokens, against 40 in round 1 of 10. That is an immediate effect of seeing the token counts, not something that builds up.
   - Over the rounds the messages get slightly longer again (34 → 37 → 38 → 39) and the score falls (0.36 → 0.27). Success is flat (0.72, 0.68, 0.63, 0.69).
   - As in 09–10, the 7B model reacts to the numbers it sees but does not optimise them over time.
4. **One seed developed a stable message convention: "➡️".**
   - In seed 1, from episode 42 on, Tx started every single message with "➡️": 118 of 118 messages, through the end of round 4, for all five categories. For example: "➡️ White horse with flowing mane, standing on grassy hillside…".
   - Before episode 42 it never used it. In runs 09–10 "➡" appears in 2 of 600 messages.
   - It carries no information: it is the same for every photo, Rx always drops it, and success is unchanged (0.67 after, 0.69 before). It costs tokens, and messages in that period are longer (median 43.5 against 32 before).
   - It is still the first convention in the project that persists. It is transmitted through the table only: neither Tx's nor Rx's notes ever mention it. Tx sees its own last 10 messages, all starting with ➡️, and continues the pattern. This is in-context imitation of its own past output, not an agreement with Rx.
5. **In seeds 0 and 2, round 4 brings a leading emoji that often names the subject:** "🏠 Two-story old house…", "🐱 Calico cat…", "🌼 Bright yellow lily…", "🚲", "🐶".
   - Seed 0 has 21 such messages and seed 2 has 15. The mapping from emoji to category is not stable: flowers get 🌼, 🔴 and ❄️; cars get 🚀, ⚪ and 🔍.
   - Rx ignores the emoji and reads the words. These messages succeed about as often as the others (0.70 and 0.59).
   - Unlike 09–10, there are no emoji-only messages, which almost always failed there. Here the emoji is a prefix to an ordinary description.
6. **The notes still ignore the cost and the emoji.** 192 updates in total, all successful. The notes keep describing the receiver ("The receiver demonstrates a high level of accuracy…"). They never mention ➡️, emoji, tokens or the score, although all of that is in the table they see while rewriting.
7. **Without notes (12, partial):** one seed, 129 episodes. Success is 0.69, the median is 34 tokens and the score 0.34, about the same as 11. There were no emoji at all, against 14 of 120 in 09. That suggests that the table, not the notes, shortens the messages; the notes add nothing measurable. With one partial seed this is only an indication.
8. **The agent scores are still near-constant** (7.6–8.1).
9. **Run time:** 21 s per episode in 11 and 14 s in 12. The table adds about 2 s per episode to 10's 19 s.

**In short:**
- The table is the first change that improved the score after the cost: shorter messages at the same success, with no runaways.
- In one seed it produced a stable convention, a fixed "➡️" prefix. It comes from Tx copying the shape of its own recent messages, carries no information, and is not shared with Rx.
- Nothing shows the agents reasoning about the numbers: the notes never mention them, and the messages do not keep improving over the rounds.

## Next: the 5-token limit with the score table (13, 14)

Under the cost (11) the table shortened the messages, but there was nothing useful to learn: any reasonable description works. Under the 5-token limit, the first words decide success, so a table that shows which 5-token messages worked gives Tx something to learn from. Both runs are run 08 (limit + notes + outcome images) with these changes:

1. **Wording** (`tx.detail_within_limit`). "Describe the photo with as much detail as you can, so that your partner can recreate it" becomes "Describe the photo with as much detail as you can within the limit: only the first 5 tokens of your message reach your partner, who must recreate the photo from them". The two instructions no longer pull in opposite directions. Without a limit, the original wording stays.
2. **Score table with a pointer** (`feedback.recent_table: 10`, `feedback.table_pointer`).
   - The table comes last in the prompt, followed by "Before writing, compare the messages in the table that were correct with those that were not". Rx gets the same, for episodes.
   - When rewriting their notes, each agent is asked: "write what the correct messages (episodes) in the table have in common that the incorrect ones do not".
   - Tx's table also has a column with what reached the receiver.
   - The pointer says where to look, not what to conclude.
3. **Loop stop and 4 rounds.**
4. **Run 14 only, private reasoning** (`tx.reason_first`).
   - Tx first writes its reasoning after `THINKING:`, then its message after `MESSAGE:`. Only the message is sent and counted.
   - The reasoning is logged as `tx.reasoning`, which shows why Tx writes what it writes.
   - Without a `MESSAGE:` line, Tx is asked once more; after that, its last line is sent.

These are several changes at once. A difference from 08 shows that the combination works, not which change caused it. What 14 shows beyond 13 is the effect of the reasoning step.

## Results: the 5-token limit with table, pointer and private reasoning (14)

Run 14 ran on Colab on 10–11 Dec 2026: 3 seeds × 160 episodes, all 192 note updates successful, no failures and no loops. Tx always wrote a `MESSAGE:` line; no retry was needed. Run 13 (the same without the reasoning) has not been run yet, so the effect of the reasoning cannot be separated from that of the wording and the table.

| Condition | n | Success (DINOv2) | CLIP rank 1 | Mean rank | Right category | Tx tokens sent, median | Messages cut | Words that arrive, mean | Tx / Rx / judge score | s / episode |
|---|---|---|---|---|---|---|---|---|---|---|
| 07: limit only | 120 | 0.58 | 0.66 | 2.94 | 0.94 | 10 | 96% | 3.97 | 7.63 / 7.63 / 7.60 | 10 |
| 08: limit + notes | 240 | 0.56 | 0.61 | 3.50 | 0.95 | 18 | 100% | 3.96 | 7.65 / 7.60 / 7.58 | 16 |
| 14: + wording + table with pointer + private reasoning, round 1 | 120 | 0.48 | – | – | – | 8 | – | – | – | – |
| 14: round 2 | 120 | 0.49 | – | – | – | 8 | – | – | – | – |
| 14: round 3 | 120 | 0.48 | – | – | – | 8 | – | – | – | – |
| 14: round 4 | 120 | 0.45 | – | – | – | 7 | – | – | – | – |
| 14: all rounds | 480 | **0.48** | 0.56 | 4.64 | 0.94 | 8 | 90% | 3.20 | 7.59 / 7.42 / 7.55 | 22 |

**Success per seed:** 14: 0.45 / 0.49 / 0.49. **Per category:** animal 0.69, flower 0.52, bike 0.45, house 0.43, car 0.29 (08: 0.83, 0.60, 0.35, 0.52, 0.48).

### Findings

1. **Tx did adapt to the limit, for the first time.**
   - The median message fell from 18 tokens (08) and 10 (07) to 8, and 49 of 480 messages fit in 5 tokens; in 07 and 08, 5 of 360 did.
   - The style changed completely: 93% of messages are a comma-separated list that starts with the subject ("Yellow car, white roof, autumn leaves.", "Stone house, thatched roof, red door."). None start with an article.
   - In 08 Tx wrote fluent sentences that were cut.
2. **But success fell, from 0.56–0.58 to 0.48.** The standard error is about 2–3 points, so the drop is real. Success is flat or slightly falling over the rounds (0.48, 0.49, 0.48, 0.45).
3. **The list format wastes the 5 tokens on commas.**
   - Every comma is a token. In 14 only 3.2 words arrive on average, against 4.0 in 07 and 08.
   - 30% of the messages that arrive end in a dangling comma ("Blue car, bags,", "Old car, gray,"), against 13% in 07–08.
   - Fewer content words means less to tell 40 photos apart. Cars suffer most (0.29), since telling them apart needs make, colour and setting.
   - When the same photo got exactly the same 5 tokens in 08 and 14 (35 cases), success was about the same (0.65 against 0.63). So the drop comes from what Tx sends, not from Rx.
4. **Rx settled into a fixed ending per seed.**
   - Seed 0 ends 70 of the 80 prompts in rounds 3–4 with "detailed textures, realistic lighting, 512x512", and puts "512x512" in all 160 prompts.
   - Seed 1 ends with "close-up, detailed textures, realistic depiction". Seed 2 ends with "natural outdoor setting, daylight, realistic details".
   - This is the same self-imitation through the table as the "➡️" prefix in run 11. On identical messages it did not change success measurably.
5. **The private reasoning shows what Tx thinks, and it is not reading the table.**
   - 207 of 480 reasonings start by describing the photo ("The image shows…").
   - 189 explain the receiver ("The receiver tends to simplify details…").
   - Only 24 mention correct or incorrect messages, only 12 mention the limit or the 5 tokens, and none mention the table.
   - When the pointer is followed, the lesson Tx draws is vague: "The previous correct messages focused on the main subject and its surroundings".
6. **The notes still blame the receiver** ("The receiver tends to simplify details…"), as in 08, 10 and 11.
7. **Run time:** 22 s per episode. Tx writes about 65 tokens per episode (reasoning + message).

**In short:**
- With the new wording, the table, the pointer and private reasoning, Tx finally shortens its messages to the limit and puts the subject first.
- But the telegraphic list it chooses spends tokens on punctuation, so fewer content words arrive, and success drops.
- The reasoning shows that Tx thinks about the receiver and the photo, not about which of its past messages succeeded. Run 13 (same, without the reasoning) is needed to tell which change caused what.
