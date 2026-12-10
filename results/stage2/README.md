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
| `09_cost_control/` | `stage2_cost_control_qwen.yaml`: no limit, 0.01 points per token, no feedback, no notes | 3 × 40 | planned |
| `10_cost_notes/` | `stage2_cost_notes_qwen.yaml`: as 09 + scores + free notes + outcome images, 4 rounds | 3 × 160 | planned |

Each seed folder holds:
- `episodes.jsonl`, `episodes.csv`, `manifest.json`;
- `memory_events.jsonl`, plus `memory/` for 03 and 04;
- `images/`: the reconstructions only, as `*_recon.jpg`.

`descriptive/` in each condition folder holds the message statistics (see `results/README.md`).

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
