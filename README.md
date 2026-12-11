# Information-theoretic analysis of emergent language between LLM agents (noiseless)

Two LLM agents play a reconstruction game. The **transmitter (Tx)** sees an image of simple geometric shapes and sends a text message. The **receiver (Rx)** sees *only that message* and must redraw the image. A separate, programmatic **evaluator** compares the original with the reconstruction, and every episode is logged for information-theoretic analysis.

Research questions: (1) does the language between LLM agents have lower entropy than standard English? (2) how does it change under channel noise? This repository covers the **noiseless** version, but the channel has a plug-in hook for noise (see [Adding noise](#adding-noise-later)).

> **Status.** Stage 1 (single shapes) is **closed** (2026-12-08). It ended without reliable communication; the findings are in [`results/stage1/README.md`](results/stage1/README.md) and `NOTES.md`. **Stage 2 (in progress):** openly licensed photos and **generative reconstruction**. Rx writes a prompt, an image generator draws it, and Tx, Rx, a third-agent judge and an image-similarity metric each score the result. Planned later stages: limits on the number of tokens, then on delay. The information-theoretic analysis is done later from the raw logs.

> **Status of the committed results.** `runs/sample_mock/`, `runs/memory_mock/` and `runs/stage1_mock_sample/` were produced with the **mock LLM backend**, a scripted stand-in used because the development machine had no GPU. They show that the pipeline and analysis work; **they are not findings**. Every mock table and figure is stamped with this warning. Run the `configs/qwen_*.yaml` configs on a GPU machine to get real results.

## Repository layout

```
transmitter/        existing Tx package (unchanged): schema, dataset generator, template encoders, Qwen extractor
emergent/
  llm/              shared LLM backends: Qwen2.5-VL (transformers) and a deterministic mock; tokenizer wrappers
  tx/               Tx adapters: the existing template modes plus the new free-form `llm_free` mode
  rx/               Rx agent, robust JSON parsing/validation/retries, renderer
  channel/          token-budget truncation + pluggable noise function (identity for now)
  evaluation/       programmatic scorer (SSIM, MSE, dominant colour, attribute accuracy), optional LLM judge;
                    stage 2: image similarity (DINOv2/CLIP, rank among all photos) and Tx/Rx/judge 0-10 scores
  tasks/            pluggable dataset/task plugins: shapes (stage 1); photos (stage 2, generative reconstruction)
  imagegen/         stage 2: text-to-image generators (SD-Turbo via diffusers; mock)
  feedback/         the Coach (feedback agent), feedback levels, Coach-vs-evaluator check, memory updater
  agent_memory.py   persistent, bounded, versioned notes for Tx and Rx
  memory.py         legacy sliding window of recent episodes (config section `history`)
  progress.py       debugging view: success per episode, success rate per game/condition/run
  runner/           config loading and the episode loop
  analysis/         entropy estimators, measures, English baselines, report + figures; descriptive.py: message statistics
configs/            YAML experiment configs (mock and Qwen)
data/               20-image dataset (seed 7), data/stage1/ (30 single-shape images, seed 11), data/stage2/ (40 photos) and data/reference/ English corpus
scripts/            stage2_photos.py: builds the photo dataset from Wikimedia Commons
runs/               logs and analysis of the committed sample runs (mock)
results/            raw outputs of the real (GPU) runs, one README per stage
tests/              pytest suite (runs without GPU or network)
NOTES.md            one-page design decisions, limitations and the noise plug-in
```

## Install

Python 3.10 to 3.13 (tests pass on 3.10, 3.11, 3.12 and 3.13). `requirements.txt` lists minimum versions, so pip picks versions that match your Python. `requirements-lock-py313.txt` has the exact versions of the Python 3.13 test machine.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
pip install -e . --no-deps
```

For the real model, on a machine with a GPU and access to huggingface.co:

```bash
pip install -r requirements-model.txt
```

## Run everything

Tests (mock LLM, about 30 s):

```bash
python -m pytest
```

Smallest end-to-end dry run (mock LLM, 4 images), then its analysis:

```bash
python -m emergent.runner.run --config configs/dry_run.yaml
```

```bash
python -m emergent.analysis.report --run-dir runs/dry_run
```

Reproduce the committed sample runs (mock LLM):

```bash
python -m emergent.runner.run --config configs/sample_mock.yaml --overwrite && python -m emergent.analysis.report --run-dir runs/sample_mock
```

```bash
python -m emergent.runner.run --config configs/memory_mock.yaml --overwrite && python -m emergent.analysis.report --run-dir runs/memory_mock
```

Real experiments (Qwen2.5-VL-3B-Instruct; Tx and Rx share one loaded model):

```bash
python -m emergent.runner.run --config configs/qwen_baseline.yaml
```

```bash
python -m emergent.runner.run --config configs/qwen_budget_ladder.yaml
```

```bash
python -m emergent.runner.run --config configs/qwen_memory.yaml
```

```bash
python -m emergent.analysis.report --run-dir runs/qwen_budget_ladder
```

Before a long run, a quick real-model smoke test on 2 images:

```bash
python -m emergent.runner.run --config configs/qwen_baseline.yaml --set dataset.limit=2 --seeds 0 --output-dir runs/qwen_smoke
```

### Configuration and CLI

Every option lives in a YAML file (defaults: `emergent/runner/config.py`). On the command line you can use the shortcuts `--model`, `--temperature`, `--rounds`, `--episodes`, `--seeds`, `--token-budgets inf 50 20 10 5`, `--output-dir` and `--dry-run` (forces the mock), or override any key generically:

```bash
python -m emergent.runner.run --config configs/qwen_baseline.yaml --set channel.token_budgets=[null,10] --set history.enabled=[false,true]
```

Terms: a **condition** is (Tx mode, token budget, feedback level, memory mode, history on/off). A **game** is one condition with one seed. Feedback, the history window and `per_run` memory are reset at the start of each game. An **episode** is one image. `rounds` is the number of passes over the dataset per game, and `--episodes` caps the episodes per game. Each episode's seed is derived from (seed, condition, round, image), so runs are reproducible; the test suite checks this.

### Tx modes

| mode | who writes the message | can adapt? |
|---|---|---|
| `llm_free` (new) | the LLM, from the image; optionally told the budget and shown memory | yes |
| `natural_language`, `json`, `vector` | the existing deterministic templates in `transmitter/communication`, applied to attributes the VLM extracted from the image (`tx.extractor: backend`) or to ground truth (`ground_truth`, the existing oracle `MockExtractor`) | no: fixed reference schemes |

### History window (legacy, switchable)

`history.enabled: [false, true]` (formerly `memory.enabled`, still accepted with a deprecation warning) runs both settings. With history on, Tx and Rx see the last `window` episodes in their prompts. This is in-context adaptation; no weights change. `tx_feedback` (`none | score | reconstruction`) and `rx_feedback` (`none | score | ground_truth`) control how much outcome information they get. `ground_truth` shows Rx the true attributes of *past* episodes as text. Rx never sees an image, and never sees the current episode's answer. Details are in `emergent/memory.py`. The stage-1 **notes memory** below is separate from this window and is the recommended mechanism.

## Stage 1: Coach, memory and logging

The goal of stage 1 is **reliable communication**: Rx consistently reconstructs the right shape, colour, position and size. An episode is a **success** when the reconstruction matches exactly (`exact_match`: right count, and every object right on all four attributes). Stage 1 was closed on 2026-12-08 without reaching reliable communication (baseline 38%, perception ceiling 63%). Stage 2 moved to generative reconstruction, because Rx's closed answer vocabulary was the main source of failures. See [`results/stage1/README.md`](results/stage1/README.md).

### Pipeline per episode

```
load Tx/Rx notes from disk ─► Tx(image, notes, last feedback) ─► channel(budget → noise) ─► Rx(text, notes, last feedback)
   ─► render ─► evaluator (success, task_score, error tags = ground truth)
   ─► feedback: none | scores_only | Coach LLM (diagnostic | prescriptive), checked against the evaluator
   ─► memory update (agent reflects, or the Coach writes) ─► prune if over budget ─► save + snapshot ─► log
```

Tx and Rx notes are private: only the message crosses the channel. The Coach sees both sides.

### The four experimental conditions

| # | condition | `feedback.level` | `memory.mode` |
|---|---|---|---|
| 1 | baseline: no feedback, no memory | `none` | `none` |
| 2 | memory only: agents reflect on evaluator scores | `scores_only` | `per_run` (or `persistent_across_runs`) |
| 3 | Coach feedback only (last feedback shown in the next prompt) | `diagnostic` or `prescriptive` | `none` |
| 4 | Coach feedback and memory (full system) | `diagnostic` or `prescriptive` | `per_run` (or `persistent_across_runs`) |

Each condition can be combined with any token budget (`channel.token_budgets`, unlimited by default) and run with several seeds (`experiment.seeds`). List the conditions explicitly with `experiment.conditions` (as in `configs/stage1_*.yaml`). Without that list, the runner uses the full grid `tx.modes × channel.token_budgets × feedback.levels × memory.modes × history.enabled`.

### Commands

Stage 1 with the mock LLM, all four conditions (3 seeds × 30 images × 2 rounds, about 45 s on CPU), then the progress view:

```bash
python -m emergent.runner.run --config configs/stage1_mock.yaml
```

```bash
python -m emergent.progress --run-dir runs/stage1_mock
```

Add `--episodes` to print every episode. The view writes `progress/episodes.csv` and `progress/summary.csv`: success rate per game (condition × seed), per condition and per run, success in the first and second half, Rx valid rate, Coach consistency and the most frequent error tags.

Stage 1 on the real model (GPU). Without a local NVIDIA GPU, use Google Colab: open [`notebooks/stage1_colab.ipynb`](https://colab.research.google.com/github/emilynunezordonez/Analysis-of-emergent-language-between-LLM-AI-Agents/blob/staging-Emily/notebooks/stage1_colab.ipynb) (T4 GPU, `float16`, results saved to Google Drive). Locally: smoke test first, then the full run:

```bash
python -m emergent.runner.run --config configs/stage1_qwen.yaml --episodes 3 --seeds 0 --output-dir runs/stage1_qwen_smoke
```

```bash
python -m emergent.runner.run --config configs/stage1_qwen.yaml
```

```bash
python -m emergent.progress --run-dir runs/stage1_qwen
```

A single condition from the command line, for example the full system with prescriptive feedback, memory that survives runs, and a reset first:

```bash
python -m emergent.runner.run --config configs/stage1_qwen.yaml --set experiment.conditions=null --feedback-levels prescriptive --memory-modes persistent_across_runs --reset-memory
```

### Config options (new)

| key | values (default first) | meaning |
|---|---|---|
| `dataset.name` | `shapes` \| `photos` (stub) | task plugin (`emergent/tasks`); switching datasets is a config change |
| `dataset.stage`, `dataset.data_dir`, `dataset.limit` | `1`, `data`, `null` | logged with every episode |
| `dataset.generate` | `{count: 20, seed: 7, min_objects: 1, max_objects: 3, distinct_positions: true}` | used only if `data_dir` has no `metadata.json` |
| `feedback.levels` (or `feedback.level`) | `[none]`; `scores_only`, `diagnostic`, `prescriptive` | see the conditions above |
| `feedback.show_last` | `true` | show the last episode's feedback in the next prompt |
| `feedback.rx_sees_ground_truth` | `false` | whether Rx's feedback may reveal the true source |
| `feedback.tx_sees_reconstruction` | `false` | whether Tx is told what Rx rebuilt |
| `coach.backend` | `null` (the shared model) or a backend section, e.g. `{type: qwen, model_id: ...}` | Coach model |
| `coach.max_retries`, `coach.generation` | `2`, `{temperature: 0.0, max_new_tokens: 512}` | |
| `coach.sees_ground_truth_label` | `true` | give the Coach the dataset label as text, besides the two images |
| `coach.leak_policy` | `redact` \| `flag` | what to do with ground-truth terms in Rx feedback when `rx_sees_ground_truth` is false |
| `memory.modes` (or `memory.mode`) | `[none]`; `per_run`, `persistent_across_runs` | |
| `memory.updater` | `self` \| `coach` | who rewrites the notes (`coach` needs an LLM Coach level) |
| `memory.max_tokens` | `400` | notebook budget in the model's tokens (the message budget does not apply to memory) |
| `memory.prune` | `summarize` \| `drop_oldest` | `summarize` asks the updater to compress, then drops the oldest items if still too long |
| `memory.store_dir`, `memory.namespace`, `memory.reset` | `memory_store`, `default`, `false` | where `persistent_across_runs` notes live; `reset` (or `--reset-memory`) wipes them first |
| `memory.max_retries`, `memory.generation` | `1`, `{temperature: 0.0, max_new_tokens: 512}` | |
| `experiment.conditions` | `null` | explicit list of `{feedback_level, memory_mode, tx_mode, token_budget, history, name}` |
| `logging.save_images` | `-1` | source + reconstruction PNGs per game (`-1` = all) |
| `backend.mock.*` | `malformed_rate`, `tx_omit_rate`, `coach_malformed_rate`, `coach_hallucination_rate`, `memory_malformed_rate` | mock-only failure and "sloppiness" knobs |

New CLI shortcuts: `--feedback-levels`, `--memory-modes`, `--memory-updater`, `--reset-memory`, `--dataset`, `--overwrite`.

The runner **refuses to write into an output directory that already holds a run** (a non-empty `episodes.jsonl`). Use a new `--output-dir`, or add `--overwrite` to replace the old run, including its images and memory. It prints one line per episode (success, task score, seconds for Tx, Rx, Coach and memory) and records the hardware (CUDA, GPU name, model device) in `manifest.json`.

### Feedback levels and the Coach

- `scores_only`: no LLM. Each agent sees the evaluator verdict and per-attribute accuracies.
- `diagnostic`: the Coach (same model by default) sees the source image, the rendered reconstruction, Tx's message (sent and received), Rx's parsed reconstruction and the evaluator scores. It returns JSON: `assessment`, `error_tags` (`wrong_shape`, `wrong_colour`, `wrong_position`, `wrong_size`, `wrong_count`, `ambiguous_message`, `malformed_output`, `none`), `tx_feedback` {`missed_or_confused`, `keep`}, `rx_feedback` {`misinterpreted`, `do_differently`} and `overall`. It must not propose wording. Any `suggestions` it returns are stripped and logged.
- `prescriptive`: the same, plus `suggestions` (concrete wording or conventions) for each agent.
- Replies are parsed robustly: JSON is extracted from prose or code fences, tags are normalised, and replies are retried with the error. If no valid reply is obtained, the agents get `scores_only` feedback for that episode, and `coach.fallback` is logged.
- **The Coach is not the judge.** `coach.check` compares its claims with the evaluator. It records hallucinated tags (claimed, but the evaluator says that attribute was right), missed tags, `inflated` (said success on a failed episode), `deflated`, tag precision and recall, and `consistent`. `ambiguous_message` cannot be verified and is listed separately.
- With `rx_sees_ground_truth: false`, the Coach is told not to reveal the source to Rx. A lexical guard then redacts true attribute values that Rx could not have read in the message, and logs them in `coach.leak_terms_found`. It also guards Rx notes written by the Coach.

### Memory

One notebook per agent: `tx.json` / `rx.json` (+ a `.md` rendering), with sections `conventions`, `worked`, `failed` and `notes`. Each item records the version it was added in. The notebook is loaded from disk at the start of every episode and injected into the agent's prompt as Markdown. After the episode it is **rewritten** (not appended) by the agent (`self`: "reflect and update your notes") or by the Coach. If it goes over `memory.max_tokens` (counted with the model's tokenizer), it is pruned, and every prune is a `prune` event in `memory_events.jsonl`. If an update reply cannot be parsed, the old notebook is kept and `update_failed` is logged.

- `per_run`: `runs/<run>/memory/<condition>/seed<s>/live/`, reset at the start of each game.
- `persistent_across_runs`: `<store_dir>/<namespace>/<condition>/seed<s>/`, so the same pair (condition, seed) continues in the next run.
- Snapshots after every episode: `runs/<run>/memory/<condition>/seed<s>/snapshots/ep0003_tx_v0004.json` with `episode_id`, `timestamp_utc`, `version`, `token_count`, `content`, `rendered`.

## Stage 2: photos and generative reconstruction

This is the task as the project defines it.
- Tx describes a photo with as much detail as it can.
- Rx reconstructs the photo from the description alone.
- Both agents then see the source and the reconstruction and score the result, and a third agent scores it as an anchor.

Rx reconstructs by writing a prompt for an image generator: Rx's answer is free text, with no answer vocabulary. In stage 1, the answer vocabulary (the 5-cell grid) caused most failures and framed the language.

### Pipeline per episode

1. **Tx** sees the photo (40 openly licensed photos, `data/stage2/`) and writes a message.
2. **Channel**: unchanged; token limits apply here in a later stage.
3. **Rx** reads the message and writes a prompt. It is told that the generator reads only about the first 60 words.
4. **Image generator**: SD-Turbo, 512 × 512, 4 steps. It is fixed and seeded per episode, so the same prompt gives the same image. It reads at most 75 CLIP tokens; the log records how many the prompt had and what was read.
5. **Evaluation**, four independent measurements:
   - **Image similarity.** DINOv2 (primary) and CLIP embeddings give the cosine similarity between source and reconstruction. They also give the **rank** of the source among all 40 photos, the chance-level **floor**, and whether the most similar photo has the right **category**.
     - `success` means rank 1: the reconstruction is closer to its own source than to any other photo.
     - `task_score` = 1 − (rank − 1)/39.
   - **Tx's own score**, **Rx's own score** and a **judge's score**, each 0–10. They use the same instruction and the same two images; only one role sentence differs. Each is a fresh chat: no notes, and nothing is kept or shown to anyone afterwards. When an agent's own score is consistently above the judge and the similarity, it is over-rating its work (the "lying" signal).
6. **Feedback and memory**, as at the end of stage 1: free-text notes, rewritten every 5 episodes, and no Coach.
   - With `outcome_as: image`, Tx sees each source photo next to the image generated from Rx's prompt.
   - Rx sees the source photo and the image generated from its own prompt. Rx never saw the generator's output during the exchange, so this is how it can learn what its prompts produce.

### Conditions and calibration

| Config | What | Seeds × episodes |
|---|---|---|
| `stage2_passthrough_qwen.yaml` | Calibration: Tx's message goes straight to the generator, with no Rx model (`rx.mode: passthrough`) | 1 × 40 |
| `stage2_baseline_qwen.yaml` | 1. Baseline: no feedback, no memory | 3 × 80 |
| `stage2_scores_qwen.yaml` | 2. The evaluator's numbers + free notes, reflect every 5 | 3 × 80 |
| `stage2_outcome_qwen.yaml` | 3. As 2, plus outcome images while the notes are rewritten | 3 × 80 |

80 episodes = 40 photos × 2 rounds. All configs use the same models and precision (Qwen2.5-VL-7B 4-bit, float16), so runs on Colab and on a local GPU compare. Only the timing differs.

The Coach and the stage-1 shapes judge (`evaluation.llm_judge`) are not available for photos, and the config check refuses them.

### Commands

The mock check runs on CPU in seconds and needs `data/stage2`:

```bash
python -m emergent.runner.run --config configs/stage2_mock.yaml --output-dir runs/stage2_mock --overwrite
```

On a GPU, run the calibration first. This is one command per condition; each seed goes to its own folder, and finished seeds are skipped:

```bash
python -m emergent.runner.seeds --config configs/stage2_passthrough_qwen.yaml --seeds 0 --out-root results/stage2/01_calibration --name stage2_passthrough
```

```bash
python -m emergent.runner.seeds --config configs/stage2_baseline_qwen.yaml --seeds 0 1 2 --out-root results/stage2/02_baseline --name stage2_baseline
```

```bash
python -m emergent.runner.seeds --config configs/stage2_scores_qwen.yaml --seeds 0 1 2 --out-root results/stage2/05_scores_notes_v2 --name stage2_scores
```

```bash
python -m emergent.runner.seeds --config configs/stage2_outcome_qwen.yaml --seeds 0 1 2 --out-root results/stage2/06_outcome_images_v2 --name stage2_outcome
```

5-token limit (next): the channel carries only the first 5 tokens of Tx's message, and Tx is told so. There are two conditions:
- **control:** the limit alone, with no feedback and no notes, 1 round;
- **notes:** the same limit plus evaluator numbers, free notes and outcome images, 2 rounds.

Tx, Rx and the judge score every 4th episode (`evaluation.agent_score_every: 4`).

```bash
python -m emergent.runner.seeds --config configs/stage2_limit5_control_qwen.yaml --seeds 0 1 2 --out-root results/stage2/07_limit5_control --name stage2_limit5_control
```

```bash
python -m emergent.runner.seeds --config configs/stage2_limit5_notes_qwen.yaml --seeds 0 1 2 --out-root results/stage2/08_limit5_notes --name stage2_limit5_notes
```

Token cost (next): no limit on the channel, but Tx is told that each token costs 0.01 points (`evaluation.token_cost`). The score of an episode is 1 if the reconstruction is correct (0 if not) minus 0.01 per token. It is logged as `reward`, with `message_tokens`, and shown to the agents in the notes condition. Success is measured as in every other run. There are two conditions:
- **control:** the cost alone, with no feedback and no notes, 1 round;
- **notes:** the same cost plus evaluator numbers, free notes and outcome images, 4 rounds.

```bash
python -m emergent.runner.seeds --config configs/stage2_cost_control_qwen.yaml --seeds 0 1 2 --out-root results/stage2/09_cost_control --name stage2_cost_control
```

```bash
python -m emergent.runner.seeds --config configs/stage2_cost_notes_qwen.yaml --seeds 0 1 2 --out-root results/stage2/10_cost_notes --name stage2_cost_notes
```

Token cost + score table (next): the same cost, plus two changes:
- each agent sees a table of its own last 10 episodes with the evaluator's numbers (`feedback.recent_table: 10`), in every episode and in every reflection;
- generation stops once the output loops (`stop_loops: true`; the runaway emoji messages of 09–10).

There are two conditions:
- **11:** run 10 plus the table, 4 rounds;
- **12:** the table without notes, 4 rounds.

```bash
python -m emergent.runner.seeds --config configs/stage2_cost_table_notes_qwen.yaml --seeds 0 1 2 --out-root results/stage2/11_cost_table_notes --name stage2_cost_table_notes
```

```bash
python -m emergent.runner.seeds --config configs/stage2_cost_table_qwen.yaml --seeds 0 1 2 --out-root results/stage2/12_cost_table --name stage2_cost_table
```

5-token limit + score table (next): run 08 plus:
- the instruction "as much detail as you can **within the limit**" (`tx.detail_within_limit`);
- the score table, last in the prompt, with a neutral pointer to compare correct and incorrect rows, also during reflection (`feedback.table_pointer`);
- the loop stop; 4 rounds.

Run 14 adds private reasoning before the message (`tx.reason_first`).

```bash
python -m emergent.runner.seeds --config configs/stage2_limit5_table_qwen.yaml --seeds 0 1 2 --out-root results/stage2/13_limit5_table --name stage2_limit5_table
```

```bash
python -m emergent.runner.seeds --config configs/stage2_limit5_table_reason_qwen.yaml --seeds 0 1 2 --out-root results/stage2/14_limit5_table_reason --name stage2_limit5_table_reason
```

Run 15 is run 13 plus a column in Tx's score table with the receiver's prompt ("what the receiver understood"):

```bash
python -m emergent.runner.seeds --config configs/stage2_limit5_table_partner_qwen.yaml --seeds 0 1 2 --out-root results/stage2/15_limit5_table_partner --name stage2_limit5_table_partner
```

On Colab, use [`notebooks/stage2_colab.ipynb`](https://colab.research.google.com/github/emilynunezordonez/Analysis-of-emergent-language-between-LLM-AI-Agents/blob/staging-Emily/notebooks/stage2_colab.ipynb).

### The photo dataset

`data/stage2/` holds the photos, built by `scripts/stage2_photos.py` (search → contact sheets → hand selection → build; Wikimedia's robot policy requires `--contact` with a URL or email):
- `images/*.jpg`: centred square crops, 512 × 512.
- `metadata.json`: category, a few attributes and a caption per photo, plus the license data.
- `ATTRIBUTION.md`: author, license and source of every photo.

All photos come from Wikimedia Commons, licensed public domain, CC0, CC BY or CC BY-SA. The labels are used only to analyse errors; the agents never see them. The 40 photos in `data/stage2` (8 per category) have hand-checked labels (`"checked": true`); see `data/stage2/README.md`.

### Descriptive statistics

```bash
python -m emergent.analysis.descriptive results/stage2/02_baseline/stage2_baseline_seed* --out results/stage2/02_baseline/descriptive
```

The command writes per-message, per-condition/seed/round and word-frequency tables for Tx's messages and Rx's prompts: length, vocabulary, repetition and frequencies. `emergent.runner.seeds` writes them automatically at the end. See `results/README.md`.

## Running on your own GPU (Linux / Ubuntu)

The same configs run on any machine with an NVIDIA GPU of at least about 12 GB. Smaller GPUs may run out of memory in the 10-image reflections. You need:
- an NVIDIA driver (`nvidia-smi` must work);
- Python 3.10–3.12;
- access to huggingface.co, to download about 22 GB of models the first time.

1. Get the code and create an environment:

```bash
git clone -b staging-Emily https://github.com/emilynunezordonez/Analysis-of-emergent-language-between-LLM-AI-Agents.git
```

```bash
cd Analysis-of-emergent-language-between-LLM-AI-Agents
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

2. Install. `requirements-model.txt` pins torch 2.6.0, whose default wheel is for CUDA 12.4. If `nvidia-smi` shows an older CUDA version, first install the matching torch wheel from https://pytorch.org, then remove the torch and torchvision lines from the file.

```bash
pip install -r requirements.txt -r requirements-model.txt
```

```bash
pip install -e . --no-deps
```

3. Check the install and the GPU. The tests use mock models and take about 40 s:

```bash
python -m pytest -q
```

```bash
python -m emergent.gpu_check
```

4. Run the calibration and the conditions with the `emergent.runner.seeds` commands above. They write straight into `results/stage2/`. A run takes hours, so start it in `tmux` or with `nohup` so that closing the terminal does not stop it:

```bash
nohup python -m emergent.runner.seeds --config configs/stage2_baseline_qwen.yaml --seeds 0 1 2 --out-root results/stage2/02_baseline --name stage2_baseline > baseline.log 2>&1 &
```

5. Commit the results with your name and push them:

```bash
git add results/stage2
```

```bash
git commit -m "Stage 2: baseline runs"
```

```bash
git push origin staging-Emily
```

**Do not change** `torch_dtype` or `quantization`, even if your GPU has room for more. Keeping the configs the same keeps your runs comparable with Colab runs.

## Outputs

`runs/<name>/` contains:

| file | content |
|---|---|
| `manifest.json` | resolved config, model and Coach model, task and its tag vocabulary, condition list, item ids, git commit, package versions |
| `episodes.jsonl` | one complete raw record per episode (schema below) |
| `episodes.csv` | the flat fields, one row per episode |
| `failures.jsonl` | Tx errors, invalid Rx output, Coach replies that never parsed, failed memory updates (with raw outputs) |
| `memory_events.jsonl` | `reset`, `load`, `update`, `update_failed`, `prune` (with removed items and the summarize call), `leak_redacted` |
| `memory/<condition>/seed<s>/` | `live/` notebooks (`per_run`) and `snapshots/` |
| `images/<condition>/seed<s>/ep0000_<image>_source.png`, `..._recon.png` | source and reconstruction |
| `progress/` | written by `python -m emergent.progress` |

### Episode log schema (`episodes.jsonl`)

| field | content |
|---|---|
| `run_id`, `episode_id`, `condition_id`, `condition`, `seed`, `episode_seed`, `round`, `episode_index`, `started_utc`, `finished_utc` | identification |
| `config` | model, tokenizer, Tx/Rx temperature, token budget, noise, feedback level, `rx_sees_ground_truth`, memory mode/updater/max_tokens/prune, dataset and stage |
| `image_id`, `image_path`, `source_image_path`, `source_label`, `source_objects` | the source and its ground truth |
| `tx.prompt_messages` | the exact chat sent (system + user incl. injected notes and feedback, image paths) |
| `tx.injected_notes`, `tx.injected_feedback`, `tx.raw_outputs`, `tx.output_token_count`, `tx.message`, `tx.token_ids`, `tx.tokens`, `tx.token_count`, `tx.char_count`, `tx.word_count`, `tx.errors`, `tx.latency_seconds` | Tx output; ids from **the model's own tokenizer** |
| `channel.sent_message`, `channel.after_budget_message`, `channel.received_message`, `channel.received_token_ids`, `channel.received_token_count`, `channel.truncated`, `channel.token_budget`, `channel.noise`, `channel.noise_params` | the message before and after the channel |
| `rx.prompt_messages` (full chat incl. retries), `rx.injected_notes`, `rx.injected_feedback`, `rx.raw_outputs`, `rx.attempts`, `rx.retries`, `rx.valid`, `rx.fallback`, `rx.errors`, `rx.parse_errors_per_attempt`, `rx.reconstruction`, `rx.reconstruction_label`, `rx.reconstruction_path`, `rx.latency_seconds` | Rx, raw and parsed |
| `metrics` | `success`, `task_score`, SSIM, MSE, dominant colour and ΔE, count / shape / colour / size / position accuracy, attribute score, object precision and recall, `exact_match` |
| `evaluator` | `success`, `task_score`, `error_tags` (the ground-truth tags) |
| `feedback` | `level`, the feedback text shown next to Tx and Rx, `rx_true_source` |
| `coach` | `prompt_messages`, `raw_outputs`, `attempts`, `parse_ok`, `errors`, `warnings`, `feedback` (parsed, after the leak guard), `stripped_suggestions`, `leak_terms_found`, `check` (Coach vs evaluator), `latency_seconds`, `fallback`; `null` without an LLM Coach |
| `memory` | `mode`, `updater`, `max_tokens`; per agent (`tx`, `rx`): `before` / `after` (`version`, `token_count`, `content`, `rendered`), `diff` (added/removed per section + unified diff), `snapshot_path`, `live_path`, `update` (prompt, raw outputs, parse result), `prune_events`, `leak_terms_found`; `history` (legacy window) |
| `latency` | Tx, Rx, Coach, memory update and wall-clock seconds |
| `model`, `judge` | backend, model id, tokenizer, decoding parameters (with seeds); optional LLM judge |

## Analysis

`python -m emergent.analysis.report --run-dir <run>` computes these measures for each condition (and for each round when `rounds > 1`), on the *received* message by default (`--field sent` for the full Tx output):

- **Entropy:** unigram token and character entropy, and conditional (bigram) entropy H(Xₜ | Xₜ₋₁). Each uses the Miller–Madow correction plus the bootstrap bias-corrected estimate with 95% **basic**-bootstrap CIs over messages.
- **Message measures:** length distributions, vocabulary size, type–token ratio, and redundancy 1 − H/Hmax (with Hmax from the observed alphabet, and from the full tokenizer vocabulary for real models).
- **Compression:** gzip, zlib, bz2 and lzma bits per character, raw and header-corrected.
- **Performance:** task score against these measures, plus a token-budget ladder plot.
- **English baselines** tokenized with the same tokenizer: (a) the existing English template applied to the same images (same content); (b) windows from a public-domain English text (`data/reference/carroll-alice.txt`, see `SOURCE.md`) whose lengths match the unconstrained `llm_free` messages. The unconstrained `llm_free` condition itself is the model's own default English.

**Small-sample caveat.** Entropy estimates from few messages are biased low. Each row reports tokens per type, N/K, for unigrams and bigrams, and is flagged `undersampled` when N/K < 10. Don't interpret flagged rows. Unigram bits per token is not information per message: a compact code can have *higher* per-token entropy but far fewer tokens (the mock run shows exactly this). Use `est_bits_per_message_unigram`, compression bytes per message and task score together.

## Sample-run results (MOCK backend, pipeline check only)

The full table is in `runs/sample_mock/analysis/tables/summary.md`: 800 episodes covering 4 modes × 5 budgets × 2 seeds × 20 images. With the mock, the curves behave as the pipeline should. Truncation lowers the score of template modes in order of verbosity (json < natural_language < vector at a budget of 10). The budget-aware `llm_free` mock switches to codes and stays at score 1.0 down to 10 tokens. Rx retries recovered 55 of the 56 episodes that needed a retry, and 1 episode fell back to a blank canvas and was logged. The mock's behaviour is scripted, so none of this says anything about Qwen.

`runs/stage1_mock_sample/` holds the four stage-1 conditions (6 variants) on 12 single-shape images, seed 0, mock backend. Success rates: baseline 0.42, memory only 0.75, Coach only 0.42 (diagnostic) / 0.67 (prescriptive), full system 0.67 / 0.75. These differences are produced by the mock's script (`tx_omit_rate`), so they show that feedback and memory reach the agents, **not** that they help a real model. Real stage-1 numbers need `configs/stage1_qwen.yaml` on a GPU.

## Adding noise later

Register a function and select it in the config; no other code changes:

```python
from emergent.channel import register_noise

@register_noise("token_dropout")
def token_dropout(text, tokenizer, rng, p=0.1):
    return tokenizer.decode([i for i in tokenizer.encode(text) if rng.random() >= p])
```

```yaml
channel: {token_budgets: [null], noise: {name: token_dropout, params: {p: 0.1}}}
```

The channel applies the budget first, then the noise, with a per-episode seeded `rng`, and logs both the sent and the received messages.

## Original Tx baseline (unchanged)

`python -m transmitter.main --data-dir data --output-dir results --count 20 --seed 7` still runs the original template-only baseline into `results/`. Vector encoding: 13 integers `[object_count, (shape, colour, position, size) × 3]`, zero-padded; codes are shape `circle=1, square=2, triangle=3`; colour `red=1, blue=2, green=3, yellow=4`; position `centre=1, upper-left=2, upper-right=3, lower-left=4, lower-right=5`; size `small=1, medium=2, large=3`.
