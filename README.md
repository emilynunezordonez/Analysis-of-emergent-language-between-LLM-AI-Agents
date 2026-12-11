# Information-theoretic analysis of emergent language between LLM agents

Two LLM agents (Qwen2.5-VL-7B) play a reconstruction game over a **noiseless** channel. The **transmitter (Tx)** sees an image and writes a free-text message. The **receiver (Rx)** sees only that message and must reconstruct the image. Every episode is logged, and the messages are analysed with information-theoretic measures and compared with English.

**Research question:** does the language between LLM agents have lower entropy than standard English?

The project has two stages:

| Stage | Task | Rx answer | Success |
|---|---|---|---|
| 1 | 30 synthetic images, one shape each (3 shapes × 4 colours × 5 positions × 3 sizes) | JSON with the four attributes, drawn with the dataset's code | all four attributes exact |
| 2 | 40 openly licensed photos (cars, bikes, houses, flowers, animals) | a prompt for an image generator (SD-Turbo) | the source photo is the closest of the 40 to the reconstruction (DINOv2) |

In stage 2 the channel was either free, cut to 5 tokens, or charged a cost of 0.01 points per token. The agents are never told how to talk: pressure on the language comes only from the channel or the score.

**Main finding.** The agents spoke English. Their entropy was below general English in stage 1 because the domain is small (English describing the same shapes was just as low), and in stage 2 only under the 5-token limit, which also lowered task success. See `report/` and the per-stage READMEs in `results/`.

## Repository layout

```
emergent/           the experiment
  llm/              Qwen2.5-VL backend (transformers) and a deterministic mock; tokenizer wrappers
  tx/, rx/          transmitter and receiver agents (prompts, parsing, retries)
  channel/          token-limit truncation and pluggable noise function (identity in this project)
  tasks/            task plugins: shapes (stage 1), photos (stage 2)
  imagegen/         stage 2 image generator (SD-Turbo; mock)
  evaluation/       stage 1 scorer (attributes, SSIM, colour), stage 2 image similarity (DINOv2/CLIP rank), agents' own scores
  feedback/         feedback levels, Coach agent, note rewriting (reflection)
  agent_memory.py   private, bounded, versioned notes per agent
  score_table.py    table of an agent's last episodes (stage 2)
  runner/           config loading, episode loop, multi-seed runner
  analysis/         descriptive statistics, entropy estimators, English baselines,
                    stage1_info.py / stage2_info.py: information-theoretic analysis
transmitter/        original template-only transmitter: image schema, dataset generator, template encoders
configs/            YAML config of every experiment (Qwen) and mock configs for tests
data/               stage1/ (30 shapes), stage2/ (40 photos, licences in ATTRIBUTION.md), reference/ (English corpus)
notebooks/          Google Colab notebooks that ran the experiments (T4 GPU)
results/            raw outputs of every run, one README per stage, and the information-theoretic analysis
report/             results and conclusions (LaTeX), figures, and results_metrics.xlsx with all metrics and charts
scripts/            photo dataset builder, report figures and the results workbook
docs/               design decisions
tests/              pytest suite (mock models, no GPU or network)
```

## Install

Python 3.10 to 3.13. `requirements.txt` lists minimum versions; `requirements-lock-py313.txt` has the exact versions of the Python 3.13 test machine.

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

For the real model, on a machine with an NVIDIA GPU and access to huggingface.co:

```bash
pip install -r requirements-model.txt
```

Tests (mock models, about 40 s):

```bash
python -m pytest
```

## Reproducing the experiments

All experiments ran on Google Colab with a T4 GPU (Qwen2.5-VL-7B in 4-bit, float16). The notebooks hold the exact commands:
- [`notebooks/stage1_colab.ipynb`](notebooks/stage1_colab.ipynb)
- [`notebooks/stage2_colab.ipynb`](notebooks/stage2_colab.ipynb)

The same configs run on a local Linux GPU (see below). A quick check of the whole pipeline on CPU, with mock models:

```bash
python -m emergent.runner.run --config configs/stage1_mock.yaml --output-dir /tmp/stage1_mock --overwrite
```

```bash
python -m emergent.runner.run --config configs/stage2_mock.yaml --output-dir /tmp/stage2_mock --overwrite
```

### Stage 1 runs

| Folder in `results/stage1/` | Config | What changes |
|---|---|---|
| `01_perception_narrow_sizes`, `02_perception_wide_sizes` | `stage1_perception_qwen.yaml` | Perception ceiling: Tx alone fills a form |
| `04_full_run_v2` | `stage1_qwen.yaml` | Four conditions: baseline, scores + notes, Coach, Coach + notes |
| `05_outcome_images` | `stage1_outcome_qwen.yaml` | Scores + notes + source and reconstruction images |
| `06_outcome_reflect5` | `stage1_reflect5_qwen.yaml` | As 05, notes rewritten every 5 episodes |
| `07_outcome_reflect5_freenotes` | `stage1_freenotes_qwen.yaml` | As 06, with one free-text notebook |

`03_full_run_v1` is kept for completeness; a third of its memory updates failed, so it is not analysed.

```bash
python -m emergent.runner.seeds --config configs/stage1_qwen.yaml --seeds 0 1 2 --out-root results/stage1/04_full_run_v2 --name stage1_qwen_v2
```

### Stage 2 runs

| Folder | Config | What changes |
|---|---|---|
| `01_calibration` | `stage2_passthrough_qwen.yaml` | Calibration: Tx's message goes straight to the generator (no Rx) |
| `02_baseline` | `stage2_baseline_qwen.yaml` | No pressure, no feedback, no notes |
| `07_limit5_control` | `stage2_limit5_control_qwen.yaml` | 5-token limit, no feedback |
| `08_limit5_notes` | `stage2_limit5_notes_qwen.yaml` | 5-token limit + scores, free notes, outcome images |
| `09_cost_control` | `stage2_cost_control_qwen.yaml` | Token cost, no feedback |
| `10_cost_notes` | `stage2_cost_notes_qwen.yaml` | Token cost + scores, free notes, outcome images (4 passes) |
| `11_cost_table_notes` | `stage2_cost_table_notes_qwen.yaml` | As 10 + table of the last 10 episodes + loop stop |
| `12_cost_table` | `stage2_cost_table_qwen.yaml` | As 11 without notes (reported run: seed 0, partial) |
| `13_limit5_table` | `stage2_limit5_table_qwen.yaml` | 5-token limit + table with pointer + "detail within the limit" |
| `14_limit5_table_reason` | `stage2_limit5_table_reason_qwen.yaml` | As 13 + private reasoning before the message |
| `15_limit5_table_partner` | `stage2_limit5_table_partner_qwen.yaml` | As 13 + the receiver's prompt in Tx's table |

`03_scores_notes` and `04_outcome_images` are kept for completeness; their notes never updated (the reflection step ran out of GPU memory) and they are not analysed. `00_smoke` is a 3-episode check.

```bash
python -m emergent.runner.seeds --config configs/stage2_baseline_qwen.yaml --seeds 0 1 2 --out-root results/stage2/02_baseline --name stage2_baseline
```

The other runs use the same command with their config and folder from the table. Each seed goes to its own folder, finished seeds are skipped, and the descriptive statistics of the finished seeds are written at the end.

### Running on a local GPU (Linux)

Any NVIDIA GPU with about 12 GB or more. Install as above, including `requirements-model.txt`. That file pins torch 2.6.0 (CUDA 12.4); for an older CUDA, install the matching torch wheel from https://pytorch.org first. Then check the GPU:

```bash
python -m emergent.gpu_check
```

A run takes hours; start it with `nohup` or in `tmux`. Keep `torch_dtype` and `quantization` as in the configs so that runs stay comparable with the Colab runs.

## Reproducing the analysis and the report

The information-theoretic analysis reads the raw logs in `results/` and writes tables to `results/stage1/info_theory/` and `results/stage2/info_theory/`. Token-level English baselines need the Qwen tokenizer file (`tokenizer.json` from `Qwen/Qwen2.5-VL-7B-Instruct` on Hugging Face):

```bash
python -m emergent.analysis.stage1_info --tokenizer path/to/tokenizer.json
```

```bash
python -m emergent.analysis.stage2_info --tokenizer path/to/tokenizer.json
```

Measures: Shannon entropy per word and per token (Miller–Madow, bootstrap bias correction and intervals, and rarefied to equal sample sizes), conditional entropy, message length, bits per message against the minimum the task needs, redundancy, compression (gzip, bz2, lzma), Zipf slope, distinct messages, and task performance with Wilson intervals. English baselines: English describing the same images (the stage-1 template and the 40 hand-written photo captions) and passages of *Alice's Adventures in Wonderland* (`data/reference/`) matched to each run in number and length of messages.

The workbook and the report figures are built from those tables:

```bash
python scripts/build_results_workbook.py
```

```bash
python scripts/report_figures.py
```

`report/results_metrics.xlsx` has one sheet per group of metrics, with explanations and a chart for each report figure. `report/results_section.tex` and `report/abstract_conclusions.tex` are the results, abstract and conclusions of the report; the scripts above write their figures to `report/figures/` (not kept in the repository; the report's copies are in Overleaf).

## Configuration

### Configuration and CLI

Every option lives in a YAML file (defaults: `emergent/runner/config.py`). On the command line you can use the shortcuts `--model`, `--temperature`, `--rounds`, `--episodes`, `--seeds`, `--token-budgets inf 50 20 10 5`, `--output-dir` and `--dry-run` (forces the mock), or override any key generically:

```bash
python -m emergent.runner.run --config configs/stage2_baseline_qwen.yaml --set evaluation.token_cost=0.02 --seeds 0
```

Terms: a **condition** is (Tx mode, token budget, feedback level, memory mode, history on/off). A **game** is one condition with one seed. Feedback, the history window and `per_run` memory are reset at the start of each game. An **episode** is one image. `rounds` is the number of passes over the dataset per game, and `--episodes` caps the episodes per game. Each episode's seed is derived from (seed, condition, round, image), so runs are reproducible; the test suite checks this.

### Tx modes

All reported runs use `llm_free`. The template modes are fixed reference schemes from the original transmitter.


| mode | who writes the message | can adapt? |
|---|---|---|
| `llm_free` | the LLM, from the image; optionally told the budget and shown memory | yes |
| `natural_language`, `json`, `vector` | the existing deterministic templates in `transmitter/communication`, applied to attributes the VLM extracted from the image (`tx.extractor: backend`) or to ground truth (`ground_truth`, the existing oracle `MockExtractor`) | no: fixed reference schemes |

## Stage 1 details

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

### Config options

| key | values (default first) | meaning |
|---|---|---|
| `dataset.name` | `shapes` \| `photos` | task plugin (`emergent/tasks`); switching datasets is a config change |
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

CLI shortcuts: `--feedback-levels`, `--memory-modes`, `--memory-updater`, `--reset-memory`, `--dataset`, `--overwrite`.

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

- `per_run`: `<output_dir>/memory/<condition>/seed<s>/live/`, reset at the start of each game.
- `persistent_across_runs`: `<store_dir>/<namespace>/<condition>/seed<s>/`, so the same pair (condition, seed) continues in the next run.
- Snapshots after every episode: `<output_dir>/memory/<condition>/seed<s>/snapshots/ep0003_tx_v0004.json` with `episode_id`, `timestamp_utc`, `version`, `token_count`, `content`, `rendered`.


## Stage 2 details

### Pipeline per episode

1. **Tx** sees the photo (40 openly licensed photos, `data/stage2/`) and writes a message.
2. **Channel**: delivers the message unchanged, cuts it to its first 5 tokens (`channel.token_budgets: [5]`), or passes it whole while Tx is charged 0.01 points per token (`evaluation.token_cost`).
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

### The photo dataset

`data/stage2/` holds the photos, built by `scripts/stage2_photos.py` (search → contact sheets → hand selection → build; Wikimedia's robot policy requires `--contact` with a URL or email):
- `images/*.jpg`: centred square crops, 512 × 512.
- `metadata.json`: category, a few attributes and a caption per photo, plus the license data.
- `ATTRIBUTION.md`: author, license and source of every photo.

All photos come from Wikimedia Commons, licensed public domain, CC0, CC BY or CC BY-SA. The labels are used only to analyse errors; the agents never see them. The 40 photos in `data/stage2` (8 per category) have hand-checked labels (`"checked": true`); see `data/stage2/README.md`.


## Outputs of a run

Each run folder (`--output-dir`) contains:

| file | content |
|---|---|
| `manifest.json` | resolved config, model, task, condition list, item ids, git commit, package versions, hardware |
| `episodes.jsonl` | one complete raw record per episode (schema below) |
| `episodes.csv` | the flat fields, one row per episode |
| `failures.jsonl` | Tx errors, invalid Rx output, replies that never parsed, failed memory updates (with raw outputs) |
| `memory_events.jsonl` | `reset`, `load`, `update`, `update_failed`, `prune`, `leak_redacted` |
| `memory/<condition>/seed<s>/` | `live/` notebooks and `snapshots/` |
| `images/<condition>/seed<s>/` | source and reconstruction images |

The runner refuses to write into a folder that already holds a run, unless `--overwrite` is given.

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


## Adding noise

The channel has a plug-in hook for noise, so the same code can study the noisy version of the question. Register a function and select it in the config; no other code changes:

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

## Original Tx baseline

`python -m transmitter.main --data-dir data --output-dir results/tx_baseline --count 20 --seed 7` runs the original template-only baseline into `results/tx_baseline/`. Vector encoding: 13 integers `[object_count, (shape, colour, position, size) × 3]`, zero-padded; codes are shape `circle=1, square=2, triangle=3`; colour `red=1, blue=2, green=3, yellow=4`; position `centre=1, upper-left=2, upper-right=3, lower-left=4, lower-right=5`; size `small=1, medium=2, large=3`.
