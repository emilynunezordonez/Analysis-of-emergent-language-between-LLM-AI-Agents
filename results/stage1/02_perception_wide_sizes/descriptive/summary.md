# Descriptive statistics of the messages

Runs: `stage1_perception_3B_784px`, `stage1_perception_7B_4bit`, `stage1_perception_7B_4bit_784px`, `stage1_perception_wide_sizes`, `stage1_qwen_partial_baseline_seed0`, `stage1_qwen_smoke`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-diagnostic__mem-none` | 3 | 0.0 | 9.0 | 9 | 6.667 | 15 | 0.75 | 0.7333 | 3 | 0.1294 | size:3; medium:2; bottom:2; center:2; yellow:1; square:1; right:1; corner:1; blue:1; triangle:1 |
| `llm_free__budget-inf__fb-diagnostic__mem-per_run` | 3 | 0.6667 | 8.333 | 8 | 6.0 | 10 | 0.5556 | 0.5 | 3 | 0.5238 | large:3; top:3; corner:3; triangle:2; left:2; blue:1; square:1; right:1; red:1; yellow:1 |
| `llm_free__budget-inf__fb-scores_only__mem-per_run` | 3 | 0.3333 | 10.667 | 10 | 7.667 | 20 | 0.8696 | 0.85 | 3 | 0.0 | medium:2; size:2; bottom:2; green:1; triangle:1; center:1; blue:1; square:1; large:1; centered:1 |
| `stage1_perception_3B_784px:json__budget-inf__fb-none__mem-none` | 30 | 0.3 | 18.8 | 20.0 | 8.4 | 17 | 0.0675 | 0.1176 | 14 | 0.5719 | objects:28; shape:28; colour:28; position:28; size:28; medium:27; centre:24; red:14; square:10; circle:10 |
| `stage1_perception_7B_4bit:json__budget-inf__fb-none__mem-none` | 30 | 0.1667 | 19.7 | 20.0 | 8.7 | 20 | 0.0766 | 0.1 | 23 | 0.4699 | objects:29; shape:29; colour:29; position:29; size:29; centre:18; small:17; red:14; triangle:10; square:10 |
| `stage1_perception_7B_4bit_784px:json__budget-inf__fb-none__mem-none` | 30 | 0.6333 | 20.6 | 21.0 | 9.0 | 20 | 0.0741 | 0.0 | 25 | 0.5004 | objects:30; shape:30; colour:30; position:30; size:30; red:14; centre:12; medium:12; small:11; triangle:10 |
| `stage1_perception_wide_sizes:json__budget-inf__fb-none__mem-none` | 30 | 0.6333 | 20.6 | 21.0 | 9.0 | 20 | 0.0741 | 0.0 | 25 | 0.5004 | objects:30; shape:30; colour:30; position:30; size:30; red:14; centre:12; medium:12; small:11; triangle:10 |
| `stage1_qwen_partial_baseline_seed0:llm_free__budget-inf__fb-none__mem-none` | 25 | 0.48 | 8.2 | 7 | 5.6 | 33 | 0.2357 | 0.2727 | 25 | 0.1326 | size:11; centered:11; small:11; red:11; square:9; triangle:8; medium:8; blue:7; circle:6; corner:6 |
| `stage1_qwen_smoke:llm_free__budget-inf__fb-none__mem-none` | 3 | 0.3333 | 9.0 | 8 | 6.0 | 13 | 0.7222 | 0.6923 | 3 | 0.2792 | blue:3; medium:2; size:2; centered:2; triangle:1; positioned:1; at:1; center-left:1; of:1; screen:1 |
