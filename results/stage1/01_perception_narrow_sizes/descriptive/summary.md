# Descriptive statistics of the messages

Runs: `stage1_perception_3B_784px`, `stage1_perception_7B_4bit`, `stage1_perception_7B_4bit_784px`, `stage1_perception_qwen`, `stage1_qwen_smoke`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-diagnostic__mem-none` | 3 | 0.0 | 11.0 | 10 | 8.333 | 23 | 0.92 | 0.913 | 3 | 0.0 | the:2; no:2; a:1; large:1; yellow:1; square:1; is:1; centered:1; on:1; canvas:1 |
| `llm_free__budget-inf__fb-diagnostic__mem-per_run` | 3 | 0.0 | 12.333 | 11 | 11.0 | 17 | 0.5152 | 0.4118 | 3 | 0.2941 | a:4; large:3; the:3; white:3; background:3; blue:2; square:2; centered:2; on:2; is:2 |
| `llm_free__budget-inf__fb-none__mem-none` | 3 | 0.3333 | 12.0 | 13 | 10.0 | 23 | 0.7667 | 0.8261 | 3 | 0.1292 | a:3; blue:3; the:3; of:2; redraw:1; triangle:1; positioned:1; at:1; top:1; left:1 |
| `llm_free__budget-inf__fb-scores_only__mem-per_run` | 3 | 0.0 | 30.667 | 30 | 28.0 | 50 | 0.5952 | 0.64 | 3 | 0.1769 | the:11; a:5; is:5; background:3; green:2; triangle:2; at:2; of:2; screen:2; square:2 |
| `stage1_perception_3B_784px:json__budget-inf__fb-none__mem-none` | 30 | 0.3 | 20.233 | 20.0 | 9.0 | 16 | 0.0593 | 0.0625 | 14 | 0.6542 | objects:30; shape:30; colour:30; position:30; size:30; medium:30; centre:23; red:14; triangle:10; square:10 |
| `stage1_perception_7B_4bit:json__budget-inf__fb-none__mem-none` | 30 | 0.0 | 3.367 | 0.0 | 1.5 | 14 | 0.3111 | 0.2857 | 6 | 0.0556 | objects:5; shape:5; square:5; colour:5; position:5; size:5; centre:4; red:3; large:2; small:2 |
| `stage1_perception_7B_4bit_784px:json__budget-inf__fb-none__mem-none` | 30 | 0.0333 | 1.4 | 0.0 | 0.6 | 11 | 0.6111 | 0.3636 | 3 | 0.0 | objects:2; shape:2; circle:2; colour:2; red:2; position:2; size:2; upper-left:1; large:1; lower-right:1 |
| `stage1_perception_qwen:json__budget-inf__fb-none__mem-none` | 30 | 0.2333 | 20.533 | 21.0 | 9.0 | 17 | 0.063 | 0.0588 | 16 | 0.5619 | objects:30; shape:30; colour:30; position:30; size:30; medium:23; upper-left:15; centre:14; red:14; triangle:10 |
