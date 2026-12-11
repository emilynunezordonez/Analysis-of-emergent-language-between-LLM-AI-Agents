# Descriptive statistics of the messages

Runs: `stage1_qwen_seed0`, `stage1_qwen_seed1`, `stage1_qwen_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-diagnostic__mem-none` | 90 | 0.3333 | 10.744 | 8.0 | 6.5 | 48 | 0.0821 | 0.3333 | 87 | 0.2445 | size:52; red:43; small:39; position:32; medium:31; triangle:30; square:29; circle:29; shape:29; center:28 |
| `llm_free__budget-inf__fb-diagnostic__mem-per_run` | 90 | 0.4444 | 10.956 | 8.5 | 6.544 | 45 | 0.0764 | 0.4222 | 86 | 0.2866 | size:55; red:42; medium:41; position:38; shape:37; color:36; small:32; square:30; triangle:30; circle:30 |
| `llm_free__budget-inf__fb-none__mem-none` | 90 | 0.3667 | 8.856 | 8.0 | 5.856 | 45 | 0.0854 | 0.2667 | 80 | 0.1631 | size:46; red:41; small:38; medium:33; triangle:30; square:30; centered:29; circle:26; corner:25; bottom:25 |
| `llm_free__budget-inf__fb-scores_only__mem-per_run` | 90 | 0.3556 | 9.7 | 8.5 | 6.333 | 58 | 0.1018 | 0.4138 | 83 | 0.1546 | size:51; red:42; medium:36; centered:36; small:36; square:31; triangle:30; circle:28; bottom:25; blue:24 |
