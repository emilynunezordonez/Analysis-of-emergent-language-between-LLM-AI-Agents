# Descriptive statistics of the messages

Runs: `stage1_qwen_v2_seed0`, `stage1_qwen_v2_seed1`, `stage1_qwen_v2_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-diagnostic__mem-none` | 90 | 0.3333 | 10.722 | 8.0 | 6.478 | 48 | 0.0823 | 0.3333 | 87 | 0.2449 | size:52; red:43; small:39; medium:32; position:32; triangle:30; square:29; circle:29; shape:29; center:28 |
| `llm_free__budget-inf__fb-diagnostic__mem-per_run` | 90 | 0.4111 | 10.911 | 9.0 | 6.533 | 37 | 0.0629 | 0.2973 | 89 | 0.2853 | size:52; red:42; shape:42; position:42; color:41; small:37; medium:35; square:30; triangle:30; circle:30 |
| `llm_free__budget-inf__fb-none__mem-none` | 90 | 0.3778 | 8.856 | 8.0 | 5.856 | 45 | 0.0854 | 0.2667 | 80 | 0.1631 | size:46; red:41; small:38; medium:33; triangle:30; square:30; centered:29; circle:26; corner:25; bottom:25 |
| `llm_free__budget-inf__fb-scores_only__mem-per_run` | 90 | 0.3889 | 9.644 | 8.0 | 6.311 | 56 | 0.0986 | 0.3929 | 83 | 0.1608 | size:52; red:42; centered:38; medium:37; small:36; square:31; triangle:30; circle:28; bottom:25; blue:24 |
