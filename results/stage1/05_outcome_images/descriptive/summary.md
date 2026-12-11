# Descriptive statistics of the messages

Runs: `stage1_outcome_seed0`, `stage1_outcome_seed1`, `stage1_outcome_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image` | 180 | 0.2278 | 6.8 | 7.0 | 4.872 | 33 | 0.0376 | 0.0909 | 107 | 0.4064 | centered:149; medium:117; size:89; red:84; square:59; triangle:58; circle:55; blue:48; large:46; green:24 |
