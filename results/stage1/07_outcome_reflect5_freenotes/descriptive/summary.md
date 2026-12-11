# Descriptive statistics of the messages

Runs: `stage1_freenotes_seed0`, `stage1_freenotes_seed1`, `stage1_freenotes_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free` | 180 | 0.3778 | 11.222 | 10.0 | 7.017 | 84 | 0.0665 | 0.2976 | 167 | 0.2082 | size:130; medium:100; red:96; centered:88; square:59; triangle:58; circle:56; small:49; blue:48; position:46 |
