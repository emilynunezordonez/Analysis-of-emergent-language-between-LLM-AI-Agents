# Descriptive statistics of the messages

Runs: `stage2_outcome_seed0`, `stage2_outcome_seed1`, `stage2_outcome_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free` | 240 | 0.7 | 62.317 | 59.0 | 46.35 | 1239 | 0.1114 | 0.3559 | 240 | 0.1051 | a:807; the:729; and:404; with:374; is:255; on:182; of:167; in:166; background:160; white:135 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free` | 240 | 0.7 | 53.788 | 51.0 | 41.196 | 1205 | 0.1219 | 0.366 | 240 | 0.1021 | a:796; the:484; with:364; and:346; on:173; in:153; background:143; is:138; white:134; of:129 |
