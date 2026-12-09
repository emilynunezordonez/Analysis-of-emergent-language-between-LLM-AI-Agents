# Descriptive statistics of the messages

Runs: `stage2_baseline_seed0`, `stage2_baseline_seed1`, `stage2_baseline_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-none__mem-none` | 240 | 0.7 | 45.317 | 43.0 | 34.888 | 1054 | 0.1259 | 0.37 | 240 | 0.0912 | a:475; the:411; with:320; and:298; is:168; background:156; on:141; in:136; white:123; of:107 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-none__mem-none` | 240 | 0.7 | 45.529 | 45.0 | 35.204 | 1050 | 0.1243 | 0.3648 | 240 | 0.1061 | a:701; the:373; with:353; and:298; background:145; on:141; in:137; white:123; green:107; of:105 |
