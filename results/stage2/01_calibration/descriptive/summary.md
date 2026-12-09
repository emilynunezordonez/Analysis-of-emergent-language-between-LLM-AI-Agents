# Descriptive statistics of the messages

Runs: `stage2_passthrough_seed0`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-none__mem-none__rx-passthrough` | 40 | 0.775 | 48.525 | 44.5 | 37.675 | 542 | 0.3597 | 0.6292 | 40 | 0.0919 | a:85; the:68; with:59; and:57; in:29; is:27; on:25; white:24; background:23; green:22 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-none__mem-none__rx-passthrough` | 40 | 0.775 |  |  | 37.675 | 542 | 0.3597 | 0.6292 | 40 | 0.0919 | a:85; the:68; with:59; and:57; in:29; is:27; on:25; white:24; background:23; green:22 |
