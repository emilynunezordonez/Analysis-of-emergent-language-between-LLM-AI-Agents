# Descriptive statistics of the messages

Runs: `stage2_cost_control_seed0`, `stage2_cost_control_seed1`, `stage2_cost_control_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-none__mem-none__cost-0.01` | 120 | 0.5917 | 67.125 | 38.0 | 26.158 | 766 | 0.244 | 0.4935 | 120 | 0.0589 | with:124; a:113; the:101; and:77; white:64; background:56; on:55; red:43; blue:43; green:42 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-none__mem-none__cost-0.01` | 120 | 0.5917 | 52.433 | 44.0 | 33.158 | 801 | 0.2013 | 0.4719 | 120 | 0.0973 | a:413; with:182; the:161; and:128; white:68; on:62; in:56; background:55; green:50; blue:48 |
