# Descriptive statistics of the messages

Runs: `stage2_cost_notes_seed0`, `stage2_cost_notes_seed1`, `stage2_cost_notes_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__cost-0.01` | 480 | 0.6438 | 56.196 | 43.0 | 32.163 | 1524 | 0.0987 | 0.3983 | 480 | 0.071 | a:901; the:692; with:571; and:482; background:274; white:262; on:256; in:240; of:196; green:189 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__cost-0.01` | 480 | 0.6438 | 47.944 | 43.0 | 34.585 | 1455 | 0.0876 | 0.3519 | 480 | 0.0973 | a:1434; the:732; with:676; and:535; in:278; on:277; background:275; white:272; green:215; of:210 |
