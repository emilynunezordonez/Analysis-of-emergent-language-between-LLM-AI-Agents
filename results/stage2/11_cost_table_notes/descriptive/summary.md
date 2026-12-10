# Descriptive statistics of the messages

Runs: `stage2_cost_table_notes_seed0`, `stage2_cost_table_notes_seed1`, `stage2_cost_table_notes_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__cost-0.01__table-10` | 480 | 0.6792 | 38.998 | 37.0 | 27.621 | 1296 | 0.0978 | 0.3457 | 474 | 0.0681 | with:513; and:330; a:325; background:293; the:286; in:262; on:242; white:231; green:206; blue:170 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__cost-0.01__table-10` | 480 | 0.6792 | 45.777 | 44.0 | 35.094 | 1271 | 0.0755 | 0.3053 | 474 | 0.112 | a:2012; with:825; the:632; and:571; in:315; background:300; on:274; white:235; green:215; blue:174 |
