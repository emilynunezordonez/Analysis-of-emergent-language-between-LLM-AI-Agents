# Descriptive statistics of the messages

Runs: `stage2_limit5_table_reason_seed0`, `stage2_limit5_table_reason_seed1`, `stage2_limit5_table_reason_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.475 | 7.858 | 8.0 | 4.817 | 350 | 0.1514 | 0.3743 | 447 | 0.0319 | white:96; red:89; blue:75; car:74; bike:58; house:57; yellow:54; sky:49; grass:49; green:48 |

## received

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.475 | 4.958 | 5.0 | 3.175 | 236 | 0.1549 | 0.3517 | 335 | 0.0331 | white:88; car:74; red:69; house:57; bike:55; blue:50; flower:45; stone:32; petals:32; yellow:30 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.475 | 23.994 | 25.0 | 14.794 | 478 | 0.0673 | 0.295 | 463 | 0.3282 | a:532; realistic:402; detailed:400; close-up:308; textures:262; natural:190; setting:188; lighting:186; with:185; outdoor:170 |
