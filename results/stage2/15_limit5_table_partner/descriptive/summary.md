# Descriptive statistics of the messages

Runs: `stage2_limit5_table_partner_seed0`, `stage2_limit5_table_partner_seed1`, `stage2_limit5_table_partner_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.4938 | 6.494 | 6.0 | 4.442 | 270 | 0.1266 | 0.3111 | 421 | 0.0341 | red:91; white:82; car:78; blue:63; bike:62; house:60; petals:57; green:53; grass:51; flower:47 |

## received

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.4938 | 4.673 | 5.0 | 3.331 | 204 | 0.1276 | 0.299 | 358 | 0.032 | white:79; car:78; red:75; bike:62; house:60; blue:50; flower:46; petals:39; stone:33; yellow:32 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.4938 | 34.596 | 33.0 | 28.179 | 861 | 0.0637 | 0.3322 | 470 | 0.2283 | a:1851; with:735; the:568; and:500; of:494; in:327; close-up:292; background:241; blue:198; natural:176 |
