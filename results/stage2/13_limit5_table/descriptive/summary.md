# Descriptive statistics of the messages

Runs: `stage2_limit5_table_seed0`, `stage2_limit5_table_seed1`, `stage2_limit5_table_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.4958 | 6.944 | 7.0 | 4.7 | 261 | 0.1157 | 0.2759 | 425 | 0.0372 | red:95; white:93; car:79; blue:71; bike:60; petals:60; house:59; grass:58; green:57; yellow:48 |

## received

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.4958 | 4.758 | 5.0 | 3.392 | 199 | 0.1222 | 0.3166 | 368 | 0.0356 | white:90; car:79; red:74; bike:59; house:59; blue:56; flower:43; petals:38; green:37; yellow:35 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free__table-10` | 480 | 0.4958 | 33.894 | 34.0 | 27.819 | 864 | 0.0647 | 0.3113 | 470 | 0.2253 | a:1582; the:1139; with:565; and:550; of:464; close-up:328; on:289; is:249; background:174; in:170 |
