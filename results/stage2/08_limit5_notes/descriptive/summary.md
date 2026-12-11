# Descriptive statistics of the messages

Runs: `stage2_limit5_notes_seed0`, `stage2_limit5_notes_seed1`, `stage2_limit5_notes_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free` | 240 | 0.5583 | 18.783 | 18.0 | 12.258 | 501 | 0.1703 | 0.3333 | 238 | 0.0525 | background:101; white:94; green:81; blue:71; red:69; with:60; sky:54; black:48; on:45; yellow:44 |

## received

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free` | 240 | 0.5583 | 5.0 | 5.0 | 3.875 | 192 | 0.2065 | 0.3438 | 192 | 0.0374 | white:49; with:44; car:37; bike:32; red:31; blue:27; house:26; yellow:25; flower:24; on:22 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-scores_only__mem-per_run__outcome-image__reflect-5__notes-free` | 240 | 0.5583 | 24.867 | 23.0 | 18.562 | 578 | 0.1297 | 0.3356 | 229 | 0.1 | a:446; with:175; and:94; blue:91; sky:84; the:77; white:75; background:72; clear:72; on:72 |
