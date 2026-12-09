# Descriptive statistics of the messages

Runs: `stage2_scores_seed0`, `stage2_scores_seed1`, `stage2_scores_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__reflect-5__notes-free` | 240 | 0.6875 | 58.058 | 55.0 | 45.721 | 1305 | 0.1189 | 0.3808 | 240 | 0.1011 | a:754; the:708; with:409; and:398; is:242; of:175; on:174; background:155; in:141; white:126 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-inf__fb-scores_only__mem-per_run__reflect-5__notes-free` | 240 | 0.6875 | 52.517 | 50.0 | 40.117 | 1224 | 0.1271 | 0.3627 | 240 | 0.0964 | a:692; the:461; with:389; and:318; on:163; background:138; in:134; of:133; white:129; is:128 |
