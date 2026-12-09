# Descriptive statistics of the messages

Runs: `stage2_limit5_control_seed0`, `stage2_limit5_control_seed1`, `stage2_limit5_control_seed2`

Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.

## tx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-none__mem-none` | 120 | 0.5833 | 11.267 | 10.0 | 7.633 | 285 | 0.3111 | 0.4421 | 119 | 0.0299 | white:32; red:30; blue:30; green:20; car:19; bike:19; yellow:18; petals:18; sky:16; trees:15 |

## received

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-none__mem-none` | 120 | 0.5833 | 4.983 | 5.0 | 3.908 | 151 | 0.322 | 0.4437 | 107 | 0.0216 | red:23; white:20; car:19; bike:18; a:14; house:13; yellow:12; black:12; blue:11; petals:10 |

## rx

| group | messages | success | tokens (mean) | tokens (median) | words (mean) | vocabulary | TTR (pooled) | hapax share | distinct msgs | overlap w/ previous | top words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_free__budget-5__fb-none__mem-none` | 120 | 0.5833 | 25.692 | 22.0 | 17.992 | 444 | 0.2057 | 0.3649 | 106 | 0.0738 | a:209; with:66; on:40; sky:37; detailed:36; of:30; background:29; white:29; blue:29; in:28 |
