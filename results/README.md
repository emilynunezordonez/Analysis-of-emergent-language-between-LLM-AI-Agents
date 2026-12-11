# Results

The raw outputs of the experiments, kept in the repository so that every number in the report can be traced to a run.

| Folder | Content |
|---|---|
| `stage1/` | All stage-1 runs (single shapes, Colab T4). Its `README.md` describes each run: setup, commit, results and findings. |
| `stage2/` | All stage-2 runs (photos, generative reconstruction, Colab T4). Its `README.md` describes each run. |
| `stage1/info_theory/`, `stage2/info_theory/` | Information-theoretic analysis of the messages (entropy, redundancy, compression, Zipf) against English baselines. |
| `tx_baseline/` | Output of the original template-only transmitter (`python -m transmitter.main`), from before the agent experiments. |

## Organisation

Each run is one folder: the `output_dir` of the run, copied unchanged. The runs of one experiment are grouped in a numbered subfolder (`NN_short_name/`), and each stage's `README.md` has one section per experiment (purpose, settings, success per seed, findings).

Files inside a run folder were never edited. Derived files are stored next to the runs, for example the descriptive statistics of one experiment:

```bash
python -m emergent.analysis.descriptive results/stage1/04_full_run_v2/stage1_qwen_v2_seed* --out results/stage1/04_full_run_v2/descriptive
```

Each experiment folder has such a `descriptive/` folder:
- `messages.csv`: one row per message: length in tokens, words and characters; distinct words; overlap with the previous message; new words; and more;
- `summary.csv`: per condition, seed and round: length statistics, vocabulary size, type/token ratio, hapax share, distinct messages, repetition and top words;
- `word_frequencies.csv`: word counts, ranks and relative frequencies;
- `summary.md`: the condition-level table.

These are plain descriptive counts. Measures such as entropy or Zipf fits can be computed from `word_frequencies.csv` and `messages.csv`.
