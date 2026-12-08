# Results

The raw outputs of the experiments, kept in the repository so that every number in `NOTES.md` can be traced to a run.

| Folder | Content |
|---|---|
| `stage1/` | All stage-1 runs (single shapes, Colab T4). Its `README.md` describes each run: setup, commit, results and findings. |
| `stage2/` | Stage-2 runs (photos, generative reconstruction), added as they are run. |
| `analysis.json`, `messages.*`, `entropy_by_mode.png` | Output of the original template-only transmitter (`python -m transmitter.main`), from before the agent experiments. |

## Adding a run

Each run is one folder: the `output_dir` of the run, copied unchanged. Group the runs of one experiment in a numbered subfolder (`NN_short_name/`), and add a section to that stage's `README.md` with:
- the purpose;
- the commit, which is in `manifest.json`;
- the conditions and settings that differ from the previous experiment;
- success per seed;
- the findings.

Do not edit files inside a run folder. Any re-scoring goes in a separate file next to it.
