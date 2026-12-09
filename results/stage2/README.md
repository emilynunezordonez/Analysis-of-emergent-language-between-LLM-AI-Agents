# Stage 2 results: photos, generative reconstruction

No runs yet. Planned folders (see "Stage 2" in the main README):

| Folder | Config | Seeds × episodes |
|---|---|---|
| `01_calibration/` | `stage2_passthrough_qwen.yaml`: Tx's message straight to the generator | 1 × 40 |
| `02_baseline/` | `stage2_baseline_qwen.yaml`: no feedback, no memory | 3 × 80 |
| `03_scores_notes/` | `stage2_scores_qwen.yaml`: evaluator numbers + free notes, reflect every 5 | 3 × 80 |
| `04_outcome_images/` | `stage2_outcome_qwen.yaml`: as above + outcome images | 3 × 80 |

Each run is added with a section here: purpose, commit, settings, success per seed (rank 1 under DINOv2), mean rank, category rate, the Tx/Rx/judge scores against the similarity, and findings.
