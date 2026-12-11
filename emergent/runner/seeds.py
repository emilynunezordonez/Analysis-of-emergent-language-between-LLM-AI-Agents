"""Run one config for several seeds, one output folder per seed, then write the descriptive statistics.

* Each seed goes to ``<out_root>/<name>_seed<N>``.
* A seed whose ``manifest.json`` has ``finished_utc`` is skipped, so after a disconnect the same
  command continues where it stopped. An unfinished seed is started again from scratch.
* The language model is loaded once for all seeds.
* At the end, ``emergent.analysis.descriptive`` is run over all finished seeds into ``<out_root>/descriptive``.

Usage (local GPU or Colab)::

    python -m emergent.runner.seeds --config configs/stage2_baseline_qwen.yaml --seeds 0 1 2 \\
        --out-root results/stage2/02_baseline --name stage2_baseline

Any ``--set key=value`` override is passed on to every seed.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from emergent.analysis.descriptive import describe
from emergent.llm import build_backend

from .config import load_config
from .run import run_experiment


def finished(run_dir: Path) -> bool:
    manifest = run_dir / "manifest.json"
    try:
        return bool(json.loads(manifest.read_text(encoding="utf-8")).get("finished_utc"))
    except (OSError, ValueError):
        return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a config for several seeds (one folder each), skipping finished seeds.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out-root", type=Path, required=True, help="folder that holds one subfolder per seed")
    parser.add_argument("--name", required=True, help="seed folders are <name>_seed<N>")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--no-descriptive", action="store_true", help="skip the descriptive statistics at the end")
    args = parser.parse_args(argv)

    backend = None
    for seed in args.seeds:
        out = args.out_root / f"{args.name}_seed{seed}"
        if finished(out):
            print(f"seed {seed}: already finished ({out}), skipped", flush=True)
            continue
        cfg = load_config(args.config, [*args.overrides, f"experiment.seeds=[{seed}]", f"experiment.output_dir={out}", "experiment.overwrite=true"])
        if backend is None:
            backend = build_backend(cfg["backend"])
        print(f"seed {seed}: running into {out}", flush=True)
        run_experiment(cfg, backend)
        gc.collect()
        try:  # free the image generator and embedders of this seed before the next one
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    done = [args.out_root / f"{args.name}_seed{s}" for s in args.seeds if finished(args.out_root / f"{args.name}_seed{s}")]
    if done and not args.no_descriptive:
        out = describe(done, args.out_root / "descriptive")
        print(f"descriptive statistics of {len(done)} seed(s): {out}")


if __name__ == "__main__":
    main()
