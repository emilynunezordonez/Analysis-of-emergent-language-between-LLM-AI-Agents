"""Print what this machine's GPU can run, before a stage-2 run: ``python -m emergent.gpu_check``.

The stage-2 configs use Qwen2.5-VL-7B in 4 bits + SD-Turbo + DINOv2/CLIP in float16, the same on
Colab (T4, 15 GB) and on a local GPU, so that results compare. This check reports the GPU, its
memory, and whether the optional packages are installed. It downloads nothing.
"""

from __future__ import annotations

from importlib import metadata

NEEDED_GB = 12  # 7B 4-bit (~6 GB) + SD-Turbo fp16 (~3 GB) + embedders + working memory for ~10 images


def main() -> None:
    try:
        import torch
    except ImportError:
        raise SystemExit("torch is not installed: see 'Running on your own GPU' in the README")
    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to torch. Check `nvidia-smi` and that the torch wheel matches your CUDA driver.")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gb = p.total_memory / 1e9
        print(f"GPU {i}: {p.name}, {gb:.1f} GB, compute capability {p.major}.{p.minor}, bfloat16: {'yes' if p.major >= 8 else 'no'}")
        if gb < NEEDED_GB:
            print(f"  warning: under {NEEDED_GB} GB. The stage-2 configs may run out of memory; "
                  "try --set evaluation.agent_scores=[] or a smaller reflection batch (memory.reflect_every).")
        else:
            print("  enough memory for the stage-2 configs as they are (keep torch_dtype=float16 and quantization=4bit, so results compare with Colab).")
    for package in ("transformers", "accelerate", "qwen-vl-utils", "bitsandbytes", "diffusers"):
        try:
            print(f"{package}: {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            print(f"{package}: NOT INSTALLED (pip install -r requirements-model.txt)")


if __name__ == "__main__":
    main()
