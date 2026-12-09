"""Tx -> channel -> Rx reconstruction game for emergent-language experiments.

The existing ``transmitter`` package (image schema, dataset generator, template
encoders) is reused unchanged; this package adds the receiver, the channel hook,
the episode runner, evaluation, and information-theoretic analysis.
"""

import os

# Lets PyTorch reuse fragmented GPU memory (several images per call on a 16 GB T4); set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.1.0"
