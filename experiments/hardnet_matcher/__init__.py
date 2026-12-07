"""KeyNet + HardNet reference-based landmark transfer (ticket 31).

The package holds the runnable experiment used to answer whether kornia's
pretrained ``KeyNetDetector`` + ``HardNet`` descriptors can transfer the ordered
fish reference landmarks to the holdout split, and how that compares with the
RoMa baseline.

Entry point::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        experiments/hardnet_matcher/run.py --help
"""

from __future__ import annotations
