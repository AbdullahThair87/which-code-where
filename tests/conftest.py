import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eccmarl.config import smoke_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    return smoke_config(run_root=str(root), num_iters=30, eval_every=10, search_samples=16,
                        selection_samples=16, n_fault_trials=2, selection_trials=2,
                        heldout_blocks=3, heldout_trials_per_block=2)


@pytest.fixture(scope="session")
def env(cfg):
    from eccmarl.env import build_env
    torch.set_num_threads(2)
    return build_env(cfg, torch.device("cpu"))
