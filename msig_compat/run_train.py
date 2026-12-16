"""
Driver for opencood/tools/train.py that applies our compat patches (label
format + train/test split, see msig_compat/dataset_patch.py)
before opencood builds any dataset. Needed because train.py's own main()
calls build_dataset() directly with no patch hook.

Run from the Mixed-Signals-Dataset/ directory with:
    <venv_python> ../msig_compat/run_train.py --hypes_yaml opencood/hypes_yaml/msig_pillar_attnfuse_local.yaml [other train.py args]
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for msig_compat

from msig_compat.dataset_patch import apply_all_patches

apply_all_patches()  # must happen BEFORE opencood.tools.train builds any dataset

from opencood.tools.train import main

# MSIG_SEED=<int> fixes the Python, NumPy and PyTorch random seeds (data
# order, augmentation, initialisation); GPU kernels stay nondeterministic.
if os.environ.get('MSIG_SEED'):
    import random
    import numpy as np
    import torch
    _seed = int(os.environ['MSIG_SEED'])
    random.seed(_seed)
    np.random.seed(_seed)
    torch.manual_seed(_seed)
    torch.cuda.manual_seed_all(_seed)
    print(f'INFO | MSIG_SEED={_seed}')

if __name__ == '__main__':
    main()
