"""
Sealed held-out evaluation for the paper revision. Every model is run on the
same frames of the evaluation split (by default the sealed sequences 1, 2, 3,
28, 29 and 30, which were kept out of training) under the same input
conditions, and scored against the same ground truth with the corrected BEV
IoU. Differences between models are reported with paired block-bootstrap
confidence intervals, because all models see identical frames and identical
perturbations.

Conditions (connected vehicles only; the roadside LiDARs are never changed):
  nominal         poses as recorded
  gauss_0.2       Gaussian pose noise, x, y ~ N(0, 0.2 m), yaw ~ N(0, 0.2 deg)
  trans_0.5m      fixed 0.5 m shift in a random horizontal direction
  trans_1m        fixed 1 m shift
  yaw_1deg        fixed 1 deg yaw error (random sign)
  yaw_2deg        fixed 2 deg yaw error
  cav_removed     connected vehicles dropped (roadside unit only)
Perturbations are drawn once per frame and connected vehicle and shared by all
models.

Usage (from the repository root):
    MSIG_TEST_SEQUENCES=1,2,3,28,29,30 MSIG_TEST_GT=train \
    .venv/bin/python msig_compat/sealed_eval.py --models name=run_dir [name=run_dir ...] \
        --epoch 55 --stride 2 --block 15
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "Mixed-Signals-Dataset"))

from msig_compat.fusion_baselines import copy_nodes, infer, iterate_dev  # noqa: E402  (applies the compat patches)
from msig_compat.bootstrap_utils import FrameRecorder, CLS_IDS  # noqa: E402
from msig_compat.export_submission import drop_agents_with_no_points_in_range  # noqa: E402
import opencood.hypes_yaml.yaml_utils as yaml_utils  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402

CONDITIONS = ('nominal', 'gauss_0.2', 'trans_0.5m', 'trans_1m', 'yaw_1deg', 'yaw_2deg', 'cav_removed')


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def perturbation(cond, rng):
    """(4x4 pre-multiplier, 4x4 post-multiplier) for one CAV."""
    pre, post = np.eye(4), np.eye(4)
    if cond == 'gauss_0.2':
        pre[:2, 3] = rng.normal(0.0, 0.2, 2)
        post = rot_z(np.deg2rad(rng.normal(0.0, 0.2)))
    elif cond.startswith('trans_'):
        d = float(cond[len('trans_'):-1])
        phi = rng.uniform(0, 2 * np.pi)
        pre[:2, 3] = d * np.array([np.cos(phi), np.sin(phi)])
    elif cond.startswith('yaw_'):
        post = rot_z(np.deg2rad(float(cond[len('yaw_'):-3])) * rng.choice([-1.0, 1.0]))
    return pre, post


def load_model(run_dir, epoch, device):
    hypes = yaml_utils.load_yaml(str(Path(run_dir) / 'config.yaml'))
    model = train_utils.create_model(hypes)
    state = torch.load(Path(run_dir) / f'net_epoch{epoch}.pth', map_location='cpu')
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), hypes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='name=run_dir')
    ap.add_argument('--epoch', type=int, default=55)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--block', type=int, default=30)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--conditions', default=','.join(CONDITIONS))
    ap.add_argument('--ref', default=None, help='model the paired differences are taken against (default: first)')
    opt = ap.parse_args()
    conds = opt.conditions.split(',')
    device = torch.device('cuda')

    models = {}
    for spec in opt.models:
        name, run_dir = spec.split('=', 1)
        models[name], hypes = load_model(run_dir, opt.epoch, device)
    hypes['flag_train'] = False
    dataset = build_dataset(hypes, visualize=False, train=False)
    rsu = set(dataset.name_rsu)
    keys = [f'{m}|{c}' for m in models for c in conds]
    rec = FrameRecorder(keys)

    for fi, (seq_idx, nodes, gt_boxes_t, gt_class_t) in enumerate(iterate_dev(dataset, device, opt.limit, opt.stride)):
        inputs = {}
        for c in conds:
            p = copy_nodes(nodes)
            if c == 'cav_removed':
                p = {k: v for k, v in p.items() if k in rsu}
            elif c != 'nominal':
                rng = np.random.default_rng([fi, zlib.crc32(c.encode())])
                for k in sorted(p):
                    if k not in rsu:
                        pre, post = perturbation(c, rng)
                        p[k]['ego_se3_agent'] = pre @ p[k]['ego_se3_agent'] @ post
            if c != 'nominal':
                p = drop_agents_with_no_points_in_range(p, dataset._cav_lidar_range)
            inputs[c] = p
        preds = {f'{m}|{c}': infer(dataset, model, device, copy_nodes(inputs[c]))
                 for m, model in models.items() for c in conds}
        rec.add(seq_idx, gt_boxes_t, gt_class_t, preds)

    seqs = sorted(set(rec.seq))
    print(f'\nEvaluated {len(rec.frames)} frames of sequences {seqs}; epoch {opt.epoch}; '
          f'CIs: block bootstrap, {opt.block}-frame blocks, {opt.n_boot} resamples, stride {opt.stride}')
    names = list(models)
    print('\nmAP (%) [95% CI]:')
    for c in conds:
        cells = []
        for m in names:
            k = f'{m}|{c}'
            lo, hi = rec.ci(k, n_boot=opt.n_boot, block=opt.block)
            cells.append(f'{m} {100 * rec.metrics(k)["mAP"]:.2f} [{100 * lo:.1f}, {100 * hi:.1f}]')
        print(f'  {c:>12}: ' + ' | '.join(cells))
    ref = opt.ref or names[0]
    print(f'\nPaired differences vs {ref}, pp [95% CI]:')
    for c in conds:
        cells = []
        for m in [n for n in names if n != ref]:
            a, b = f'{m}|{c}', f'{ref}|{c}'
            d = 100 * (rec.metrics(a)['mAP'] - rec.metrics(b)['mAP'])
            lo, hi = rec.paired_ci(a, b, n_boot=opt.n_boot, block=opt.block)
            cells.append(f'{m} {d:+.2f} [{100 * lo:+.1f}, {100 * hi:+.1f}]')
        print(f'  {c:>12}: ' + ' | '.join(cells))
    print('\nPer-class AP (car@0.5, bike@0.5, ped@0.3), nominal:')
    for m in names:
        met = rec.metrics(f'{m}|nominal')
        print(f'  {m}: ' + ', '.join(f'{met[(c, t)]:.3f}' for c, t in ((1, 0.5), (2, 0.5), (3, 0.3))))


if __name__ == '__main__':
    main()
