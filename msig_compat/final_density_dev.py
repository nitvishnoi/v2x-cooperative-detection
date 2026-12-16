"""
Quantifies how much of the DEV-to-FINAL gap the two measurable input
differences explain, by re-scoring DEV with FINAL-like inputs:

  nominal              DEV as evaluated in the paper
  density              every connected vehicle (CAV) kept, but its point cloud
                       randomly subsampled so that its number of points within
                       the detection range matches the FINAL median of that CAV
  composition          the CAV count per frame drawn from the FINAL distribution
                       (identical draws to final_composition_dev.py, seed 0)
  composition_density  both

All configurations are scored against the full-frame ground truth of the
reference evaluation. Roadside LiDARs are never changed (their point counts
match between the splits).

Usage:
    .venv/bin/python msig_compat/final_density_dev.py \
        --model_dir Mixed-Signals-Dataset/opencood/logs/final_model
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "Mixed-Signals-Dataset"))

from msig_compat.fusion_baselines import copy_nodes, infer, load_model_and_data, report  # noqa: E402
from msig_compat.bootstrap_utils import FrameRecorder  # noqa: E402
from msig_compat.export_submission import load_frame, drop_agents_with_no_points_in_range, COMMUNICATION_RANGE  # noqa: E402

CONFIGS = ('nominal', 'density', 'composition', 'composition_density')


def in_range_count(node, lidar_range):
    p = node['points'][:, :3] @ node['ego_se3_agent'][:3, :3].T + node['ego_se3_agent'][:3, 3]
    x0, y0, _, x1, y1, _ = lidar_range
    return int(((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)).sum())


def final_stats(frames_dir, rsu, lidar_range):
    counts, pts = collections.Counter(), collections.defaultdict(list)
    for fd in sorted(Path(frames_dir).glob('f_*')):
        nodes = load_frame(fd)
        in_comm = [k for k, v in nodes.items()
                   if k not in rsu and np.linalg.norm(v['ego_se3_agent'][:2, 3]) <= COMMUNICATION_RANGE]
        counts[len(in_comm)] += 1
        for k in in_comm:
            pts[k].append(in_range_count(nodes[k], lidar_range))
    return counts, {k: float(np.median(v)) for k, v in pts.items()}


def subsample(nodes, rsu, target, lidar_range, rng, kept_frac):
    out = copy_nodes(nodes)
    for k, v in out.items():
        if k in rsu:
            continue
        n = in_range_count(v, lidar_range)
        f = min(1.0, target.get(k, np.median(list(target.values()))) / max(n, 1))
        keep = rng.random(v['points'].shape[0]) < f
        v['points'] = v['points'][keep]
        kept_frac.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--frames_dir', default=str(_PROJECT_ROOT / 'data' / 'mixed-signals-test-competition'))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--n_boot', type=int, default=1000)
    opt = ap.parse_args()

    hypes, dataset, model, device = load_model_and_data(opt.model_dir)
    rsu = set(dataset.name_rsu)
    lr = dataset._cav_lidar_range
    counts, target = final_stats(opt.frames_dir, rsu, lr)
    n_final = sum(counts.values())
    ks = sorted(counts)
    probs = np.array([counts[k] for k in ks], dtype=float) / n_final
    print('FINAL CAVs-in-range per frame:', {k: f'{100 * counts[k] / n_final:.1f}%' for k in ks})
    print('FINAL median CAV points in detection range:', {k: int(v) for k, v in sorted(target.items())})

    rng_comp = np.random.default_rng(0)    # same draws as final_composition_dev.py
    rng_den = np.random.default_rng(1)
    rec = FrameRecorder(CONFIGS)
    dev_pts, kept_frac = collections.defaultdict(list), []
    total = min(len(dataset), opt.limit) if opt.limit else len(dataset)
    for idx in tqdm(range(total)):
        seq_idx, i_in_seq = dataset._convert_idx_in_dataset_to_idx_in_sequence(idx)
        i_in_seq = dataset.check_idx_in_seq_has_gt_boxes(seq_idx, i_in_seq)
        nodes = dataset._get_all_pointclouds_in_1sample(seq_idx, i_in_seq)
        gi = dataset.get_1sample_from_gt_infos(seq_idx, i_in_seq)
        b, c = dataset.preprocess_gt_boxes(gi['gt_boxes_in_top'], gi['gt_class'], gi['gt_visibility'],
                                           [dataset.convert_agent_name_to_indicator(a) for a in nodes])
        cavs = [n for n in nodes if n not in rsu]
        for k in cavs:
            dev_pts[k].append(in_range_count(nodes[k], lr))
        k = min(int(rng_comp.choice(ks, p=probs)), len(cavs))
        chosen = set(rng_comp.choice(cavs, size=k, replace=False).tolist()) if k else set()

        dense = subsample(nodes, rsu, target, lr, rng_den, kept_frac)
        inputs = {
            'nominal': copy_nodes(nodes),
            'density': drop_agents_with_no_points_in_range(dense, lr),
            'composition': drop_agents_with_no_points_in_range(copy_nodes(nodes, rsu | chosen), lr),
            'composition_density': drop_agents_with_no_points_in_range(copy_nodes(dense, rsu | chosen), lr),
        }
        preds = {m: infer(dataset, model, device, inputs[m]) for m in CONFIGS}
        rec.add(seq_idx, torch.tensor(b, dtype=torch.float32, device=device),
                torch.tensor(c, dtype=torch.long, device=device), preds)

    print('DEV median CAV points in detection range:', {k: int(np.median(v)) for k, v in sorted(dev_pts.items())})
    print(f'Fraction of CAV points kept by the density matching: median {np.median(kept_frac):.3f}')
    report(rec, CONFIGS, 'nominal', opt.n_boot, 30)

    # The same detections scored with per-frame ranking (no global re-sort),
    # the starter-kit evaluator's behaviour that reproduces the FINAL
    # threshold result (see threshold_scorer_dev.py).
    from msig_compat.threshold_scorer_dev import voc_ap_in_order
    print('\nmAP (%) with per-frame ranking:')
    for m in CONFIGS:
        ap = {}
        for c, thr in ((1, 0.5), (2, 0.5), (3, 0.3)):
            t = np.concatenate([f[m][c][thr][1] for f in rec.frames])
            ap[c] = voc_ap_in_order(t, sum(g[c] for g in rec.gt))
        print(f'  {m:>19}: {100 * np.mean(list(ap.values())):.2f}')


if __name__ == '__main__':
    main()
