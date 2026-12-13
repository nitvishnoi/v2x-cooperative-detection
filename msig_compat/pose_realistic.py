"""
Inference-only sensitivity of the released epoch-55 checkpoint to REALISTIC
connected-vehicle (CAV) pose and timing errors on DEV. It complements
pose_sensitivity.py, whose fixed errors (>= 0.5 m, >= 1 deg) are larger than
the noise levels commonly assumed in the literature; that script and its
results are left unchanged. Roadside LiDARs are never perturbed, and every
configuration is scored against the same ground truth as the reference.

Configurations:
  nominal          poses as the dataset loader provides them (nearest 10 Hz
                   odometry sample to the point-cloud timestamp)
  interp_0ms       pose linearly interpolated (slerp for rotation) at the
                   point-cloud timestamp; the baseline for the lag configs
  gauss_<s>        Gaussian pose noise per CAV and frame: x, y ~ N(0, s m),
                   yaw ~ N(0, s deg), for s = 0.2, 0.4, 0.6
  pose_lag_<d>ms   point cloud at t, pose interpolated at t - d: a timestamp
                   mismatch between a CAV's LiDAR and its localization, which
                   shifts the cloud by the CAV's own motion over d
  stale_<k>f       the whole CAV message (cloud and pose) taken from k sync
                   frames earlier: transmission latency. Static scene parts
                   stay aligned; moving objects seen by the CAV lag behind
  cav_removed      CAVs dropped, roadside LiDARs only (break-even reference)

Each configuration draws from its own random generator, so adding or removing
configurations does not change the others' results. The script also prints,
per configuration, how far the CAV origin moved relative to its nominal pose.

Usage:
    .venv/bin/python msig_compat/pose_realistic.py \
        --model_dir Mixed-Signals-Dataset/opencood/logs/final_model --stride 4 --block 8
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "Mixed-Signals-Dataset"))

from msig_compat.fusion_baselines import (  # noqa: E402  (applies the compat patches)
    copy_nodes, infer, load_model_and_data, report,
)
from msig_compat.bootstrap_utils import FrameRecorder  # noqa: E402
from msig_compat.export_submission import drop_agents_with_no_points_in_range  # noqa: E402

GAUSS = (0.2, 0.4, 0.6)
LAG_MS = (50, 100, 200)
STALE_FRAMES = (1, 2)
CONFIGS = (['nominal', 'interp_0ms'] + [f'gauss_{s}' for s in GAUSS] + [f'pose_lag_{d}ms' for d in LAG_MS]
           + [f'stale_{k}f' for k in STALE_FRAMES] + ['cav_removed'])
NS = 1e9  # odometry and point-cloud stamps are nanoseconds (minus a constant offset)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


class InterpOdometry:
    """Interpolated map_se3_agent for one CAV, with the same body-frame
    convention as SequenceOdomAgent.return_map_se3_agent (z translation)."""

    def __init__(self, odom):
        self.t = np.array(odom.all_timestamp, dtype=np.float64)
        self.p = np.array(odom.all_position, dtype=np.float64)
        q_wxyz = np.array(odom.all_orientation, dtype=np.float64)
        self.slerp = Slerp(self.t, Rotation.from_quat(q_wxyz[:, [1, 2, 3, 0]]))
        self.z_fix = np.eye(4)
        self.z_fix[2, 3] = -odom._translate_car_along_z

    def map_se3_agent(self, ts):
        ts = float(np.clip(ts, self.t[0], self.t[-1]))
        out = np.eye(4)
        out[:3, :3] = self.slerp([ts]).as_matrix()[0]
        out[:3, 3] = [np.interp(ts, self.t, self.p[:, i]) for i in range(3)]
        return out @ self.z_fix


def iterate_dev_with_index(dataset, device, limit=None, stride=1):
    """As fusion_baselines.iterate_dev, but also yields the sync-frame index."""
    total = min(len(dataset), limit) if limit else len(dataset)
    for idx in tqdm(range(0, total, stride)):
        seq_idx, idx_in_seq = dataset._convert_idx_in_dataset_to_idx_in_sequence(idx)
        idx_in_seq = dataset.check_idx_in_seq_has_gt_boxes(seq_idx, idx_in_seq)
        nodes = dataset._get_all_pointclouds_in_1sample(seq_idx, idx_in_seq)
        gt_info = dataset.get_1sample_from_gt_infos(seq_idx, idx_in_seq)
        gt_boxes, gt_class = dataset.preprocess_gt_boxes(
            gt_info['gt_boxes_in_top'], gt_info['gt_class'], gt_info['gt_visibility'],
            [dataset.convert_agent_name_to_indicator(a) for a in nodes])
        yield (seq_idx, idx_in_seq, nodes,
               torch.tensor(gt_boxes, dtype=torch.float32, device=device),
               torch.tensor(gt_class, dtype=torch.long, device=device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--block', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1, help='evaluate every stride-th DEV frame (default all)')
    opt = ap.parse_args()

    hypes, dataset, model, device = load_model_and_data(opt.model_dir)
    msig = dataset._msig
    rsu = set(dataset.name_rsu)
    rngs = {c: np.random.default_rng([opt.seed, zlib.crc32(c.encode())]) for c in CONFIGS}
    odo = {}
    rec = FrameRecorder(CONFIGS)
    shift = {c: [] for c in CONFIGS}
    stale_age = {k: [] for k in STALE_FRAMES}
    stale_missing = {k: 0 for k in STALE_FRAMES}

    def interp(seq_idx, name):
        if (seq_idx, name) not in odo:
            odo[(seq_idx, name)] = InterpOdometry(msig.odom_generators[seq_idx][name])
        return odo[(seq_idx, name)]

    for seq_idx, idx, nodes, gt_boxes_t, gt_class_t in iterate_dev_with_index(dataset, device, opt.limit, opt.stride):
        cavs = [n for n in nodes if n not in rsu]
        pcg = msig.pc_generators[seq_idx]
        preds = {}
        for cfg in CONFIGS:
            p = copy_nodes(nodes)
            if cfg == 'cav_removed':
                p = {k: v for k, v in p.items() if k in rsu}
            elif cfg != 'nominal':
                rng = rngs[cfg]
                for name in cavs:
                    T0 = nodes[name]['ego_se3_agent']
                    ts = float(pcg.return_all_timestamps_of_agent(name)[idx])
                    if cfg.startswith('gauss_'):
                        s = float(cfg[len('gauss_'):])
                        delta = np.eye(4)
                        delta[:2, 3] = rng.normal(0.0, s, 2)
                        T = delta @ T0 @ rot_z(np.deg2rad(rng.normal(0.0, s)))
                    elif cfg == 'interp_0ms' or cfg.startswith('pose_lag_'):
                        d = 0.0 if cfg == 'interp_0ms' else float(cfg[len('pose_lag_'):-2]) / 1e3
                        T = dataset.ego_se3_map @ interp(seq_idx, name).map_se3_agent(ts - d * NS)
                    elif cfg.startswith('stale_'):
                        k = int(cfg[len('stale_'):-1])
                        try:
                            if idx - k < 0:
                                raise ValueError('no earlier frame')
                            old_pc, old_ts = msig.return_agent_point_cloud(seq_idx, name, idx - k)
                            T = dataset.ego_se3_map @ msig.return_map_se3_agent(seq_idx, name, old_ts)
                        except ValueError:     # earlier frame or its odometry not recorded
                            stale_missing[k] += 1
                            del p[name]
                            continue
                        p[name]['points'] = old_pc
                        stale_age[k].append((ts - float(old_ts)) / NS)
                    else:
                        raise ValueError(cfg)
                    p[name]['ego_se3_agent'] = T
                    shift[cfg].append(float(np.linalg.norm(T[:2, 3] - T0[:2, 3])))
            if cfg != 'nominal':
                p = drop_agents_with_no_points_in_range(p, dataset._cav_lidar_range)
            preds[cfg] = infer(dataset, model, device, p)
        rec.add(seq_idx, gt_boxes_t, gt_class_t, preds)

    print(f'\nEvaluated {len(rec.frames)} frames; CIs: block bootstrap, {opt.block}-frame blocks, '
          f'{opt.n_boot} resamples, stride {opt.stride}; perturbations applied to CAVs only')
    for c in CONFIGS:
        if shift[c]:
            s = np.array(shift[c])
            print(f'  {c:>15}: CAV origin shift vs nominal  median {np.median(s):.3f} m, mean {s.mean():.3f} m, '
                  f'p90 {np.percentile(s, 90):.3f} m, max {s.max():.3f} m (n={len(s)})')
    for k in STALE_FRAMES:
        if stale_age[k]:
            a = np.array(stale_age[k])
            print(f'  stale_{k}f: message age median {np.median(a) * 1e3:.1f} ms '
                  f'(p10 {np.percentile(a, 10) * 1e3:.1f}, p90 {np.percentile(a, 90) * 1e3:.1f}); '
                  f'{stale_missing[k]} CAV-frames had no earlier frame and were dropped')
    report(rec, CONFIGS, 'nominal', opt.n_boot, opt.block)


if __name__ == '__main__':
    main()
