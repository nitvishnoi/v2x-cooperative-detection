"""
Reproduces on DEV how the confidence-threshold change (0.20 -> 0.05) is scored
under candidate scoring behaviours, to test which one can explain the large
drop of the recorded FINAL score (71.98% -> 31.18%).

The released epoch-55 checkpoint is run once on every DEV frame with score
threshold 0.05; the 0.20 result is the same detections filtered to scores
>= 0.20 (exact, because greedy matching processes higher scores first). All
behaviours use the corrected BEV IoU and the paper's mAP definition (vehicle
and bike AP at IoU 0.5, pedestrian AP at IoU 0.3):

  global_rank     detections of all frames ranked together by score (the
                  paper's corrected evaluator)
  per_frame_rank  detections ranked by score within each frame, frames kept in
                  data order, no global re-sort (the starter-kit evaluator's
                  calculate_ap with global_sort_detections=False)
  cap_<k>         global ranking after keeping only the k highest-scoring
                  detections of each frame (all classes together)
  fixed_op_f1     no ranking: F1 of all submitted detections at the operating
                  point given by the threshold (mean over the three classes)

Usage:
    .venv/bin/python msig_compat/threshold_scorer_dev.py \
        --model_dir Mixed-Signals-Dataset/opencood/logs/final_model
"""
import argparse
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "Mixed-Signals-Dataset"))

from msig_compat.fusion_baselines import copy_nodes, infer, iterate_dev, load_model_and_data  # noqa: E402
from msig_compat.bootstrap_utils import FrameRecorder, CLS_IDS, ap_from_records  # noqa: E402

CLS_THR = {1: 0.5, 2: 0.5, 3: 0.3}       # vehicle, bike at IoU 0.5; pedestrian at IoU 0.3
CAPS = (20, 50, 100)


def voc_ap_in_order(tp, n_gt):
    """VOC all-point AP of TP flags taken in the given order (no re-sort)."""
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    tp = tp.astype(np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1.0 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    return float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))


def frame_records(rec, i, cls, thr_score, cap_score=None):
    s, t = rec.frames[i]['model'][cls][CLS_THR[cls]]
    keep = s >= thr_score
    if cap_score is not None:
        keep &= s >= cap_score
    return s[keep], t[keep]


def cap_scores(rec, thr_score, k):
    """Per frame, the score of the k-th highest detection over all classes."""
    out = []
    for i in range(len(rec.frames)):
        s = np.concatenate([rec.frames[i]['model'][c][CLS_THR[c]][0] for c in CLS_IDS])
        s = np.sort(s[s >= thr_score])[::-1]
        out.append(s[k - 1] if len(s) >= k else -np.inf)
    return out


def score(rec, thr_score, mode, caps=None):
    per_class = {}
    for c in CLS_IDS:
        n_gt = sum(g[c] for g in rec.gt)
        parts = [frame_records(rec, i, c, thr_score, None if caps is None else caps[i]) for i in range(len(rec.frames))]
        s = np.concatenate([p[0] for p in parts])
        t = np.concatenate([p[1] for p in parts])
        if mode == 'per_frame_rank':
            per_class[c] = voc_ap_in_order(t, n_gt)          # per-frame score order, frames in data order
        elif mode == 'fixed_op_f1':
            tp = t.sum()
            p = tp / max(len(t), 1)
            r = tp / max(n_gt, 1)
            per_class[c] = 2 * p * r / max(p + r, 1e-12)
        else:
            per_class[c] = ap_from_records(s, t, n_gt)
    return 100 * np.mean([per_class[c] for c in CLS_IDS]), per_class, sum(
        len(frame_records(rec, i, c, thr_score)[0]) for i in range(len(rec.frames)) for c in CLS_IDS) / len(rec.frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--limit', type=int, default=None)
    opt = ap.parse_args()

    hypes, dataset, model, device = load_model_and_data(opt.model_dir)
    dataset.post_processor.params['score_threshold'] = [0.05, 0.05, 0.05]
    rec = FrameRecorder(['model'])
    for seq_idx, nodes, gt_boxes_t, gt_class_t in iterate_dev(dataset, device, opt.limit, 1):
        rec.add(seq_idx, gt_boxes_t, gt_class_t, {'model': infer(dataset, model, device, copy_nodes(nodes))})

    print(f'\nEvaluated {len(rec.frames)} DEV frames; values are mAP (%) except fixed_op_f1 (mean F1, %)')
    print(f'{"scoring behaviour":>16} | {"thr 0.20":>9} | {"thr 0.05":>9} | {"change":>7} | dets/frame 0.20 -> 0.05')
    rows = [('global_rank', None), ('per_frame_rank', None)] + [(f'cap_{k}', k) for k in CAPS] + [('fixed_op_f1', None)]
    for name, k in rows:
        mode = 'global_rank' if name.startswith('cap_') else name
        r = {}
        for thr in (0.20, 0.05):
            caps = cap_scores(rec, thr, k) if k else None
            r[thr] = score(rec, thr, mode, caps)
        d = r[0.05][0] - r[0.20][0]
        print(f'{name:>16} | {r[0.20][0]:9.2f} | {r[0.05][0]:9.2f} | {d:+7.2f} | {r[0.20][2]:.1f} -> {r[0.05][2]:.1f}')


if __name__ == '__main__':
    main()
