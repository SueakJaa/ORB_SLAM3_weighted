#!/usr/bin/env python3
"""When does a trajectory go wrong? Per sequence and variant: ATE error over time and the largest 1-second drifts.

Usage (from ~/ORB_SLAM3), after run_experiments.py:
    python3 scripts/eval/ate_over_time.py scripts/eval/configs/stage2_obj0.yaml [--bins 10] \
        [--extra stage1_bonn_dev:GEOK2Z_MF_PAR_TRT] [--seq bonn_moving_obstructing_box2]

For each run: the trajectory is SE(3)-aligned to ground truth as a whole (same as evaluate.py), then
  * ATE per time bin: median position error in each tenth of the sequence (median over runs is printed)
  * drift: translation error of the relative motion over ~1 s (RPE, 1 s); the 3 largest, with their time
A sudden large drift at the same time in every run = one event (an occlusion, a box moved) breaks tracking there.
--extra EXP:VARIANT adds a variant from another experiment (same sequences), e.g. the old method.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, seq_dir, gt_kind, run_dirs, short  # noqa: E402
import tum_metrics as tm  # noqa: E402


def run_profile(gt_path, traj, kind, bins, max_diff):
    tg, pg, qg = tm.load_tum(gt_path)
    pg, qg = tm.gt_transform(pg, qg, kind)
    te, pe, qe = tm.load_tum(traj)[:3]
    ig, ie = tm.associate(tg, te, max_diff)
    if len(ig) < 10:
        return None
    R, t, s = tm.umeyama(pe[ie], pg[ig], False)
    err = np.linalg.norm((R @ pe[ie].T).T + t - pg[ig], axis=1)
    tt = te[ie] - tg[0]
    T0, T1 = tg[0], tg[-1]
    edges = np.linspace(0, T1 - T0, bins + 1)
    per_bin = []
    for b in range(bins):
        m = (tt >= edges[b]) & (tt < edges[b + 1] + (1e-9 if b == bins - 1 else 0))
        per_bin.append(float(np.median(err[m])) if m.any() else np.nan)
    # 1 s relative motion error
    Tg = tm.to_se3(pg[ig], qg[ig])
    Te = tm.to_se3(pe[ie], qe[ie])
    drifts = []
    j = 0
    for i in range(len(tt)):
        while j < len(tt) and tt[j] - tt[i] < 1.0:
            j += 1
        if j >= len(tt):
            break
        dg = np.linalg.inv(Tg[i]) @ Tg[j]
        de = np.linalg.inv(Te[i]) @ Te[j]
        e = np.linalg.inv(dg) @ de
        drifts.append((float(np.linalg.norm(e[:3, 3])), float(tt[i])))
    drifts.sort(reverse=True)
    top = []
    for d, ti in drifts:   # 3 largest, at least 2 s apart
        if all(abs(ti - x) > 2.0 for _, x in top):
            top.append((d, ti))
        if len(top) == 3:
            break
    return per_bin, top, edges, float(np.sqrt(np.mean(err ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--extra", action="append", default=[], help="EXP:VARIANT from another experiment")
    ap.add_argument("--seq", action="append")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seqs = [s for s in cfg["sequences"] if not a.seq or s in a.seq]
    sources = [(cfg["name"], v) for v in cfg["variants"]]
    for x in a.extra:
        e, v = x.split(":", 1)
        sources.insert(0, (e, v))
    for s in seqs:
        gt = os.path.join(seq_dir(cfg, s), "groundtruth.txt")
        print(f"\n=== {short(s)} ===")
        header = None
        for exp, v in sources:
            c2 = dict(cfg, name=exp)
            profs = []
            for rd in run_dirs(c2, s, v, cfg["runs"]):
                tr = os.path.join(rd, "traj.txt")
                if os.path.exists(tr):
                    p = run_profile(gt, tr, gt_kind(cfg, s), a.bins, cfg.get("max_time_diff_s", 0.02))
                    if p:
                        profs.append(p)
            if not profs:
                print(f"{v:22s} no runs")
                continue
            edges = profs[0][2]
            if header is None:
                header = "".join(f"{edges[b]:6.0f}s" for b in range(a.bins))
                print(f"{'ATE per time bin [m]':22s}{header}   (bin start, median over runs)")
            med = np.nanmedian(np.array([p[0] for p in profs]), axis=0)
            print(f"{v:22s}" + "".join(f"{m:7.3f}" for m in med) + f"   runs {len(profs)}")
            tops = [p[1] for p in profs]
            print(f"{'':22s}largest 1 s drifts [m @ s]: " +
                  " | ".join(", ".join(f"{d:.2f}@{ti:.0f}" for d, ti in tp) for tp in tops[:5]))


if __name__ == "__main__":
    main()
