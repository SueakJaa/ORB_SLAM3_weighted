#!/usr/bin/env python3
"""ATE that also counts the frames without a pose. Needed when variants track different shares of frames.

ATE (evaluate.py) scores only frames with a pose estimate, so a method that gives NO pose for a hard part looks
better than one that gives a rough pose there. ATE-filled scores every ground-truth frame from the first
estimate to the end: a frame without a pose gets the last pose the system had (what a robot would use), after the
same SE(3) alignment as ATE (fitted on the frames that do have a pose). Scored once per image frame (from
the first estimate to the last image), so all variants are scored on the same frames.

Usage (from ~/ORB_SLAM3):
    python3 scripts/eval/ate_filled.py scripts/eval/configs/stage2_occ.yaml \
        --extra stage1_bonn_dev:GEOK2Z_MF_PAR_TRT --extra stage2_obj0:OBJ_HARD [--test OBJ_OCC OBJ_HARD]

Prints per sequence and variant: median ATE (tracked frames only), median ATE-filled, mean tracked %, failures by
ATE-filled (> fail_threshold_m), and with --test A B the Mann-Whitney p of ATE-filled (A vs B, Holm over sequences).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, seq_dir, gt_kind, run_dirs, short  # noqa: E402
from evaluate import n_images  # noqa: E402
import tum_metrics as tm  # noqa: E402


def image_times(seq_path):
    """Time stamps of the RGB-D frames given to SLAM (association file), or None."""
    p = os.path.join(seq_path, "association_new.txt")
    if not os.path.exists(p):
        return None
    return np.array([float(l.split()[0]) for l in open(p) if l.strip() and l[0] != "#"])


def filled(gt_path, traj, kind, max_diff, t_img=None):
    """(ATE on tracked frames, ATE-filled, number of poses). ATE-filled is scored once per IMAGE frame from the
    first estimate to the last image (frames whose time has a ground-truth pose): the estimate at that frame,
    or the last earlier estimate if the system gave none."""
    tg, pg, qg = tm.load_tum(gt_path)
    pg, qg = tm.gt_transform(pg, qg, kind)
    te, pe, qe = tm.load_tum(traj)[:3]
    o = np.argsort(te, kind="stable")
    te, pe = te[o], pe[o]
    ig, ie = tm.associate(tg, te, max_diff)
    if len(ig) < 10:
        return None
    R, t, _ = tm.umeyama(pe[ie], pg[ig], False)
    tracked = float(np.sqrt(np.mean(np.sum(((R @ pe[ie].T).T + t - pg[ig]) ** 2, axis=1))))
    if t_img is None:
        t_img = te
    ti = t_img[t_img >= te[0] - 1e-6]
    gi, ii = tm.associate(tg, ti, max_diff)
    if len(gi) == 0:
        return None
    k = np.clip(np.searchsorted(te, ti[ii] + 1e-6, side="right") - 1, 0, len(te) - 1)
    err = (R @ pe[k].T).T + t - pg[gi]
    return tracked, float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))), len(te)


def mwu_p(a, b):
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [float("nan")] * len(ps), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--extra", action="append", default=[], help="EXP:VARIANT from another experiment")
    ap.add_argument("--test", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    sources = [tuple(x.split(":", 1)) for x in a.extra] + [(cfg["name"], v) for v in cfg["variants"]]
    thr = cfg["fail_threshold_m"]
    rows, tests = [], []
    for s in cfg["sequences"]:
        gt = os.path.join(seq_dir(cfg, s), "groundtruth.txt")
        n_img = n_images(cfg, s)
        t_img = image_times(seq_dir(cfg, s))
        vals = {}
        for exp, v in sources:
            res = []
            for rd in run_dirs(dict(cfg, name=exp), s, v, cfg["runs"]):
                tr = os.path.join(rd, "traj.txt")
                r = filled(gt, tr, gt_kind(cfg, s), cfg["max_time_diff_s"], t_img) if os.path.exists(tr) else None
                if r:
                    res.append(r)
            vals[v] = res
            if res:
                at, af, ne = zip(*res)
                tp = 100.0 * np.mean(ne) / n_img if n_img else float("nan")
                rows.append((short(s), v, np.median(at), np.median(af), tp, sum(x > thr for x in af), len(res)))
            else:
                rows.append((short(s), v, None, None, None, None, 0))
        if a.test and vals.get(a.test[0]) and vals.get(a.test[1]):
            tests.append((short(s), mwu_p([r[1] for r in vals[a.test[0]]], [r[1] for r in vals[a.test[1]]])))
    print(f"{'sequence':30s} {'variant':22s} {'ATE tracked':>11s} {'ATE-filled':>11s} {'tracked %':>9s} "
          f"{'fail(filled)':>12s}")
    last = None
    for seq, v, at, af, tp, nf, n in rows:
        if seq != last and last is not None:
            print()
        last = seq
        if n == 0:
            print(f"{seq:30s} {v:22s} {'no runs':>11s}")
            continue
        print(f"{seq:30s} {v:22s} {at:11.4f} {af:11.4f} {tp:9.1f} {nf:>6d}/{n:<5d}")
    if tests:
        hp = holm([p for _, p in tests])
        print(f"\nATE-filled, {a.test[0]} vs {a.test[1]} (Mann-Whitney, Holm over {len(tests)} sequences):")
        for (seq, p), h in zip(tests, hp):
            print(f"  {seq:30s} p {p:.4f}  Holm {h:.4f}")


if __name__ == "__main__":
    main()
