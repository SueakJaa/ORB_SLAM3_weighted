#!/usr/bin/env python3
"""Why were keyframes made? Reads diag_frames.csv (DSLAM_DIAG=1) of each run of a config.

    python3 scripts/eval/kf_reasons.py scripts/eval/configs/stage1_weights_kfdiag.yaml

ORB-SLAM3 (RGB-D) makes a keyframe when (c1a time OR c1b mapping idle OR c1c few inliers) AND c2, where
c2 = (inliers < ref * 0.75  OR  close rule) AND inliers > 15, and close rule = tracked close < 100 AND
untracked close > 70. With DSLAM_WEIGHT bit 4 the counts are weighted (w_* columns).
"""
import argparse
import csv
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402


def med(xs):
    xs = [x for x in xs if x >= 0]
    return st.median(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = os.path.join(os.path.expanduser(cfg["results_root"]), cfg["name"])
    print(f"{'sequence':26s} {'variant':12s} {'run':6s} {'KFs':>4s} {'ratio only':>10s} {'close only':>10s} "
          f"{'both':>5s} | at keyframes, median: {'inl/ref':>8s} {'trk close':>9s} {'untrk close':>11s} "
          f"| other frames: {'inl/ref':>8s} {'trk close':>9s} {'untrk close':>11s} | {'motion med':>10s} {'>=0.3 %':>8s}")
    for seq in cfg["sequences"]:
        for var in cfg["variants"]:
            vd = os.path.join(root, seq, var)
            if not os.path.isdir(vd):
                continue
            for run in sorted(os.listdir(vd)):
                p = os.path.join(vd, run, "diag_frames.csv")
                if not os.path.isfile(p):
                    continue
                rows = list(csv.DictReader(open(p)))
                if not rows or "kf_cond" not in rows[0]:
                    print(f"{seq:26s} {var:12s} {run:6s} (no kf_cond column: rebuild and rerun)")
                    continue
                f = lambda r, k: float(r.get(k) or -1)
                kf = [r for r in rows if f(r, "kf_created") > 0]
                other = [r for r in rows if f(r, "kf_created") <= 0 and f(r, "w_ref") > 0]
                cond = [int(f(r, "kf_cond")) for r in kf]
                ratio_only = sum((c & 8) and not (c & 16) for c in cond)
                close_only = sum((c & 16) and not (c & 8) for c in cond)
                both = sum(bool(c & 8) and bool(c & 16) for c in cond)
                ir = lambda rs: med([f(r, "w_inl") / f(r, "w_ref") for r in rs if f(r, "w_ref") > 0])
                print(f"{seq:26s} {var:12s} {run:6s} {len(kf):4d} {ratio_only:10d} {close_only:10d} {both:5d} | "
                      f"{'':22s}{ir(kf):8.2f} {med([f(r, 'w_tracked_close') for r in kf]):9.0f} "
                      f"{med([f(r, 'w_nontracked_close') for r in kf]):11.0f} | {'':14s}{ir(other):8.2f} "
                      f"{med([f(r, 'w_tracked_close') for r in other]):9.0f} {med([f(r, 'w_nontracked_close') for r in other]):11.0f}"
                      + (f" | {med([f(r, 'region_motion') for r in rows]):10.2f} "
                         f"{100 * sum(f(r, 'region_motion') >= 0.3 for r in rows) / len(rows):8.1f}" if "region_motion" in rows[0] else ""))


if __name__ == "__main__":
    main()
