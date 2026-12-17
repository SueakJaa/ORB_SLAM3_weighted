#!/usr/bin/env python3
"""How does the keyframe switch behave with each detector? Summarises diag_frames.csv (runs made with
DSLAM_DIAG=1) per sequence, variant and run.

    python3 scripts/eval/compare_switch.py scripts/eval/configs/stage1_switchdiag.yaml

Columns
  det%        frames whose dynamic region holds any keypoint (yolo_frac > 0)
  region%     mean share of keypoints inside the dynamic region, over those frames
  hit%        frames with at least 5 % of keypoints inside (the switch's YOLO-hit rule)
  switch%     frames with the switch on (keyframe cap + map filter active)
  KFs         keyframes created
  out in/out  outlier share of matched points inside / outside the region (frames with a region); the switch's
              motion test needs inside clearly above outside
  mapout%     mean share of keypoints the map filter keeps out of the map (dyn_map_frac), frames with the switch on
  newMP in    share of new map points created inside the detector's boxes (new_mp_in_box / new_mp); with the map
              filter working these should be few
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402


def summarise(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None
    f = lambda r, k: float(r.get(k) or 0)
    n = len(rows)
    withreg = [r for r in rows if f(r, "yolo_frac") > 0]
    det = 100 * len(withreg) / n
    region = 100 * sum(f(r, "yolo_frac") for r in withreg) / len(withreg) if withreg else 0.0
    hit = 100 * sum(f(r, "yolo_frac") >= 0.05 for r in rows) / n
    sw = 100 * sum(f(r, "kf_rule_active") > 0 for r in rows) / n
    kfs = int(sum(f(r, "kf_created") for r in rows))
    oi = sum(f(r, "outliers_in_box") for r in withreg)
    ii = sum(f(r, "inliers_in_box") for r in withreg)
    ot = sum(f(r, "outliers") for r in withreg)
    mt = sum(f(r, "matched") for r in withreg)
    inside = 100 * oi / (oi + ii) if oi + ii > 0 else 0.0
    out_n = mt - (oi + ii)
    outside = 100 * (ot - oi) / out_n if out_n > 0 else 0.0
    on = [r for r in rows if f(r, "kf_rule_active") > 0]
    mapout = 100 * sum(f(r, "dyn_map_frac") for r in on) / len(on) if on else 0.0
    nmp = sum(f(r, "new_mp") for r in rows)
    nmp_in = 100 * sum(f(r, "new_mp_in_box") for r in rows) / nmp if nmp > 0 else 0.0
    return n, det, region, hit, sw, kfs, inside, outside, mapout, nmp_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = os.path.join(os.path.expanduser(cfg["results_root"]), cfg["name"])
    print(f"{'sequence':28s} {'variant':22s} {'run':6s} {'frames':>6s} {'det%':>6s} {'region%':>8s} {'hit%':>6s} "
          f"{'switch%':>8s} {'KFs':>5s} {'out in%':>8s} {'out out%':>9s} {'mapout%':>8s} {'newMP in%':>10s}")
    for seq in cfg["sequences"]:
        for var in cfg["variants"]:
            vd = os.path.join(root, seq, var)
            if not os.path.isdir(vd):
                continue
            for run in sorted(os.listdir(vd)):
                p = os.path.join(vd, run, "diag_frames.csv")
                if not os.path.isfile(p):
                    continue
                s = summarise(p)
                if s:
                    n, det, region, hit, sw, kfs, inside, outside, mapout, nmp_in = s
                    print(f"{seq:28s} {var:22s} {run:6s} {n:6d} {det:6.1f} {region:8.1f} {hit:6.1f} {sw:8.1f} "
                          f"{kfs:5d} {inside:8.1f} {outside:9.1f} {mapout:8.1f} {nmp_in:10.1f}")


if __name__ == "__main__":
    main()
