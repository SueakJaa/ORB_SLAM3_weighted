#!/usr/bin/env python3
"""One Markdown table across experiments: ORB-SLAM3, GEOK2_G10, GEOK2_MF, GEOK2Z_MF on TUM (12) and Bonn (10).

Usage (from ~/ORB_SLAM3), after evaluate.py has written metrics.csv for thesis_z, thesis_final, bonn_baseline:
    python3 scripts/eval/combined_table.py                       # prints the table, writes results/combined_table.md
    python3 scripts/eval/combined_table.py --tum-runs 10 --bonn-runs 5

Numbers come from each experiment's metrics.csv, so the scoring is the pipeline's own: one pose per timestamp
(repeated timestamps written while RECENTLY_LOST are dropped, not scored), association |dt| <= 10 ms, ATE = RMSE
after SE(3) Umeyama alignment per run; the table shows the median over runs. A run fails if ATE > 0.1 m or it
crashed. Only runs 1..N are used (N = --tum-runs / --bonn-runs), so every variant has the same N.
p = two-sided Mann-Whitney U on per-run ATE, GEOK2Z_MF vs GEOK2_MF, then Holm over the sequences of each dataset.
"""
import argparse
import csv
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import mann_whitney_p  # noqa: E402
from common import short  # noqa: E402

TUM = ["freiburg3_walking_xyz", "freiburg3_walking_static", "freiburg3_walking_halfsphere", "freiburg3_walking_rpy",
       "freiburg3_sitting_xyz", "freiburg3_sitting_static", "freiburg3_sitting_halfsphere",
       "freiburg2_desk_with_person", "freiburg1_room", "freiburg1_desk", "freiburg1_desk2", "freiburg1_360"]
BONN_DEV = ["bonn_crowd3", "bonn_synchronous2", "bonn_moving_obstructing_box2", "bonn_placing_obstructing_box",
            "bonn_removing_obstructing_box"]
BONN = ["bonn_balloon", "bonn_balloon2", "bonn_crowd", "bonn_crowd2", "bonn_person_tracking", "bonn_person_tracking2",
        "bonn_moving_nonobstructing_box", "bonn_moving_obstructing_box", "bonn_synchronous", "bonn_static"]
LABELS = {"A0_orbslam3": "ORB-SLAM3", "GEOK2Z_MF_PAR_TRT": "Old (YOLOv5n + switch)", "YE26_SW": "YOLOE-26S + switch"}
VARIANTS = [("A0_orbslam3", "ORB-SLAM3"), ("GEOK2_G10", "GEOK2_G10"), ("GEOK2_MF", "GEOK2_MF"),
            ("GEOK2Z_MF", "GEOK2Z_MF")]
TEST = ("GEOK2Z_MF", "GEOK2_MF")   # p = TEST[0] vs TEST[1]
# where each variant's runs live: TUM GEOK2_G10 was only run in the ablation experiment
TUM_SRC = {"A0_orbslam3": "thesis_z", "GEOK2_G10": "thesis_final", "GEOK2_MF": "thesis_z", "GEOK2Z_MF": "thesis_z",
           "GEOK2Z_MF_PAR_TRT": "thesis_z", "GEOK2Z_MF_PAR": "thesis_z", "GEOK2Z_MFD30V2": "thesis_z"}
BONN_SRC = {v: "bonn_baseline" for v in TUM_SRC}
FAIL_M = 0.1


def load(root, exp):
    p = os.path.join(root, exp, "metrics.csv")
    if not os.path.exists(p):
        sys.exit(f"missing {p}: run  python3 scripts/eval/evaluate.py scripts/eval/configs/{exp}.yaml  first")
    with open(p) as f:
        return list(csv.DictReader(f))


def holm(ps):
    order = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, run_max, m = [None] * len(ps), 0.0, len(order)
    for k, (p, i) in enumerate(order):
        run_max = max(run_max, min(1.0, (m - k) * p))
        out[i] = run_max
    return out


def cell_stats(rows, seq, var, n):
    rs = [r for r in rows if r["sequence"] == seq and r["variant"] == var and int(r["run"]) <= n]
    ok = [r for r in rs if r["status"] == "ok" and r["ate_rmse"]]
    ate = [float(r["ate_rmse"]) for r in ok]
    tr = [float(r["tracked_pct"]) for r in ok if r.get("tracked_pct")]
    return {"n": len(rs), "ate": ate, "med": st.median(ate) if ate else None,
            "fail": sum(a > FAIL_M for a in ate) + (len(rs) - len(ok)),
            "track": st.mean(tr) if tr else None}


def fmt_p(p):
    if p is None:
        return "-"
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


def block(title, seqs, src, n, data):
    lines = [f"**{title}** ({n} runs per variant)", "",
             "| Sequence | " + " | ".join(f"{lab} ATE / fail / track%" for _, lab in VARIANTS) +
             f" | p ({TEST[0]} vs {TEST[1]}) | p Holm |",
             "|---|" + "---|" * len(VARIANTS) + "---|---|"]
    cells, ps = [], []
    for s in seqs:
        c = {v: cell_stats(data[src[v]], s, v, n) for v, _ in VARIANTS}
        a, b = c[TEST[0]]["ate"], c[TEST[1]]["ate"]
        ps.append(mann_whitney_p(a, b) if len(a) >= 3 and len(b) >= 3 else None)
        cells.append(c)
    ph = holm(ps)
    short_n = []
    for s, c, p, h in zip(seqs, cells, ps, ph):
        row = []
        for v, _ in VARIANTS:
            d = c[v]
            if d["n"] < n:
                short_n.append(f"{short(s)} {v}: {d['n']}/{n} runs")
            med = f"{d['med']:.4f}" if d["med"] is not None else "-"
            tr = f"{d['track']:.1f}" if d["track"] is not None else "-"
            row.append(f"{med} / {d['fail']}/{d['n']} / {tr}")
        lines.append(f"| {short(s)} | " + " | ".join(row) + f" | {fmt_p(p)} | {fmt_p(h)} |")
    return lines, short_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--tum-runs", type=int, default=10)
    ap.add_argument("--bonn-runs", type=int, default=5)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="variant names in column order (default: ORB-SLAM3, GEOK2_G10, GEOK2_MF, GEOK2Z_MF); "
                         "EXP:VARIANT takes the variant from that experiment for both datasets (e.g. stage1_tum:YE26_SW)")
    ap.add_argument("--tum-only", action="store_true", help="only the TUM block")
    ap.add_argument("--bonn-only", action="store_true", help="only the Bonn block")
    ap.add_argument("--bonn-dev", action="store_true", help="Bonn block over the 5 development sequences, not the test set")
    ap.add_argument("--test", nargs=2, default=None, metavar=("A", "B"),
                    help="Mann-Whitney of A against B (default: GEOK2Z_MF GEOK2_MF)")
    ap.add_argument("--out", default="combined_table.md")
    a = ap.parse_args()
    global VARIANTS, TEST
    if a.variants:
        VARIANTS = []
        for v in a.variants:
            if ":" in v:
                exp, var = v.split(":", 1)
                TUM_SRC[var] = exp
                BONN_SRC[var] = exp
                v = var
            VARIANTS.append((v, LABELS.get(v, v)))
    if a.test:
        TEST = tuple(a.test)
    missing = [v for v in [x for x, _ in VARIANTS] + list(TEST) if v not in TUM_SRC]
    if missing:
        sys.exit(f"unknown variant(s) {missing}; known: {sorted(TUM_SRC)}")
    if TEST[0] not in [v for v, _ in VARIANTS] or TEST[1] not in [v for v, _ in VARIANTS]:
        sys.exit("both --test variants must be among --variants")
    used = [v for v, _ in VARIANTS]
    exps = (set() if a.bonn_only else {TUM_SRC[v] for v in used}) | (set() if a.tum_only else {BONN_SRC[v] for v in used})
    data = {e: load(a.root, e) for e in exps}
    out = ["ATE = median over runs of ATE RMSE [m]; fail = runs with ATE > 0.1 m or crashed; "
           f"track% = mean share of frames with a pose. p = Mann-Whitney U, {TEST[0]} vs {TEST[1]}.", ""]
    l1, w1 = ([], []) if a.bonn_only else block("TUM RGB-D", TUM, TUM_SRC, a.tum_runs, data)
    if a.tum_only:
        l2, w2 = [], []
    else:
        l2, w2 = block("Bonn RGB-D Dynamic" + (" (development sequences)" if a.bonn_dev else ""),
                       BONN_DEV if a.bonn_dev else BONN, BONN_SRC, a.bonn_runs, data)
    out += l1 + [""] + l2
    if w1 + w2:
        out += ["", "Missing runs: " + "; ".join(w1 + w2)]
    txt = "\n".join(out) + "\n"
    print(txt)
    with open(os.path.join(a.root, a.out), "w") as f:
        f.write(txt)
    print(f"-> {os.path.join(a.root, a.out)}")


if __name__ == "__main__":
    main()
