#!/usr/bin/env python3
"""Which YOLOE setup finds the people? Counts frames with at least one detection, per model / prompt list and
score threshold, on every Nth frame of one or more sequences. Runs in ~/yoloe_env with Ultralytics (PyTorch, so
it shows the model's own ability; our C++/TensorRT path was checked to give the same detections).

    ~/yoloe_env/bin/python scripts/yoloe/compare_variants.py --every 25 \
        --seqs ~/datasets/rgbd_dataset_freiburg3_walking_xyz ~/datasets/rgbd_dataset_freiburg3_sitting_xyz

Reference: YOLOv5n (C++, threshold 0.4) found people in 7 of 9 walking_xyz frames (every 100th); YOLOE-11S with
the 5-class list in 3 of 9.
"""
import argparse
import glob
import os
import time

from ultralytics import YOLOE

VARIANTS = [
    ("11s, 5 classes", "yoloe-11s-seg.pt", ["person", "car", "motorcycle", "bus", "truck"]),
    ("11s, person", "yoloe-11s-seg.pt", ["person"]),
    ("11s, person synonyms", "yoloe-11s-seg.pt", ["person", "people", "man", "woman", "pedestrian"]),
    ("11m, person", "yoloe-11m-seg.pt", ["person"]),
    ("26s, person", "yoloe-26s-seg.pt", ["person"]),
]
VARIANTS_26 = [
    ("26s, person", "yoloe-26s-seg.pt", ["person"]),
    ("26s, person synonyms", "yoloe-26s-seg.pt", ["person", "people", "man", "woman", "pedestrian"]),
    ("26s, person + objects", "yoloe-26s-seg.pt", ["person", "box", "balloon", "chair", "bag"]),
    ("26m, person", "yoloe-26m-seg.pt", ["person"]),
]
THRESH = [0.1, 0.25, 0.4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--only", nargs="*", default=None, help="variant numbers to run (1-based)")
    ap.add_argument("--set", choices=["first", "26"], default="first",
                    help="first = the 5 variants of the first comparison; 26 = YOLOE-26 variants")
    a = ap.parse_args()
    variants = VARIANTS_26 if a.set == "26" else VARIANTS
    os.chdir(os.path.expanduser("~/yoloe_models"))   # weights and text encoders are cached here

    frames = []
    for s in a.seqs:
        fs = sorted(glob.glob(os.path.join(os.path.expanduser(s), "rgb", "*.png")))
        frames += [(os.path.basename(s.rstrip("/")), f) for f in fs[::a.every]]
    print(f"{len(frames)} frames\n")
    print(f"{'variant':24s} {'sequence':40s} " + " ".join(f"frames>={t:<4}" for t in THRESH) + "  best score (median)  ms/frame")
    for k, (label, weights, names) in enumerate(variants, 1):
        if a.only and str(k) not in a.only:
            continue
        try:
            m = YOLOE(weights)
            m.eval()
            try:
                m.set_classes(names)
            except TypeError:
                m.set_classes(names, m.get_text_pe(names))
        except Exception as e:
            print(f"{label:24s} could not load: {e}")
            continue
        per_seq = {}
        t0 = time.time()
        for seq, f in frames:
            r = m.predict(f, conf=min(THRESH), imgsz=640, verbose=False)[0]
            best = float(r.boxes.conf.max()) if len(r.boxes) else 0.0
            per_seq.setdefault(seq, []).append(best)
        ms = 1000 * (time.time() - t0) / len(frames)
        for seq, bests in per_seq.items():
            counts = " ".join(f"{sum(b >= t for b in bests):>3}/{len(bests):<6}" for t in THRESH)
            med = sorted(bests)[len(bests) // 2]
            print(f"{label:24s} {seq:40s} {counts}  {med:18.2f}  {ms:8.0f}")
    print("\nfr1_* sequences (room, desk, desk2, 360) have no people: any frame counted there is a false detection.")
    print("ms/frame is PyTorch on this machine (CPU or GPU, whichever torch uses), not the TensorRT speed.")


if __name__ == "__main__":
    main()
