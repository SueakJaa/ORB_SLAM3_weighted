#!/usr/bin/env python3
"""Which word makes YOLOE find the Bonn boxes? One single-class prompt at a time, scores per frame.

    ~/yoloe_env/bin/python scripts/yoloe/word_check.py --every 25 \
        --pos ~/datasets/rgbd_bonn_moving_obstructing_box2 ~/datasets/rgbd_bonn_placing_obstructing_box \
        --neg ~/datasets/rgbd_bonn_crowd3 ~/datasets/rgbd_dataset_freiburg1_room

--pos: sequences with a box in many frames; --neg: sequences without a moving box (a detection there is a false
alarm, although static boxes in the room can be real). Prints, per word and sequence, how many frames reach a
score of 0.1 / 0.25 / 0.4 and the median best score. With --save DIR it saves pictures with the boxes drawn for
the best word on the first --pos sequence, so you can see WHAT it found.
Runs with Ultralytics (PyTorch); the C++/TensorRT path gives the same detections for the same export.
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLOE

WORDS = ["box", "cardboard box", "carton", "cardboard", "large cardboard box", "package", "panel", "board"]
THRESH = [0.1, 0.25, 0.4]


def frames_of(seqs, every):
    out = []
    for s in seqs:
        fs = sorted(glob.glob(os.path.join(os.path.expanduser(s), "rgb", "*.png")))
        out += [(os.path.basename(s.rstrip("/")), f) for f in fs[::every]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", nargs="+", required=True)
    ap.add_argument("--neg", nargs="*", default=[])
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--weights", default="yoloe-26s-seg.pt")
    ap.add_argument("--words", nargs="*", default=WORDS)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    pos, neg = frames_of(a.pos, a.every), frames_of(a.neg, a.every)
    os.chdir(os.path.expanduser("~/yoloe_models"))
    m = YOLOE(a.weights)
    m.eval()
    print(f"{len(pos)} frames with boxes, {len(neg)} without moving boxes, model {a.weights}\n")
    print(f"{'word':22s} {'sequence':36s} " + " ".join(f">={t:<5}" for t in THRESH) + "  median best")
    best_word, best_n = None, -1
    for w in a.words:
        try:
            m.set_classes([w])
        except TypeError:
            m.set_classes([w], m.get_text_pe([w]))
        per = {}
        for seq, f in pos + neg:
            r = m.predict(f, conf=min(THRESH), imgsz=640, verbose=False)[0]
            per.setdefault(seq, []).append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
        for seq, b in per.items():
            c = " ".join(f"{sum(x >= t for x in b):>3}/{len(b):<3}" for t in THRESH)
            print(f"{w:22s} {seq:36s} {c}  {sorted(b)[len(b) // 2]:.2f}")
        n = sum(x >= 0.25 for seq, b in per.items() for x in b if seq in {s for s, _ in pos})
        if n > best_n:
            best_word, best_n = w, n
        print()
    print(f"most frames with a box at score >= 0.25: '{best_word}' ({best_n} of {len(pos)})")
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        try:
            m.set_classes([best_word])
        except TypeError:
            m.set_classes([best_word], m.get_text_pe([best_word]))
        first = pos[0][0]
        for seq, f in pos:
            if seq != first:
                continue
            r = m.predict(f, conf=0.1, imgsz=640, verbose=False)[0]
            cv2.imwrite(os.path.join(a.save, os.path.basename(f)), r.plot())
        print(f"pictures for '{best_word}' (score >= 0.1) in {a.save}")


if __name__ == "__main__":
    main()
