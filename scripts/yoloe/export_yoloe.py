#!/usr/bin/env python3
"""Export YOLOE-seg with a fixed class list to ONNX (Stage 1). Run in the separate env (~/yoloe_env).

    ~/yoloe_env/bin/python scripts/yoloe/export_yoloe.py --out-dir ~/yoloe_models [--model yoloe-11s-seg.pt]
           [--classes person car motorcycle bus truck] [--test frame.png ...]

set_classes() before export bakes the class list into the ONNX graph, so in C++ it is a fixed-class YOLO11-seg
model: outputs [1, 4+nc+32, 8400] and protos [1, 32, 160, 160]. The first run downloads the text encoder.
Default classes = the YOLOv5 dynamic set used so far (person, car, motorcycle, bus, truck): changing only the
detector, not the classes, for the first comparison.
"""
import argparse
import os
import shutil

from ultralytics import YOLOE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yoloe-11s-seg.pt")
    ap.add_argument("--classes", nargs="+", default=["person", "car", "motorcycle", "bus", "truck"])
    ap.add_argument("--out-dir", default=os.path.expanduser("~/yoloe_models"))
    ap.add_argument("--test", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    os.chdir(a.out_dir)   # weights, text encoder and the ONNX file all land here

    m = YOLOE(a.model)
    m.eval()
    try:
        m.set_classes(a.classes)
    except TypeError:   # older Ultralytics versions want the text embeddings too
        m.set_classes(a.classes, m.get_text_pe(a.classes))
    p = m.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
    import onnx
    g = onnx.load(p).graph
    for t in list(g.input) + list(g.output):
        print("IO", t.name, [d.dim_value for d in t.type.tensor_type.shape.dim])
    with open(os.path.splitext(p)[0] + ".classes.txt", "w") as f:
        f.write("\n".join(a.classes) + "\n")
    print("classes (index order in the ONNX):", a.classes)
    for img in a.test:
        r = m.predict(img, conf=0.4, verbose=False)[0]
        print(os.path.basename(img), [(a.classes[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)])
        r.save(os.path.join(a.out_dir, "ultra_" + os.path.basename(img)))
    print("ONNX:", os.path.abspath(p))


if __name__ == "__main__":
    main()
