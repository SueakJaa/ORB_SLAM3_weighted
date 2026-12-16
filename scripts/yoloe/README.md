# Stage 1: YOLOE-seg as the detector

The C++ detector (`src/YOLOdetector.cc`) recognises the model by its outputs: YOLOv5 (`[1,N,85]`) as before, or
YOLO11/YOLOE segmentation (`[1, 4+nc+32, 8400]` + protos `[1, 32, 160, 160]`). For segmentation models every
exported class counts as possibly dynamic, the mask is the union of the instance masks (each cut to its box,
as Ultralytics does), duplicate boxes are removed per class, and the map filter still gets the boxes shrunk to
80 %, as with YOLOv5. Checked against Ultralytics (YOLO11n-seg, onnxruntime outputs, bus.jpg): same 4 objects,
mask IoU 0.95 (the difference is the 1-pixel dilation the C++ code adds).

Model choice (16 Dec, compare_variants.py, every 25th frame of walking_xyz / sitting_xyz, threshold 0.4):
YOLOE-11S found people in 9/35 and 7/51 frames, YOLOE-26S with the prompt "person" in 30/35 and 51/51 (median
best score 0.70). YOLOE-26S is used. In Ultralytics 8.4.240 YOLO26-seg exports in the same [1, 4+nc+32, 8400]
layout as YOLO11 (checked: same 5 objects as Ultralytics on bus.jpg, mask IoU 0.97); the end-to-end layout
[1, 300, 38] is also decoded, in case another version exports that.

Settings: `DSLAM_YOLO_MODEL` (ONNX), `DSLAM_YOLO_TRT` (engine), `DSLAM_YOLO_CONF` (0.4),
`DSLAM_YOLO_NMS_IOU` (0.5), `DSLAM_YOLO_SEG_MASK` (1 = instance masks, 0 = shrunk boxes like YOLOv5).

## Steps (from ~/ORB_SLAM3, one at a time)

1. Export (separate Python env, see the chat for setting up ~/yoloe_env):

       ~/yoloe_env/bin/python scripts/yoloe/export_yoloe.py --out-dir ~/yoloe_models

2. TensorRT engine (same script as for YOLOv5):

       python3 scripts/trt/build_engine.py --onnx ~/yoloe_models/yoloe-11s-seg.onnx --out ~/yoloe_models/yoloe-11s-seg_fp32.engine

3. Check our C++ detector on frames (pictures with masks in red, map-filter boxes in yellow):

       mkdir -p ~/yoloe_models/check && DSLAM_YOLO_MODEL=~/yoloe_models/yoloe-11s-seg.onnx DSLAM_YOLO_TRT=~/yoloe_models/yoloe-11s-seg_fp32.engine ./tools/yolo_mask_check ~/yoloe_models/check $(ls ~/datasets/rgbd_dataset_freiburg3_walking_xyz/rgb/*.png | sed -n '1~100p')
