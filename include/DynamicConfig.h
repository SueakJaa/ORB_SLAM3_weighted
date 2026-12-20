// DynamicConfig.h
// Run-time switches for the semantic-geometric weighting experiments.
// Every value is read once from an environment variable, so all four
// configurations run from the same binary (no more commenting lines in/out).
//
//   DSLAM_MODE        baseline | geo | yolo | proposed   (default: proposed)
//                       baseline : plain ORB-SLAM3 (YOLO not loaded, no weighting)
//                       geo      : w = exp(-chi2 / sigma)
//                       yolo     : w = max(min_sem, 1 - c)
//                       proposed : w = w_sem * w_geo
//   DSLAM_SIGMA       geometric decay sigma                (default: 20)
//   DSLAM_MIN_SEM     minimum semantic weight              (default: 0.3)
//   DSLAM_YOLO_CONF   YOLO confidence threshold            (default: 0.4)
//   DSLAM_YOLO_MODEL  path to yolov5n.onnx                 (default: old hard-coded path)
//   DSLAM_SECOND_OPT  1 = extra PoseOptimization after TrackLocalMap (old v3 behaviour)
//                     0 = paper behaviour                  (default: 0)
//   DSLAM_VERBOSE     1 = per-frame debug prints           (default: 0, keep 0 for timing)
//   DSLAM_YOLO_LETTERBOX 1 = YOLOv5-style letterbox input (keep aspect ratio, pad with grey)
//                     0 = stretch the image to 640x640 (v3-v12 behaviour; on 640x480 TUM frames
//                         this lowers YOLOv5n confidence so much that nothing passes 0.4)
//                                                          (default: 1)
//   DSLAM_YOLO_GPU    1 = run YOLO on CUDA if OpenCV was built with CUDA (default: 1)
//                     0 = force CPU
//   DSLAM_CHI2_GATE   when and how PoseOptimization rejects outliers  (default: weighted)
//                     weighted = test the weighted chi2 after every round (v4/v5 behaviour;
//                                with w_geo the weighted chi2 never exceeds 7.36, so in
//                                practice nothing is rejected)
//                     raw      = test the unweighted chi2 after every round (ORB-SLAM3)
//                     late     = no rejection after rounds 0 and 1; unweighted test after
//                                rounds 2 and 3 (soft first, hard rejection only at the end)
//   DSLAM_LABELS      which outlier labels (mvbOutlier) PoseOptimization hands to the rest of
//                     ORB-SLAM3 (tracking discards, new keyframe points, map point statistics,
//                     keyframe decision). The optimisation itself is unchanged.   (default: opt)
//                     opt  = labels from the gate used during optimisation (normal behaviour)
//                     raw  = relabel after the last round with the unweighted chi2 test
//                     none = report every point as inlier
//   DSLAM_IGNORE      comma-separated list: places in Tracking that should ignore the outlier label
//                     (labels are still computed normally; only that one use is switched off)
//                     E1 = tracking discard: outlier points keep their map-point link
//                          (TrackReferenceKeyFrame / TrackWithMotionModel)
//                     E2 = pre-keyframe cleanup: outlier links are not removed before the next frame /
//                          CreateNewKeyFrame (which would otherwise create NEW map points there)
//                     E3 = map statistics: outliers also count as "found" (MapPoint::IncreaseFound)
//                     E4 = keyframe decision: outliers count as tracked close points (NeedNewKeyFrame)
//                     E5 = E5a + E5b
//                     E5a = outliers count in the inlier number for the tracking-OK test only
//                     E5b = outliers count in the inlier number for the keyframe decision only
//                           (mnMatchesInliersKF in NeedNewKeyFrame)
//                     E6 = frame-to-frame matching: last frame's outliers are still projected and
//                          matched into the current frame (ORBmatcher::SearchByProjection)
//                     e.g. DSLAM_IGNORE=E2   or   DSLAM_IGNORE=E1,E2,E3,E4,E5   (default: empty)
//   DSLAM_KF_SEMANTIC 1 = in E4 / E5b, ignore an outlier label ONLY if the keypoint lies inside a
//                         YOLO dynamic box (outliers on static scene parts still trigger keyframes).
//                         Loads YOLO (YOLO is then used for the keyframe decision only).
//                     0 = E4 / E5b ignore every outlier label           (default: 0)
//   DSLAM_KF_SWITCH   1 = the E4 / E5b rule is active only while YOLO sees dynamic objects:
//                         on frames where at least DSLAM_KF_SWITCH_MIN of the keypoints lie in YOLO
//                         boxes, and for DSLAM_KF_SWITCH_HOLD frames after the last such frame.
//                         Otherwise the keyframe decision is plain ORB-SLAM3.   (default: 0)
//   DSLAM_KF_SWITCH_MIN   fraction of keypoints inside boxes                (default: 0.05)
//   DSLAM_KF_SWITCH_HOLD  frames the rule stays on after the last detection (default: 30)
//   DSLAM_KF_MIN_GAP  N > 0 = at most one keyframe every N frames (plain rate cap)  (default: 0 = off)
//                     With DSLAM_KF_SWITCH=1 the cap applies only while YOLO sees dynamic objects.
//   DSLAM_DIAG        1 = write one CSV line per tracked frame to DSLAM_DIAG_FILE
//                         (default diag_frames.csv): outliers, outliers inside YOLO boxes, keyframe
//                         decision inputs, keyframe created, new map points inside/outside boxes.
//                         Loads YOLO (changes timing slightly; use for analysis, not for timing).
//   DSLAM_KERNEL      robust kernel in PoseOptimization                (default: huber)
//                     huber  = ORB-SLAM3 default (delta^2 = 5.991 mono / 7.815 stereo)
//                     cauchy = same deltas
//                     welsch = rho'(e2) = exp(-e2 / DSLAM_SIGMA): the same function as w_geo,
//                              but re-evaluated in every iteration instead of frozen after round 0
//   DSLAM_MAP_FILTER  1 = never create map points on keypoints inside a YOLO dynamic box
//                         (map initialisation, new keyframes, LocalMapping triangulation).
//                         Loads YOLO even in geo mode; YOLO is then used for the map only.
//                     0 = off                                 (default: 0)

#pragma once

#include <cstdlib>
#include <string>
#include <algorithm>
#include <iostream>

namespace ORB_SLAM3
{

struct DynamicConfig
{
    enum Mode { BASELINE = 0, GEO = 1, YOLO = 2, PROPOSED = 3 };

    Mode        mode       = PROPOSED;
    float       sigma      = 20.0f;
    float       minSem     = 0.3f;
    float       yoloConf   = 0.4f;
    int         yoloSegMask = 1;      // DSLAM_YOLO_SEG_MASK: segmentation models (YOLOE/YOLO11-seg): 1 = instance masks, 0 = shrunk boxes as for YOLOv5
    float       yoloNmsIou  = 0.5f;
    float       yoloSegBoxScale = 0.8f; // DSLAM_YOLO_SEG_BOX_SCALE: size of a segmentation model's boxes for the map filter (0.8 = as YOLOv5)
    int         yoloSegDilate = 1;    // DSLAM_YOLO_SEG_DILATE: widen instance masks by this many pixels (1 = as before)   // DSLAM_YOLO_NMS_IOU: NMS overlap for segmentation models (masks are computed only for kept boxes)
    std::string yoloModel  = "/home/shirt/yolov5_models/yolov5n.onnx";
    bool        secondOpt  = false;
    bool        verbose    = false;
    bool        yoloGpu    = true;
    int         yoloFp16   = 0;      // DSLAM_YOLO_FP16: 1 = CUDA half precision (DNN_TARGET_CUDA_FP16)
    std::string yoloTrt;              // DSLAM_YOLO_TRT: TensorRT engine file; empty = OpenCV DNN (scripts/trt/README.md)
    bool        yoloLetterbox = true; // DSLAM_YOLO_LETTERBOX
    int         yoloParallel = 0;     // DSLAM_YOLO_PARALLEL: 1 = run YOLO in a second thread while the ORB features of
                                      // the SAME frame are extracted (same detections, same frame: only the wall time changes)
    enum Gate   { GATE_WEIGHTED = 0, GATE_RAW = 1, GATE_LATE = 2 };
    enum Kernel { KERNEL_HUBER = 0, KERNEL_CAUCHY = 1, KERNEL_WELSCH = 2 };
    enum Labels { LABELS_OPT = 0, LABELS_RAW = 1, LABELS_NONE = 2 };
    Gate        gate       = GATE_WEIGHTED;
    Labels      labels     = LABELS_OPT;
    bool        ignE1 = false, ignE2 = false, ignE3 = false, ignE4 = false, ignE5a = false, ignE5b = false, ignE6 = false;
    bool        kfSemantic = false;   // DSLAM_KF_SEMANTIC=1
    bool        kfSwitch   = false;   // DSLAM_KF_SWITCH=1
    float       kfSwitchMin  = 0.05f;
    int         kfSwitchHold = 30;
    int         kfSwitchPersist = 1;     // DSLAM_KF_SWITCH_PERSIST: YOLO must fire k frames in a row
    float       kfSwitchGeo     = 0.0f;  // DSLAM_KF_SWITCH_GEO: min outlier ratio inside boxes (0 = off)
    float       kfSwitchGeoRel  = 0.0f;  // DSLAM_KF_SWITCH_GEO_REL: and at least this much above the ratio outside
    int         kfSwitchGeoPts  = 10;    // DSLAM_KF_SWITCH_GEO_PTS: min matched map points inside boxes
    float       kfSwitchGeoZ    = 0.0f;  // DSLAM_KF_SWITCH_GEO_Z: >0 replaces the fixed margin GEO_REL by a one-sided
                                         // two-proportion z-test (inside outlier ratio significantly above
                                         // outside, given the point counts); 3.09 = p < 0.001. 0 = margin (v18)
    int         kfSwitchGeoMinConf = 1;  // DSLAM_KF_SWITCH_GEO_MINCONF: confirmations within the keep window
                                         // needed before YOLO alone may keep the switch on
    int         kfSwitchGeoKeep = 0;     // DSLAM_KF_SWITCH_GEO_KEEP: after a geometric confirmation, YOLO
                                         // alone keeps the switch on for this many frames (0 = off)
    int         kfMinGap   = 0;       // DSLAM_KF_MIN_GAP
    int         kfCapBypass = 0;      // DSLAM_KF_CAP_BYPASS: cap does not block a keyframe when fewer than
                                      // this many map points are tracked (tracking about to fail; 0 = off)
    bool        diag       = false;   // DSLAM_DIAG=1
    std::string diagFile   = "diag_frames.csv";
    Kernel      kernel     = KERNEL_HUBER;
    int         mapFilter  = 0;       // DSLAM_MAP_FILTER: 0 off, 1 no new map points inside YOLO boxes,
                                      // 2 the same but only while the keyframe switch is on (confirmed moving people)
    int         mapFilterSites = 3;    // DSLAM_MAP_FILTER_SITES: 1 Tracking (new keyframe's close points),
                                       // 2 LocalMapping triangulation, 3 both
    int         mapFilterInit = -1;    // DSLAM_MAP_FILTER_INIT: filter the initial map too? 1 yes, 0 no,
                                       // -1 auto (mode 1: yes; mode 2: only if the switch is on - it never is at start)
    float       mapFilterDepth = 0.0f; // DSLAM_MAP_FILTER_DEPTH: keep only points within this depth [m] of the
                                       // person out of the map (0 = the whole box)
    // v21 (Item A): per-point depth evidence. The depth band only says WHERE a person is; this asks whether the
    // point has MOVED. Each band point is back-projected with the current pose, moved into a frame
    // DSLAM_MAP_DEPTH_GAP frames earlier and its predicted depth compared with the depth measured there.
    // Consistent (|z_pred - z_meas| <= K * sqrt(s(z_pred)^2 + s(z_meas)^2) + POSE, s(z) = 1.425e-3 z^2,
    // Kinect axial noise) = static -> the point may enter the map. Inconsistent = moved -> kept out.
    int         mapDepthTest = 0;      // DSLAM_MAP_DEPTH_TEST: 1 = on (needs DSLAM_MAP_FILTER and a depth band)
    int         mapDepthGap  = 30;     // DSLAM_MAP_DEPTH_GAP: frames back (30 = 1 s at 30 Hz; a walking person
                                       // moves more than a body width, a seated one stays)
    float       mapDepthK    = 3.0f;   // DSLAM_MAP_DEPTH_K: noise multiplier
    int         mapDepthViews = 1;     // DSLAM_MAP_DEPTH_VIEWS: 1 = the frame GAP back; 2 = also GAP/2 back, static
                                       // only if both agree
    float       mapDepthPose = 0.02f;  // DSLAM_MAP_DEPTH_POSE: allowance for pose error [m]
    // v22 (Item B): a trigger that needs no YOLO. Every frame, the depth image is moved into a frame
    // DSLAM_DEPTH_TRIG_GAP frames earlier with the motion-model pose; pixels that are closer now than what that
    // frame measured there (beyond Kinect noise, K * sqrt(s1^2 + s2^2) + POSE) have something new in them. The
    // largest connected region of such pixels (8-connected, on a grid subsampled by SCALE) counts as a hit if it
    // covers >= AREA % of the valid pixels and >= FOCUS of all such pixels (one object, not pose error). After
    // PERSIST hits in a row the keyframe switch turns on (same hold as YOLO) and the region's keypoints are kept
    // out of the map. Chosen offline on development data only (scripts/itemb, 18 Nov): 3 %, 10 frames.
    int         depthTrig = 0;          // DSLAM_DEPTH_TRIG: 1 = on (needs DSLAM_KF_SWITCH=1)
    int         depthTrigTrack = 0;     // DSLAM_DEPTH_TRIG_TRACK: 1 = while on, the region's keypoints are also
                                        // ignored in tracking (matching skips them), not only kept out of the map
    int         noLoop = 0;             // DSLAM_NO_LOOP: 1 = no loop closing / map merging (diagnosis)
    int         yoloOff = 0;            // DSLAM_YOLO_OFF: 1 = never run YOLO (geometry-only trigger, ablation)

    // ---- Stage 1: soft per-landmark weights (src/LandmarkWeight.cc) ----
    int         weightMode   = 0;       // DSLAM_WEIGHT: 0 off, 1 soft (running average), 2 hard (0/1, ablation)
    int         weightUse    = 15;      // DSLAM_WEIGHT_USE bits: 1 pose optimisation, 2 local BA, 4 keyframe decision,
                                        //   8 new map points
    float       weightAlpha  = 0.3f;    // DSLAM_WEIGHT_ALPHA: w <- (1-a) w + a (1-d)
    float       weightAlphaDown = -1.0f; // DSLAM_WEIGHT_ALPHA_DOWN: a when trust falls (< 0: = ALPHA)
    float       weightAlphaUp   = -1.0f; // DSLAM_WEIGHT_ALPHA_UP: a when trust rises (< 0: = ALPHA)
    float       weightOutside = 0.3f;   // DSLAM_WEIGHT_OUTSIDE: evidence outside masks = this x the point's own motion
    float       weightDetFull = 0.5f;   // DSLAM_WEIGHT_DET_FULL: detector score that counts as full evidence (weaker: less)
    float       weightMin    = 0.05f;   // DSLAM_WEIGHT_MIN: floor of the weight used by the optimisers (soft mode)
    float       weightNewThr = 0.5f;    // DSLAM_WEIGHT_NEW_THR: no new map point where evidence > this (also the hard cut)
    float       weightSpan   = 0.3f;    // DSLAM_WEIGHT_SPAN: region motion = (outliers in - out) / span, clipped to 0..1
    int         weightRegionPts = 10;   // DSLAM_WEIGHT_REGION_PTS: matched points needed in the region to measure it
    float       weightRegionKeep = 0.7f; // DSLAM_WEIGHT_REGION_KEEP: region motion running average (frame to frame)
    int         weightRegionSrc  = 0;    // DSLAM_WEIGHT_REGION_SRC: region motion used in the evidence: 0 running
                                         // outlier-share value, 1 the geometric switch (z-test) state (1 on, 0 off)
    int         weightCap    = 0;       // DSLAM_WEIGHT_CAP: soft keyframe cap, at most one keyframe per this many frames
                                        //   while the weights see motion (0 = off). Replaces the switch's cap.
    float       weightCapOn  = 0.3f;    // DSLAM_WEIGHT_CAP_ON: region motion at which the cap turns on
    int         weightCapHold = 30;     // DSLAM_WEIGHT_CAP_HOLD: frames the cap stays on after the last such frame
    bool WeightOn(int bit) const { return weightMode != 0 && (weightUse & bit); }

    // ---- Stage 2, step 0: a second detector for movable objects (YOLOE, e.g. "box"), beside the person detector ----
    int         objMode   = 0;          // DSLAM_OBJ: 0 off, 1 hard: keypoints in an object mask are not used for the
                                        //   pose (marked outliers) and never become map points (feasibility check)
    std::string objModel;               // DSLAM_OBJ_MODEL: ONNX of the object detector
    std::string objTrt;                 // DSLAM_OBJ_TRT: its TensorRT engine
    float       objConf   = 0.4f;       // DSLAM_OBJ_CONF: its score threshold
    int         objEvery  = 1;          // DSLAM_OBJ_EVERY: run it every N frames; the last mask is kept in between
    int         objDilate = 0;          // DSLAM_OBJ_DILATE: grow the object mask by this many pixels
    int         objInitMin = 0;         // DSLAM_OBJ_INIT_MIN: start a map (first or after a reset) only when at
                                        //   least this many keypoints with depth lie outside object masks (0 = off)
    float       objBlock   = 0.0f;      // DSLAM_OBJ_BLOCK: a frame is "blocked" when this share of its keypoints is
                                        //   on objects (0 = off). While lost, the 3 s before a new map is started
                                        //   count from the last blocked frame, so the old map can be found again
    float       objWaitMax = 0.0f;      // DSLAM_OBJ_WAIT_MAX: while lost, wait for the old map at most this many
                                        //   seconds in total, blocked or not (0 = no limit)
    int         objContinue = 0;        // DSLAM_OBJ_CONTINUE: 1 = a map started after tracking was lost begins at
                                        //   the last tracked camera pose, not at the origin, so the trajectory
                                        //   continues in the same coordinates (error = motion during the gap)
    int         objStaticGap = 1;       // DSLAM_OBJ_STATIC_GAP: compare with the frame this many frames back
                                        //   (1 = last frame; a carried box moves only 1-2 cm per frame at 30 Hz,
                                        //   below depth noise, so a longer gap is needed to see slow motion)
    int         objStatic  = 0;         // DSLAM_OBJ_STATIC: 1 = persistence belief for the object region: an
                                        //   object whose points stay where the room's motion puts them for
                                        //   ~0.5 s counts as static, and its points are used again (pose, map,
                                        //   not "blocked"); any motion makes it dynamic again at once
    int         depthTrigGap = 10;      // DSLAM_DEPTH_TRIG_GAP: frames back (1/3 s at 30 Hz)
    float       depthTrigArea = 3.0f;   // DSLAM_DEPTH_TRIG_AREA: largest region, % of valid pixels
    float       depthTrigFocus = 0.5f;  // DSLAM_DEPTH_TRIG_FOCUS: largest region / all disagreeing pixels
    int         depthTrigPersist = 10;  // DSLAM_DEPTH_TRIG_PERSIST: hits in a row before the switch turns on
    int         depthTrigScale = 4;     // DSLAM_DEPTH_TRIG_SCALE: pixel subsampling (4 -> 160x120)
    int         depthTrigWin = 4;       // DSLAM_DEPTH_TRIG_WIN: search radius in the old depth image [px]
    float       depthTrigK = 3.0f;      // DSLAM_DEPTH_TRIG_K: noise multiplier
    float       depthTrigPose = 0.02f;  // DSLAM_DEPTH_TRIG_POSE: allowance for pose error [m]
    int         depthTrigDilate = 8;    // DSLAM_DEPTH_TRIG_DILATE: grow the region by this many pixels when
                                        // marking keypoints (edges of the moving object)
    int         mapDepthKeepUnknown = 0; // DSLAM_MAP_DEPTH_KEEP_UNKNOWN: no evidence (outside the old image,
                                       // no depth there, no old frame yet): 0 = keep out (band decides), 1 = allow

    bool UseYOLO()     const { return mode == YOLO || mode == PROPOSED; }
    bool UseGeometry() const { return mode == GEO  || mode == PROPOSED; }
    bool UseWeighting()const { return mode != BASELINE; }
    bool NeedYOLO()    const { return !yoloOff && (UseYOLO() || mapFilter || kfSemantic || kfSwitch || diag || weightMode); }

    const char* GateName() const
    {
        return gate == GATE_RAW ? "raw" : gate == GATE_LATE ? "late" : "weighted";
    }
    const char* LabelsName() const
    {
        return labels == LABELS_RAW ? "raw" : labels == LABELS_NONE ? "none" : "opt";
    }
    const char* KernelName() const
    {
        return kernel == KERNEL_CAUCHY ? "cauchy" : kernel == KERNEL_WELSCH ? "welsch" : "huber";
    }

    const char* ModeName() const
    {
        switch(mode)
        {
            case BASELINE: return "baseline";
            case GEO:      return "geo";
            case YOLO:     return "yolo";
            default:       return "proposed";
        }
    }

    static const DynamicConfig& Get()
    {
        static DynamicConfig cfg = Load();
        return cfg;
    }

private:
    static DynamicConfig Load()
    {
        DynamicConfig c;
        if(const char* s = std::getenv("DSLAM_MODE"))
        {
            std::string m(s);
            if(m == "baseline")      c.mode = BASELINE;
            else if(m == "geo")      c.mode = GEO;
            else if(m == "yolo")     c.mode = YOLO;
            else if(m == "proposed") c.mode = PROPOSED;
            else std::cerr << "[DynamicConfig] Unknown DSLAM_MODE '" << m
                           << "', using 'proposed'" << std::endl;
        }
        if(const char* s = std::getenv("DSLAM_SIGMA"))      c.sigma     = std::stof(s);
        if(const char* s = std::getenv("DSLAM_MIN_SEM"))    c.minSem    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_YOLO_CONF"))  c.yoloConf  = std::stof(s);
        if(const char* s = std::getenv("DSLAM_YOLO_SEG_MASK")) c.yoloSegMask = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_YOLO_NMS_IOU"))  c.yoloNmsIou  = std::stof(s);
        if(const char* s = std::getenv("DSLAM_YOLO_SEG_DILATE")) c.yoloSegDilate = std::max(0, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_YOLO_SEG_BOX_SCALE")) c.yoloSegBoxScale = std::stof(s);
        if(const char* s = std::getenv("DSLAM_YOLO_MODEL")) c.yoloModel = s;
        if(const char* s = std::getenv("DSLAM_SECOND_OPT")) c.secondOpt = std::atoi(s) != 0;
        if(const char* s = std::getenv("DSLAM_VERBOSE"))    c.verbose   = std::atoi(s) != 0;
        if(const char* s = std::getenv("DSLAM_YOLO_GPU"))   c.yoloGpu   = std::atoi(s) != 0;
        if(const char* s = std::getenv("DSLAM_YOLO_FP16"))  c.yoloFp16  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_YOLO_TRT"))   c.yoloTrt   = s;
        if(const char* s = std::getenv("DSLAM_YOLO_LETTERBOX")) c.yoloLetterbox = std::atoi(s) != 0;
        if(const char* s = std::getenv("DSLAM_YOLO_PARALLEL"))  c.yoloParallel  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_CHI2_GATE"))
        {
            std::string g(s);
            if(g == "raw")           c.gate = GATE_RAW;
            else if(g == "late")     c.gate = GATE_LATE;
            else if(g == "weighted") c.gate = GATE_WEIGHTED;
            else std::cerr << "[DynamicConfig] Unknown DSLAM_CHI2_GATE '" << g
                           << "', using 'weighted'" << std::endl;
        }
        if(const char* s = std::getenv("DSLAM_LABELS"))
        {
            std::string l(s);
            if(l == "raw")           c.labels = LABELS_RAW;
            else if(l == "none")     c.labels = LABELS_NONE;
            else if(l == "opt")      c.labels = LABELS_OPT;
            else std::cerr << "[DynamicConfig] Unknown DSLAM_LABELS '" << l
                           << "', using 'opt'" << std::endl;
        }
        if(const char* s = std::getenv("DSLAM_IGNORE"))
        {
            const std::string v = "," + std::string(s) + ",";
            c.ignE1 = v.find(",E1,") != std::string::npos;
            c.ignE2 = v.find(",E2,") != std::string::npos;
            c.ignE3 = v.find(",E3,") != std::string::npos;
            c.ignE4 = v.find(",E4,") != std::string::npos;
            const bool e5 = v.find(",E5,") != std::string::npos;
            c.ignE5a = e5 || v.find(",E5a,") != std::string::npos;
            c.ignE5b = e5 || v.find(",E5b,") != std::string::npos;
            c.ignE6 = v.find(",E6,") != std::string::npos;
        }
        if(const char* s = std::getenv("DSLAM_KF_SEMANTIC")) c.kfSemantic = std::atoi(s) != 0;
        if(const char* s = std::getenv("DSLAM_KF_SWITCH"))      c.kfSwitch     = std::atoi(s) != 0;
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_MIN"))  c.kfSwitchMin  = std::stof(s);
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_HOLD")) c.kfSwitchHold = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_PERSIST")) c.kfSwitchPersist = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_GEO"))     c.kfSwitchGeo     = std::stof(s);
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_GEO_REL")) c.kfSwitchGeoRel  = std::stof(s);
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_GEO_PTS")) c.kfSwitchGeoPts  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_GEO_Z"))   c.kfSwitchGeoZ    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_GEO_KEEP")) c.kfSwitchGeoKeep = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_KF_SWITCH_GEO_MINCONF")) c.kfSwitchGeoMinConf = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_KF_MIN_GAP"))     c.kfMinGap     = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_KF_CAP_BYPASS"))  c.kfCapBypass  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_DIAG"))           c.diag         = std::atoi(s) != 0;
        if(const char* s = std::getenv("DSLAM_DIAG_FILE"))      c.diagFile     = s;
        if(const char* s = std::getenv("DSLAM_KERNEL"))
        {
            std::string k(s);
            if(k == "cauchy")        c.kernel = KERNEL_CAUCHY;
            else if(k == "welsch")   c.kernel = KERNEL_WELSCH;
            else if(k == "huber")    c.kernel = KERNEL_HUBER;
            else std::cerr << "[DynamicConfig] Unknown DSLAM_KERNEL '" << k
                           << "', using 'huber'" << std::endl;
        }
        if(const char* s = std::getenv("DSLAM_MAP_FILTER")) c.mapFilter = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_MAP_FILTER_DEPTH")) c.mapFilterDepth = std::stof(s);
        if(const char* s = std::getenv("DSLAM_MAP_FILTER_SITES")) c.mapFilterSites = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_MAP_FILTER_INIT")) c.mapFilterInit = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_MAP_DEPTH_TEST")) c.mapDepthTest = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG"))         c.depthTrig        = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_TRACK"))   c.depthTrigTrack   = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_NO_LOOP"))            c.noLoop           = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_YOLO_OFF"))           c.yoloOff          = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT"))             c.weightMode       = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_USE"))         c.weightUse        = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_ALPHA"))       c.weightAlpha      = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_ALPHA_DOWN"))  c.weightAlphaDown  = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_ALPHA_UP"))    c.weightAlphaUp    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_OUTSIDE"))     c.weightOutside    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_DET_FULL"))    c.weightDetFull    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_MIN"))         c.weightMin        = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_NEW_THR"))     c.weightNewThr     = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_SPAN"))        c.weightSpan       = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_REGION_PTS"))  c.weightRegionPts  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_REGION_KEEP")) c.weightRegionKeep = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_REGION_SRC"))  c.weightRegionSrc  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_OBJ"))         c.objMode   = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_OBJ_MODEL"))   c.objModel  = s;
        if(const char* s = std::getenv("DSLAM_OBJ_TRT"))     c.objTrt    = s;
        if(const char* s = std::getenv("DSLAM_OBJ_CONF"))    c.objConf   = std::stof(s);
        if(const char* s = std::getenv("DSLAM_OBJ_EVERY"))   c.objEvery  = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_OBJ_DILATE"))  c.objDilate = std::max(0, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_OBJ_INIT_MIN")) c.objInitMin = std::max(0, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_OBJ_BLOCK"))    c.objBlock   = std::stof(s);
        if(const char* s = std::getenv("DSLAM_OBJ_STATIC"))   c.objStatic  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_OBJ_STATIC_GAP")) c.objStaticGap = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_OBJ_WAIT_MAX"))   c.objWaitMax   = std::stof(s);
        if(const char* s = std::getenv("DSLAM_OBJ_CONTINUE"))   c.objContinue  = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_CAP"))         c.weightCap        = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_CAP_ON"))      c.weightCapOn      = std::stof(s);
        if(const char* s = std::getenv("DSLAM_WEIGHT_CAP_HOLD"))    c.weightCapHold    = std::atoi(s);
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_GAP"))     c.depthTrigGap     = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_AREA"))    c.depthTrigArea    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_FOCUS"))   c.depthTrigFocus   = std::stof(s);
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_PERSIST")) c.depthTrigPersist = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_SCALE"))   c.depthTrigScale   = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_WIN"))     c.depthTrigWin     = std::max(0, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_K"))       c.depthTrigK       = std::stof(s);
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_POSE"))    c.depthTrigPose    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_DEPTH_TRIG_DILATE"))  c.depthTrigDilate  = std::max(0, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_MAP_DEPTH_GAP"))  c.mapDepthGap  = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_MAP_DEPTH_K"))    c.mapDepthK    = std::stof(s);
        if(const char* s = std::getenv("DSLAM_MAP_DEPTH_VIEWS")) c.mapDepthViews = std::max(1, std::atoi(s));
        if(const char* s = std::getenv("DSLAM_MAP_DEPTH_POSE")) c.mapDepthPose = std::stof(s);
        if(const char* s = std::getenv("DSLAM_MAP_DEPTH_KEEP_UNKNOWN")) c.mapDepthKeepUnknown = std::atoi(s);

        std::cout << "[DynamicConfig] mode=" << c.ModeName()
                  << " sigma=" << c.sigma
                  << " min_sem=" << c.minSem
                  << " yolo_conf=" << c.yoloConf << " yolo_seg_mask=" << c.yoloSegMask << " yolo_nms_iou=" << c.yoloNmsIou << " yolo_seg_dilate=" << c.yoloSegDilate << " yolo_seg_box_scale=" << c.yoloSegBoxScale
                  << " second_opt=" << c.secondOpt
                  << " verbose=" << c.verbose
                  << " yolo_gpu=" << c.yoloGpu << " yolo_fp16=" << c.yoloFp16
                  << " yolo_trt=" << (c.yoloTrt.empty() ? "-" : c.yoloTrt)
                  << " yolo_letterbox=" << c.yoloLetterbox << " yolo_parallel=" << c.yoloParallel
                  << " chi2_gate=" << c.GateName()
                  << " kernel=" << c.KernelName()
                  << " labels=" << c.LabelsName()
                  << " ignore=" << (c.ignE1?"E1":"") << (c.ignE2?"E2":"") << (c.ignE3?"E3":"")
                  << (c.ignE4?"E4":"") << (c.ignE5a?"E5a":"") << (c.ignE5b?"E5b":"") << (c.ignE6?"E6":"")
                  << " kf_semantic=" << c.kfSemantic
                  << " kf_switch=" << c.kfSwitch << "(" << c.kfSwitchMin << "," << c.kfSwitchHold
                  << ",persist=" << c.kfSwitchPersist << ",geo=" << c.kfSwitchGeo << ",geo_rel=" << c.kfSwitchGeoRel
                  << ",geo_pts=" << c.kfSwitchGeoPts << ",geo_z=" << c.kfSwitchGeoZ << ",geo_keep=" << c.kfSwitchGeoKeep << ",geo_minconf=" << c.kfSwitchGeoMinConf << ")"
                  << " kf_min_gap=" << c.kfMinGap << " kf_cap_bypass=" << c.kfCapBypass
                  << " diag=" << c.diag
                  << " map_filter=" << c.mapFilter << "(depth " << c.mapFilterDepth << ", sites " << c.mapFilterSites << ", init " << c.mapFilterInit << ")"
                  << " map_depth_test=" << c.mapDepthTest << "(gap " << c.mapDepthGap << ", views " << c.mapDepthViews << ", k " << c.mapDepthK
                  << ", pose " << c.mapDepthPose << ", keep_unknown " << c.mapDepthKeepUnknown << ")"
                  << " no_loop=" << c.noLoop << " yolo_off=" << c.yoloOff << " depth_trig=" << c.depthTrig << "(gap " << c.depthTrigGap << ", area " << c.depthTrigArea
                  << "%, focus " << c.depthTrigFocus << ", persist " << c.depthTrigPersist << ", scale "
                  << c.depthTrigScale << ", win " << c.depthTrigWin << ", k " << c.depthTrigK << ", pose "
                  << c.depthTrigPose << ", dilate " << c.depthTrigDilate << ", track " << c.depthTrigTrack << ")"
                  << " weight=" << c.weightMode << "(use " << c.weightUse << ", alpha " << c.weightAlpha << " (down " << c.weightAlphaDown << ", up "
                  << c.weightAlphaUp << "), outside "
                  << c.weightOutside << ", det_full " << c.weightDetFull << ", min " << c.weightMin << ", new_thr " << c.weightNewThr << ", span "
                  << c.weightSpan << ", region_pts " << c.weightRegionPts << ", region_keep " << c.weightRegionKeep << ", region_src " << c.weightRegionSrc
                  << ", cap " << c.weightCap << ", cap_on " << c.weightCapOn << ", cap_hold " << c.weightCapHold << ")"
                  << " obj=" << c.objMode << "(model " << (c.objModel.empty() ? "-" : c.objModel) << ", trt "
                  << (c.objTrt.empty() ? "-" : c.objTrt) << ", conf " << c.objConf << ", every " << c.objEvery
                  << ", dilate " << c.objDilate << ", init_min " << c.objInitMin << ", block " << c.objBlock << ", static " << c.objStatic << ", gap " << c.objStaticGap << ", wait_max " << c.objWaitMax
                  << ", continue " << c.objContinue << ")"
                  << std::endl;
        return c;
    }
};

} // namespace ORB_SLAM3
