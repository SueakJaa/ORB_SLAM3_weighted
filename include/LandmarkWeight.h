#pragma once
// Stage 1: soft per-landmark weights.
//
// Every map point carries one number w in [0, 1]: how much the system trusts it to be static (1 = static).
// It is stored on the MapPoint (MapPoint::GetStaticWeight) and used, each part switchable (DSLAM_WEIGHT_USE),
// in pose optimisation, local bundle adjustment, the keyframe decision and the creation of new map points.
//
// Everything that turns evidence into w is in this file, so Stage 2 (per-landmark persistence beliefs) can
// replace Evidence() / Update() without touching the places that use w.
namespace ORB_SLAM3
{
namespace LandmarkWeight
{
    // Dynamic evidence d in [0, 1] of one observation of a point.
    //   inMask       the keypoint lies inside a detected, possibly moving object (YOLOE mask)
    //   det          the detector's score there (0..1)
    //   motion       the point's own motion evidence: 0 = fits the camera pose, 1 = at/above the outlier limit
    //                (pass 0 for a keypoint with no map point yet)
    //   regionMotion motion evidence of the detected region as a whole (outlier share inside vs outside)
    // Inside a mask: d = min(1, det / det_full) * max(motion, regionMotion)
    //                - a walking person's point is dynamic even when it happens to fit this frame; a seated,
    //                still person's points are not. A detection scoring det_full (0.5) or more is full evidence.
    // Outside:       d = outside * max(0, (motion - 0.5) / 0.5)
    //                - only clearly large errors count (ordinary static points always have some error), so strong
    //                motion alone (an unprompted moving box) lowers trust a little and the background keeps w = 1.
    float Evidence(bool inMask, float det, float motion, float regionMotion);

    // New weight from the old one and this observation's evidence.
    //   soft: running average  w <- w + a ((1 - d) - w), a = alpha, or alpha_down / alpha_up when set
    //         (lose trust fast, regain it slowly)
    //   hard: w <- 0 if d > new_thr, else 1   (the "hard removal" ablation)
    float Update(float w, float d);

    // Weight used inside the optimisers: never below the floor (weight_min), in both modes, so every map point
    // keeps some information in bundle adjustment; hard mode uses 1 or the floor.
    float Effective(float w);

    // Weight a new map point starts with, from the evidence at its keypoint(s).
    float Initial(float d);
}
}
