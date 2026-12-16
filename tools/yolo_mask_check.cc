// yolo_mask_check: run the SLAM system's own YOLO detector (YOLOdetector, same code path as in tracking) on a few
// frames and save each frame with the dynamic mask drawn in red and the map-filter boxes in yellow.
// Use it to check a new model (e.g. YOLOE-seg) against Ultralytics' own pictures before running SLAM.
//
//   DSLAM_YOLO_MODEL=~/yoloe_models/yoloe-11s-seg.onnx ./tools/yolo_mask_check out_dir frame1.png frame2.png ...
//   (add DSLAM_YOLO_TRT=<engine> to check the TensorRT path; DSLAM_YOLO_SEG_MASK=0 for boxes instead of masks)
#include "YOLOdetector.h"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    if(argc < 3) { std::cerr << "usage: yolo_mask_check out_dir frame.png [frame.png ...]\n"; return 1; }
    const std::string outDir = argv[1];
    YOLOdetector det;
    for(int i = 2; i < argc; i++)
    {
        const std::string path = argv[i];
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
        if(img.empty()) { std::cerr << "cannot read " << path << "\n"; continue; }
        const cv::Mat mask = det.Infer(img);   // 255 static, 0 dynamic
        cv::Mat vis = img.clone();
        cv::Mat red(img.size(), CV_8UC3, cv::Scalar(0, 0, 255));
        cv::Mat blended;
        cv::addWeighted(img, 0.5, red, 0.5, 0, blended);
        blended.copyTo(vis, mask == 0);
        for(const cv::Rect& r : det.mvLastBoxes) cv::rectangle(vis, r, cv::Scalar(0, 255, 255), 2);
        const double dynShare = 100.0 * cv::countNonZero(mask == 0) / mask.total();
        const std::string name = path.substr(path.find_last_of('/') + 1);
        cv::imwrite(outDir + "/" + name, vis);
        cv::imwrite(outDir + "/mask_" + name.substr(0, name.find_last_of('.')) + ".png", mask);   // 0 = dynamic
        std::cout << name << ": " << det.mnLastDetections << " object(s), " << cv::format("%.1f", dynShare)
                  << " % of pixels dynamic, network " << cv::format("%.1f", det.mfFwdMs) << " ms, decode+mask "
                  << cv::format("%.1f", det.mfPostMs) << " ms\n";
    }
    return 0;
}
