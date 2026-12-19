#include "YOLOdetector.h"
#include "DynamicConfig.h"
#include <iostream>
#include <cmath>
#include <opencv2/core/cuda.hpp>
#include <chrono>
#include <algorithm>

YOLOdetector::YOLOdetector()
    : YOLOdetector(ORB_SLAM3::DynamicConfig::Get().yoloModel, ORB_SLAM3::DynamicConfig::Get().yoloTrt,
                   ORB_SLAM3::DynamicConfig::Get().yoloConf)
{
}

YOLOdetector::YOLOdetector(const std::string& modelPath, const std::string& trtPath, float conf)
    : mTrtPath(trtPath), mfConf(conf)
{
    if(!LoadModel(modelPath))
    {
        std::cerr << "FATAL: YOLO model not loaded! (" << modelPath << ")" << std::endl;
    }
}

bool YOLOdetector::LoadModel(const std::string &modelPath)
{
    net = cv::dnn::readNetFromONNX(modelPath);

    if (net.empty())
    {
        std::cerr << "❌ Failed to load YOLO model!" << std::endl;
        return false;
    }

    std::cout << "YOLO model loaded: " << modelPath << std::endl;

    // ===== Backend selection =====
    // CUDA is used only if requested AND OpenCV's DNN module has a CUDA backend AND a GPU is visible.
    // getCudaEnabledDeviceCount() > 0 alone is not enough: OpenCV can be built with CUDA core modules but a DNN
    // module without the CUDA backend (no cuDNN); then setPreferableBackend(CUDA) only prints a warning and the
    // network silently runs on the CPU. So the DNN module's own list of CUDA targets is checked.
    // FP32 target by default (detections match the CPU version); DSLAM_YOLO_FP16=1 uses half precision.
    bool useGpu = false;
    std::vector<cv::dnn::Target> cudaTargets;
    try { cudaTargets = cv::dnn::getAvailableTargets(cv::dnn::DNN_BACKEND_CUDA); } catch(...) {}
    auto hasTarget = [&](cv::dnn::Target t) { return std::find(cudaTargets.begin(), cudaTargets.end(), t) != cudaTargets.end(); };
    std::cout << "[YOLO] DNN CUDA targets available:";
    if(cudaTargets.empty()) std::cout << " none (DNN module built without the CUDA backend)";
    for(cv::dnn::Target t : cudaTargets)
        std::cout << (t == cv::dnn::DNN_TARGET_CUDA ? " CUDA" : t == cv::dnn::DNN_TARGET_CUDA_FP16 ? " CUDA_FP16" : " other");
    std::cout << std::endl;
    if(ORB_SLAM3::DynamicConfig::Get().yoloGpu)
    {
        int nDev = 0;
        try { nDev = cv::cuda::getCudaEnabledDeviceCount(); } catch(...) { nDev = 0; }
        const bool fp16 = ORB_SLAM3::DynamicConfig::Get().yoloFp16 && hasTarget(cv::dnn::DNN_TARGET_CUDA_FP16);
        if(nDev > 0 && (hasTarget(cv::dnn::DNN_TARGET_CUDA) || fp16))
        {
            net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
            net.setPreferableTarget(fp16 ? cv::dnn::DNN_TARGET_CUDA_FP16 : cv::dnn::DNN_TARGET_CUDA);
            useGpu = true;
            mbFp16 = fp16;
        }
        else
        {
            std::cout << "[YOLO] CUDA requested but not usable (devices " << nDev << ", DNN CUDA targets "
                      << cudaTargets.size() << ") -> CPU" << std::endl;
        }
    }
    if(!useGpu)
    {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
    mbGpu = useGpu;
    // TensorRT (optional): only the network runs there; pre- and post-processing are the same code as below
    const std::string trtPath = mTrtPath;
    if(!trtPath.empty())
    {
        mbTrt = mTrt.Load(trtPath);
        std::cout << "[YOLO] TensorRT engine " << trtPath << (mbTrt ? " loaded" : " NOT usable -> OpenCV DNN") << std::endl;
    }
    std::cout << "[YOLO] backend = " << (mbTrt ? "TensorRT" : useGpu ? (mbFp16 ? "CUDA FP16 (GPU)" : "CUDA (GPU)") : "OpenCV (CPU)")
              << ", cv::getNumThreads()=" << cv::getNumThreads() << std::endl;

    // Warm-up: the first forward pass initialises CUDA/cuDNN (can take ~1 s);
    // do it here so it is not counted in the per-frame timing.
    cv::Mat dummy(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat blob;
    cv::dnn::blobFromImage(dummy, blob, 1/255.0, cv::Size(640, 640), cv::Scalar(), true, false);
    // fast pre-processing check: same blob as letterbox + blobFromImage?
    {
        cv::Mat img(480, 640, CV_8UC3);
        cv::randu(img, 0, 256);
        cv::Mat ref(640, 640, CV_8UC3, cv::Scalar(114, 114, 114, 0));
        img.copyTo(ref(cv::Rect(0, 80, 640, 480)));
        cv::Mat refBlob;
        cv::dnn::blobFromImage(ref, refBlob, 1/255.0, cv::Size(640, 640), cv::Scalar(), true, false);
        const bool ok = FastBlob(img, 0, 80);
        const double diff = ok ? cv::norm(refBlob.reshape(1, 1), mBlob.reshape(1, 1), cv::NORM_INF) : -1.0;
        std::cout << "[YOLO] fast pre-processing check: max |difference| = " << diff
                  << (diff == 0.0 ? " (identical)" : " (NOT identical -> standard path used)") << std::endl;
        mbFastBlobOk = (diff == 0.0);
        mBlob.release();
    }

    // TensorRT first: when its engine works, OpenCV DNN is not run at all (YOLO11/YOLOE-seg graphs fail in
    // OpenCV 4.8's layer fusion, and an unused OpenCV CUDA network would only take GPU memory).
    if(mbTrt)
    {
        std::vector<cv::Mat> warm;
        for(int i = 0; i < 10; i++)
            if(!mTrt.InferAll(blob, warm)) { mbTrt = false; std::cout << "[YOLO] TensorRT warm-up failed -> OpenCV DNN" << std::endl; break; }
    }
    if(mbTrt)
    {
        mbCvOk = false;
        std::cout << "[YOLO] network runs in TensorRT only (OpenCV DNN not initialised)" << std::endl;
        return true;
    }

    // OpenCV DNN. Request only the decoded output [1, N, 85] when the model has one: the three raw heads are not
    // used then, and copying them back from the GPU costs ~1.5 ms per frame (tools/yolo_bench, 25 Nov).
    // If layer fusion fails (seen with YOLO11/YOLOE-seg on OpenCV 4.8), try once more without fusion.
    auto tryOpenCv = [&]() {
        mvOutNames = net.getUnconnectedOutLayersNames();
        net.setInput(blob);
        std::vector<cv::Mat> first;
        net.forward(first, mvOutNames);
        for(size_t i = 0; i < first.size() && i < mvOutNames.size(); i++)
            if(first[i].dims == 3 && first[i].size[2] == 85)
            {
                mvOutNames = {mvOutNames[i]};
                break;
            }
        for(int i = 0; i < 5; i++)   // several passes: CUDA/cuDNN initialisation and kernel selection
        {
            net.setInput(blob);
            std::vector<cv::Mat> warm;
            net.forward(warm, mvOutNames);
        }
    };
    try { tryOpenCv(); mbCvOk = true; }
    catch(const cv::Exception& e)
    {
        std::cout << "[YOLO] OpenCV DNN failed (" << e.err << "); retrying without layer fusion" << std::endl;
        try { net.enableFusion(false); tryOpenCv(); mbCvOk = true; }
        catch(const cv::Exception& e2)
        {
            std::cerr << "[YOLO] OpenCV DNN cannot run this model (" << e2.err << ") and no TensorRT engine is"
                         " loaded: set DSLAM_YOLO_TRT (scripts/trt/README.md)" << std::endl;
            return false;
        }
    }

    return true;
}

cv::Mat YOLOdetector::Infer(const cv::Mat &image)
{
    if(net.empty())
    {
        std::cerr << "[YOLO] Model not loaded, returning safe mask" << std::endl;
        return cv::Mat(image.rows, image.cols, CV_8UC1, cv::Scalar(255));
    }

    const bool verbose = ORB_SLAM3::DynamicConfig::Get().verbose;
    if(verbose) std::cout << "[YOLO] Infer called" << std::endl;

    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<float, std::milli>(b - a).count(); };
    const clk::time_point tPre0 = clk::now();

    // ===== Preprocess =====
    // Letterbox (YOLOv5 standard): resize keeping the aspect ratio, pad to 640x640 with grey 114.
    // Stretching 640x480 to 640x640 instead distorts people so much that YOLOv5n's scores drop
    // below the 0.4 threshold (checked: best person score 0.33 stretched vs 0.71 letterboxed).
    const bool letterbox = ORB_SLAM3::DynamicConfig::Get().yoloLetterbox;
    float scale = 1.0f, padX = 0.0f, padY = 0.0f;
    cv::Mat input = image;
    if(letterbox)
    {
        scale = std::min(640.0f / image.cols, 640.0f / image.rows);
        const int nw = static_cast<int>(std::round(image.cols * scale));
        const int nh = static_cast<int>(std::round(image.rows * scale));
        const int px = (640 - nw) / 2;
        const int py = (640 - nh) / 2;
        padX = static_cast<float>(px);
        padY = static_cast<float>(py);
        if(mbFastBlobOk && nw == image.cols && nh == image.rows && image.type() == CV_8UC3 && FastBlob(image, px, py))
        {
            input = cv::Mat();   // blob already in mBlob
        }
        else
        {
            cv::Mat resized;
            if(nw != image.cols || nh != image.rows)
                cv::resize(image, resized, cv::Size(nw, nh));
            else
                resized = image;
            input = cv::Mat(640, 640, image.type(), cv::Scalar(114, 114, 114, 0));
            resized.copyTo(input(cv::Rect(px, py, nw, nh)));
        }
    }

    cv::Mat blob;
    if(input.empty())
        blob = mBlob;
    else
        cv::dnn::blobFromImage(input, blob, 1/255.0, cv::Size(640, 640), cv::Scalar(), true, false);
    cv::Mat confMap(image.rows, image.cols, CV_32F, cv::Scalar(0));

    // Read ALL network outputs. Two YOLOv5 export styles exist:
    //  (a) decoded:  one output [1, N, 85] with boxes in pixels and sigmoid scores (current yolov5 export)
    //  (b) raw heads: three outputs [1, 3, ny, nx, 85] with logits (older export, e.g. yolov5 v5.0);
    //      net.forward() alone returns only one of them. They are decoded here exactly like
    //      YOLOv5's Detect layer (checked against an official decoded export: max diff 2e-4).
    std::vector<cv::Mat> outs;
    const clk::time_point tFwd0 = clk::now();
    bool trtDone = false;
    if(mbTrt)
    {
        if(blob.isContinuous() && mTrt.InferAll(blob, outs)) trtDone = true;
    }
    if(!trtDone)
    {
        if(!mbCvOk)   // TensorRT failed on this frame and OpenCV was never initialised: no detections
        {
            mConfidenceMap = confMap;
            mnLastDetections = 0;
            mvLastBoxes.clear();
            return cv::Mat(image.rows, image.cols, CV_8UC1, cv::Scalar(255));
        }
        net.setInput(blob);
        net.forward(outs, mvOutNames);
    }
    const clk::time_point tFwd1 = clk::now();
    mfPreMs = ms(tPre0, tFwd0);
    mfFwdMs = ms(tFwd0, tFwd1);

    // YOLO11-seg / YOLOE-seg models (Stage 1): [1, 4+nc+32, N] + [1, 32, ph, pw]
    {
        const cv::Mat* pred = nullptr;
        const cv::Mat* protos = nullptr;
        for(const cv::Mat& o : outs)
        {
            if(o.dims == 3 && o.size[1] >= 4 + 1 + 32 && o.size[2] > o.size[1]) pred = &o;   // YOLO11/YOLOE-11: [1, 4+nc+32, 8400]
            if(o.dims == 3 && o.size[2] == 6 + 32 && o.size[1] > o.size[2]) pred = &o;      // YOLO26/YOLOE-26 end-to-end: [1, 300, 6+32]
            if(o.dims == 4 && o.size[1] == 32) protos = &o;
        }
        if(pred && protos)
        {
            static bool reportedSeg = false;
            if(!reportedSeg)
            {
                const bool e2e = pred->size[2] == 38 && pred->size[1] > pred->size[2];
                std::cout << "[YOLO] outputs: [" << pred->size << "] [" << protos->size << "] -> segmentation model, "
                          << (e2e ? std::string("end-to-end (boxes already de-duplicated in the network)")
                                  : std::to_string(pred->size[1] - 36) + " classes") << ", all classes treated as possibly dynamic, "
                          << (ORB_SLAM3::DynamicConfig::Get().yoloSegMask ? "instance masks" : "shrunk boxes") << std::endl;
                reportedSeg = true;
            }
            cv::Mat m = DecodeSeg(*pred, *protos, image, letterbox, scale, padX, padY, confMap);
            mConfidenceMap = confMap;
            mfPostMs = ms(tFwd1, clk::now());
            return m;
        }
    }

    std::vector<float> dets;           // decoded rows of 85 floats: cx, cy, w, h, obj, 80 class scores
    bool haveDecoded = false;
    for(const cv::Mat& o : outs)
    {
        if(o.dims == 3 && o.size[2] == 85)
        {
            const float* p = o.ptr<float>();
            dets.assign(p, p + static_cast<size_t>(o.size[1]) * 85);
            haveDecoded = true;
            break;
        }
    }
    if(!haveDecoded)
    {
        static const float ANCHORS[3][6] = {{10,13, 16,30, 33,23},       // stride 8
                                            {30,61, 62,45, 59,119},      // stride 16
                                            {116,90, 156,198, 373,326}}; // stride 32
        auto sigm = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        for(const cv::Mat& o : outs)
        {
            if(o.dims != 5 || o.size[1] != 3 || o.size[4] != 85) continue;
            const int ny = o.size[2], nx = o.size[3];
            const int stride = 640 / nx;
            const int si = stride == 8 ? 0 : stride == 16 ? 1 : stride == 32 ? 2 : -1;
            if(si < 0) continue;
            const float* p = o.ptr<float>();
            for(int a = 0; a < 3; a++)
                for(int gy = 0; gy < ny; gy++)
                    for(int gx = 0; gx < nx; gx++)
                    {
                        const float* q = p + ((static_cast<size_t>(a) * ny + gy) * nx + gx) * 85;
                        const size_t base = dets.size();
                        dets.resize(base + 85);
                        float* d = &dets[base];
                        for(int k = 0; k < 85; k++) d[k] = sigm(q[k]);
                        d[0] = (d[0] * 2.0f - 0.5f + gx) * stride;
                        d[1] = (d[1] * 2.0f - 0.5f + gy) * stride;
                        d[2] = (d[2] * 2.0f) * (d[2] * 2.0f) * ANCHORS[si][2 * a];
                        d[3] = (d[3] * 2.0f) * (d[3] * 2.0f) * ANCHORS[si][2 * a + 1];
                    }
        }
    }

    static bool reported = false;
    if(!reported)
    {
        std::cout << "[YOLO] outputs:";
        for(const cv::Mat& o : outs) std::cout << " [" << o.size << "]";
        std::cout << " -> " << (haveDecoded ? "decoded output used" : "raw heads decoded in code")
                  << ", " << dets.size() / 85 << " candidate boxes" << std::endl;
        reported = true;
    }

    if(dets.empty())
    {
        static bool warned = false;
        if(!warned)
        {
            std::cerr << "[YOLO] No usable output (expected [1, N, 85] or three [1, 3, ny, nx, 85] heads)."
                         " No detections will be used." << std::endl;
            warned = true;
        }
        mConfidenceMap = confMap.clone();
        mnLastDetections = 0;
        mvLastBoxes.clear();
        mfPostMs = ms(tFwd1, clk::now());
        return cv::Mat(image.rows, image.cols, CV_8UC1, cv::Scalar(255));
    }

    // ===== Create mask =====
    cv::Mat mask(image.rows, image.cols, CV_8UC1, cv::Scalar(255));

    const float* data = dets.data();

    const int num_detections = static_cast<int>(dets.size() / 85);
    const int num_classes = 80;
    mnLastDetections = 0;
    mvLastBoxes.clear();

    const float confThreshold = mfConf;
    const float shrink = 0.8f;  // boxes shrunk to 80% before building the confidence map

    for(int i = 0; i < num_detections; i++)
    {
        float obj_conf = data[4];

        if(obj_conf < confThreshold)
        {
            data += 85;
            continue;
        }

        float max_class_score = 0;
        int class_id = -1;

        for(int c = 0; c < num_classes; c++)
        {
            float score = data[5 + c];
            if(score > max_class_score)
            {
                max_class_score = score;
                class_id = c;
            }
        }

        float confidence = obj_conf * max_class_score;

        if(confidence < confThreshold)
        {
            data += 85;
            continue;
        }

        // dynamic classes
        if(class_id != 0 && class_id != 2 && class_id != 3 && class_id != 5 && class_id != 7)
        {
            data += 85;
            continue;
        }

        // ===== BOX =====
        float cx = data[0];
        float cy = data[1];
        float w  = data[2];
        float h  = data[3];

        int x, y, width, height;
        if(letterbox)
        {
            // undo padding and scale
            x = static_cast<int>((cx - w/2 - padX) / scale);
            y = static_cast<int>((cy - h/2 - padY) / scale);
            width  = static_cast<int>(w / scale);
            height = static_cast<int>(h / scale);
        }
        else
        {
            x = (cx - w/2) * image.cols / 640.0;
            y = (cy - h/2) * image.rows / 640.0;
            width  = w * image.cols / 640.0;
            height = h * image.rows / 640.0;
        }

        // clamp (keep the far edge, cut what is outside the image)
        int x2 = std::min(x + width,  image.cols);
        int y2 = std::min(y + height, image.rows);
        x = std::max(0, x);
        y = std::max(0, y);
        width  = x2 - x;
        height = y2 - y;
        if(width <= 0 || height <= 0)
        {
            data += 85;
            continue;
        }
        mnLastDetections++;

        // ===== SHRINK =====
        int new_w = width * shrink;
        int new_h = height * shrink;

        int new_x = x + (width - new_w)/2;
        int new_y = y + (height - new_h)/2;

        mvLastBoxes.push_back(cv::Rect(new_x, new_y, new_w, new_h));

        // ===== DRAW MASK =====
        cv::rectangle(mask, cv::Rect(new_x, new_y, new_w, new_h), 0, -1);

        // ===== UPDATE CONF MAP =====
        // per-pixel max over the (clipped) box: same result as the former per-pixel loop, done by OpenCV
        {
            const cv::Rect r = cv::Rect(new_x, new_y, new_w, new_h) & cv::Rect(0, 0, image.cols, image.rows);
            if(r.area() > 0)
            {
                cv::Mat roi = confMap(r);
                cv::max(roi, static_cast<double>(confidence), roi);
            }
        }

        // move pointer LAST
        data += 85;
    }

    mConfidenceMap = confMap;   // local Mat, no copy needed

    // optional smoothing
    cv::dilate(mask, mask, cv::Mat(), cv::Point(-1,-1), 1);
    mfPostMs = ms(tFwd1, clk::now());

    return mask;
}

// Letterbox + blobFromImage(1/255, swapRB) without the 640x640 copy, for frames that need no resize.
// The blob (1x3x640x640 float) is kept between frames and the grey padding (114) is written once. Per frame each
// image channel is mapped through a 256-entry table holding exactly what this OpenCV's blobFromImage produces for
// each 8-bit value (computed once from a 1x256 image). blobFromImage is a per-pixel function of the value when no
// resize happens, so the result is the same as the standard path on any OpenCV version (OpenCV 4.6 and 4.8 round
// value*(1/255) differently by 1 ulp, so recomputing the formula here would not be).
bool YOLOdetector::FastBlob(const cv::Mat& image, int px, int py)
{
    if(px != 0 || image.cols != 640 || image.rows + 2 * py > 640)
        return false;   // only the "pad top and bottom" case of 640-wide frames
    if(mLut.empty())
    {
        cv::Mat ramp(1, 256, CV_8UC3);
        for(int v = 0; v < 256; v++) ramp.at<cv::Vec3b>(0, v) = cv::Vec3b(v, v, v);
        cv::Mat rb;
        cv::dnn::blobFromImage(ramp, rb, 1/255.0, cv::Size(256, 1), cv::Scalar(), true, false);
        mLut = cv::Mat(1, 256, CV_32F, rb.ptr<float>(0, 0)).clone();
    }
    if(mBlob.empty() || mBlobImgSize != image.size() || mBlobPx != px || mBlobPy != py)
    {
        const int sz[4] = {1, 3, 640, 640};
        mBlob.create(4, sz, CV_32F);
        for(int c = 0; c < 3; c++)
            cv::Mat(640, 640, CV_32F, mBlob.ptr<float>(0, c)).setTo(mLut.at<float>(0, 114));
        mBlobImgSize = image.size();
        mBlobPx = px;
        mBlobPy = py;
    }
    cv::Mat ch[3];
    cv::split(image, ch);   // B, G, R
    for(int c = 0; c < 3; c++)   // blob channel order R, G, B (swapRB)
    {
        cv::Mat plane(640, 640, CV_32F, mBlob.ptr<float>(0, c));
        cv::Mat roi = plane(cv::Rect(0, py, image.cols, image.rows));
        cv::LUT(ch[2 - c], mLut, roi);   // writes into the blob (roi already has the right size and type)
        CV_Assert(roi.data == plane.ptr<uchar>(py));   // LUT did not reallocate
    }
    return true;
}


// ---------------------------------------------------------------------------------------------------------------
// YOLO11-seg / YOLOE-seg decoding (Stage 1, 16 Dec).
// pred   [1, C, N], C = 4 + nc + 32: rows 0-3 box (cx, cy, w, h in 640x640 network pixels), rows 4..4+nc-1 class
//        scores (sigmoid already applied in the exported graph), last 32 rows mask coefficients. N = 8400 at 640.
// protos [1, 32, ph, pw] (160x160 at 640): an object's mask = sigmoid(coefficients . protos), cut to its box.
// Every class in the exported list is treated as possibly dynamic (the list is chosen at export time).
cv::Mat YOLOdetector::DecodeSeg(const cv::Mat& pred, const cv::Mat& protos, const cv::Mat& image, bool letterbox,
                                float scale, float padX, float padY, cv::Mat& confMap)
{
    const ORB_SLAM3::DynamicConfig& cfg = ORB_SLAM3::DynamicConfig::Get();
    // Two layouts:
    //  (a) YOLO11/YOLOE-11: [1, C, N], C = 4 + nc + 32, column i = one candidate (cx, cy, w, h, scores, coeffs)
    //  (b) YOLO26/YOLOE-26 end-to-end: [1, K, 38], row k = one final detection (x1, y1, x2, y2, score, class,
    //      32 coeffs); the network already removed duplicates, so no NMS
    const bool e2e = pred.size[2] == 38 && pred.size[1] > pred.size[2];
    const int C = e2e ? 38 : pred.size[1];
    const int N = e2e ? pred.size[1] : pred.size[2];
    const int nc = e2e ? 1 : C - 4 - 32;
    const int coef0 = e2e ? 6 : 4 + nc;   // row/column of the first mask coefficient
    const int ph = protos.size[2], pw = protos.size[3];
    const cv::Mat predC = pred.isContinuous() ? pred : pred.clone();
    const float* P = predC.ptr<float>();
    // value 'row' of candidate i, in either layout
    auto at = [&](int row, int i) { return e2e ? P[static_cast<size_t>(i) * 38 + row] : P[static_cast<size_t>(row) * N + i]; };

    // 1. candidates above the threshold, then NMS (masks are computed only for the kept ones)
    std::vector<cv::Rect> boxes;     // network (640) pixels
    std::vector<float> scores;
    std::vector<int> anchor;
    std::vector<cv::Rect> nmsBoxes;  // shifted by class, so NMS works per class (as in Ultralytics)
    for(int i = 0; i < N; i++)
    {
        float best = 0.0f;
        int bestC = 0;
        if(e2e) { best = at(4, i); bestC = static_cast<int>(at(5, i)); }
        else
            for(int c = 0; c < nc; c++)
                if(at(4 + c, i) > best) { best = at(4 + c, i); bestC = c; }
        if(best < mfConf) continue;
        const float cx = e2e ? 0.5f * (at(0, i) + at(2, i)) : at(0, i);
        const float cy = e2e ? 0.5f * (at(1, i) + at(3, i)) : at(1, i);
        const float w  = e2e ? at(2, i) - at(0, i) : at(2, i);
        const float h  = e2e ? at(3, i) - at(1, i) : at(3, i);
        boxes.emplace_back(static_cast<int>(cx - w / 2), static_cast<int>(cy - h / 2),
                           static_cast<int>(w), static_cast<int>(h));
        scores.push_back(best);
        anchor.push_back(i);
        nmsBoxes.push_back(boxes.back() + cv::Point(4096 * bestC, 4096 * bestC));
    }
    std::vector<int> keep;
    if(e2e)
        for(size_t j = 0; j < boxes.size(); j++) keep.push_back(static_cast<int>(j));
    else if(!boxes.empty())
        cv::dnn::NMSBoxes(nmsBoxes, scores, mfConf, cfg.yoloNmsIou, keep);

    mnLastDetections = 0;
    mvLastBoxes.clear();
    cv::Mat mask(image.rows, image.cols, CV_8UC1, cv::Scalar(255));
    if(keep.empty())
        return mask;

    // network (640) pixels -> image pixels
    auto toImage = [&](const cv::Rect& r) {
        int x, y, w, h;
        if(letterbox)
        {
            x = static_cast<int>((r.x - padX) / scale);
            y = static_cast<int>((r.y - padY) / scale);
            w = static_cast<int>(r.width / scale);
            h = static_cast<int>(r.height / scale);
        }
        else
        {
            x = static_cast<int>(r.x * image.cols / 640.0);
            y = static_cast<int>(r.y * image.rows / 640.0);
            w = static_cast<int>(r.width * image.cols / 640.0);
            h = static_cast<int>(r.height * image.rows / 640.0);
        }
        return cv::Rect(x, y, w, h) & cv::Rect(0, 0, image.cols, image.rows);
    };

    // 2. boxes for the map filter: scaled about their centre by DSLAM_YOLO_SEG_BOX_SCALE (0.8 = shrunk as in the
    //    YOLOv5 path; > 1 enlarges them), clipped to the image. YOLOv5 passes all its overlapping candidates
    //    (no NMS), which together cover more than one clean box per person (stage1_switchdiag, 17 Dec).
    const float shrink = cfg.yoloSegBoxScale;
    std::vector<cv::Rect> imgBoxes;
    for(int k : keep)
    {
        const cv::Rect r = toImage(boxes[k]);
        imgBoxes.push_back(r);
        if(r.width <= 0 || r.height <= 0) continue;
        const int nw = static_cast<int>(r.width * shrink), nh = static_cast<int>(r.height * shrink);
        mvLastBoxes.push_back(cv::Rect(r.x + (r.width - nw) / 2, r.y + (r.height - nh) / 2, nw, nh)
                              & cv::Rect(0, 0, image.cols, image.rows));
        mnLastDetections++;
    }

    if(!cfg.yoloSegMask)
    {
        // same mask as the YOLOv5 path: filled shrunk boxes, box score on their pixels
        for(size_t j = 0; j < keep.size(); j++)
        {
            const cv::Rect r = imgBoxes[j];
            if(r.width <= 0 || r.height <= 0) continue;
            const int nw = static_cast<int>(r.width * shrink), nh = static_cast<int>(r.height * shrink);
            const cv::Rect s(r.x + (r.width - nw) / 2, r.y + (r.height - nh) / 2, nw, nh);
            cv::rectangle(mask, s, 0, -1);
            cv::Mat roi = confMap(s & cv::Rect(0, 0, image.cols, image.rows));
            cv::max(roi, static_cast<double>(scores[keep[j]]), roi);
        }
        cv::dilate(mask, mask, cv::Mat(), cv::Point(-1, -1), 1);
        return mask;
    }

    // 3. instance masks: one matrix product for all kept objects, (k x 32) * (32 x ph*pw)
    const cv::Mat protC = protos.isContinuous() ? protos : protos.clone();
    const cv::Mat Pm(32, ph * pw, CV_32F, const_cast<float*>(protC.ptr<float>()));
    cv::Mat Cm(static_cast<int>(keep.size()), 32, CV_32F);
    for(size_t j = 0; j < keep.size(); j++)
        for(int m = 0; m < 32; m++)
            Cm.at<float>(static_cast<int>(j), m) = at(coef0 + m, anchor[keep[j]]);
    const cv::Mat logits = Cm * Pm;   // > 0  <=>  sigmoid > 0.5

    const float ratioX = 640.0f / pw, ratioY = 640.0f / ph;
    cv::Mat dynGrid(ph, pw, CV_8UC1, cv::Scalar(0));
    cv::Mat confGrid(ph, pw, CV_32F, cv::Scalar(0));
    for(size_t j = 0; j < keep.size(); j++)
    {
        const cv::Rect& b = boxes[keep[j]];   // the mask is cut to its own box, as Ultralytics does
        const cv::Rect g = cv::Rect(static_cast<int>(std::floor(b.x / ratioX)), static_cast<int>(std::floor(b.y / ratioY)),
                                    static_cast<int>(std::ceil(b.width / ratioX)) + 1, static_cast<int>(std::ceil(b.height / ratioY)) + 1)
                           & cv::Rect(0, 0, pw, ph);
        if(g.area() <= 0) continue;
        const cv::Mat lg = logits.row(static_cast<int>(j)).reshape(1, ph);
        const cv::Mat on = lg(g) > 0.0f;
        dynGrid(g).setTo(255, on);
        cv::Mat cg = confGrid(g);
        cv::Mat sc(g.size(), CV_32F, cv::Scalar(scores[keep[j]]));
        cv::Mat mx;
        cv::max(cg, sc, mx);
        mx.copyTo(cg, on);
    }

    // 4. grid -> 640x640 network image -> camera image (undo the letterbox)
    cv::Mat dyn640, conf640;
    cv::resize(dynGrid, dyn640, cv::Size(640, 640), 0, 0, cv::INTER_LINEAR);
    cv::resize(confGrid, conf640, cv::Size(640, 640), 0, 0, cv::INTER_NEAREST);
    cv::Rect valid(0, 0, 640, 640);
    if(letterbox)
        valid = cv::Rect(static_cast<int>(padX), static_cast<int>(padY),
                         static_cast<int>(std::round(image.cols * scale)), static_cast<int>(std::round(image.rows * scale)))
                & cv::Rect(0, 0, 640, 640);
    cv::Mat dynImg, confImg;
    cv::resize(dyn640(valid), dynImg, image.size(), 0, 0, cv::INTER_NEAREST);
    cv::resize(conf640(valid), confImg, image.size(), 0, 0, cv::INTER_NEAREST);
    mask.setTo(0, dynImg > 127);
    cv::max(confMap, confImg, confMap);

    // The mask is 0 on dynamic pixels. DSLAM_YOLO_SEG_DILATE = 1 keeps the step of the YOLOv5 path (a 3x3 dilate
    // of the mask, which trims the dynamic region by 1 px); d > 1 WIDENS the dynamic region by d px (erode)
    // so blurred edges, arms and shadows next to the person count as part of it.
    const int d = cfg.yoloSegDilate;
    if(d == 1)
        cv::dilate(mask, mask, cv::Mat(), cv::Point(-1, -1), 1);
    else if(d > 1)
    {
        cv::erode(mask, mask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * d + 1, 2 * d + 1)));
        cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * d + 1, 2 * d + 1));
        cv::dilate(confMap, confMap, k);   // the widened pixels get the object's score too
    }
    return mask;
}
