#include "TrtEngine.h"

#include <iostream>

#ifdef USE_TENSORRT
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <fstream>
#include <vector>

namespace
{
class Logger : public nvinfer1::ILogger
{
    void log(Severity s, const char* msg) noexcept override
    {
        if(s <= Severity::kWARNING) std::cout << "[TensorRT] " << msg << std::endl;
    }
};
Logger gLogger;

bool cudaOk(cudaError_t e, const char* what)
{
    if(e == cudaSuccess) return true;
    std::cerr << "[TensorRT] CUDA error in " << what << ": " << cudaGetErrorString(e) << std::endl;
    return false;
}

size_t volume(const nvinfer1::Dims& d)
{
    size_t v = 1;
    for(int i = 0; i < d.nbDims; i++) v *= static_cast<size_t>(d.d[i] > 0 ? d.d[i] : 1);
    return v;
}
}   // namespace

struct TrtEngine::Impl
{
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<void*> deviceBuffers;   // one per I/O tensor
    void* dIn = nullptr;
    size_t inBytes = 0;
    struct Out { void* d; float* h; size_t bytes; std::vector<int> shape; };
    std::vector<Out> outs;              // outputs copied back each frame (raw 5-D YOLOv5 heads stay on the GPU)
    bool ok = false;

    ~Impl()
    {
        for(void* b : deviceBuffers) if(b) cudaFree(b);
        for(Out& o : outs) if(o.h) cudaFreeHost(o.h);
        if(stream) cudaStreamDestroy(stream);
        delete context;
        delete engine;
        delete runtime;
    }
};

TrtEngine::TrtEngine() : p(new Impl) {}
TrtEngine::~TrtEngine() { delete p; }
bool TrtEngine::Available() { return true; }
bool TrtEngine::Ok() const { return p->ok; }

bool TrtEngine::Load(const std::string& enginePath)
{
    std::ifstream f(enginePath, std::ios::binary);
    if(!f) { std::cerr << "[TensorRT] cannot open engine " << enginePath << std::endl; return false; }
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    p->runtime = nvinfer1::createInferRuntime(gLogger);
    if(!p->runtime) return false;
    p->engine = p->runtime->deserializeCudaEngine(data.data(), data.size());
    if(!p->engine) { std::cerr << "[TensorRT] engine does not deserialize (built with another TensorRT version or GPU?)" << std::endl; return false; }
    p->context = p->engine->createExecutionContext();
    if(!p->context) return false;
    if(!cudaOk(cudaStreamCreate(&p->stream), "cudaStreamCreate")) return false;

    const int n = p->engine->getNbIOTensors();
    p->deviceBuffers.assign(n, nullptr);
    for(int i = 0; i < n; i++)
    {
        const char* name = p->engine->getIOTensorName(i);
        const nvinfer1::Dims d = p->engine->getTensorShape(name);
        const bool isInput = p->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
        if(p->engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
        {
            std::cerr << "[TensorRT] tensor " << name << " is not float32" << std::endl;
            return false;
        }
        for(int k = 0; k < d.nbDims; k++)
            if(d.d[k] < 0) { std::cerr << "[TensorRT] dynamic shape in " << name << " not supported" << std::endl; return false; }
        const size_t bytes = volume(d) * sizeof(float);
        if(!cudaOk(cudaMalloc(&p->deviceBuffers[i], bytes), "cudaMalloc")) return false;
        if(!p->context->setTensorAddress(name, p->deviceBuffers[i])) return false;

        std::cout << "[TensorRT] " << (isInput ? "input " : "output ") << name << " [";
        for(int k = 0; k < d.nbDims; k++) std::cout << (k ? "x" : "") << d.d[k];
        std::cout << "]" << std::endl;

        if(isInput)
        {
            if(d.nbDims != 4 || d.d[1] != 3 || d.d[2] != 640 || d.d[3] != 640) { std::cerr << "[TensorRT] input must be 1x3x640x640" << std::endl; return false; }
            p->dIn = p->deviceBuffers[i];
            p->inBytes = bytes;
        }
        else if(d.nbDims != 5)   // YOLOv5: the decoded [1,N,85]; YOLO11/YOLOE-seg: [1,C,N] + protos [1,32,h,w]
        {
            Impl::Out o{p->deviceBuffers[i], nullptr, bytes, {}};
            for(int k = 0; k < d.nbDims; k++) o.shape.push_back(d.d[k]);
            if(!cudaOk(cudaMallocHost(reinterpret_cast<void**>(&o.h), bytes), "cudaMallocHost")) return false;
            p->outs.push_back(o);
        }
    }
    if(!p->dIn || p->outs.empty()) { std::cerr << "[TensorRT] no 1x3x640x640 input or no usable output" << std::endl; return false; }
    p->ok = true;
    return true;
}

bool TrtEngine::InferAll(const cv::Mat& blob, std::vector<cv::Mat>& outs)
{
    if(!p->ok || !blob.isContinuous() || blob.total() * blob.elemSize() != p->inBytes) return false;
    if(!cudaOk(cudaMemcpyAsync(p->dIn, blob.ptr(), p->inBytes, cudaMemcpyHostToDevice, p->stream), "copy in")) return false;
    if(!p->context->enqueueV3(p->stream)) { std::cerr << "[TensorRT] enqueueV3 failed" << std::endl; return false; }
    for(Impl::Out& o : p->outs)
        if(!cudaOk(cudaMemcpyAsync(o.h, o.d, o.bytes, cudaMemcpyDeviceToHost, p->stream), "copy out")) return false;
    if(!cudaOk(cudaStreamSynchronize(p->stream), "sync")) return false;
    outs.clear();
    for(Impl::Out& o : p->outs)   // headers on pinned memory, no copy; valid until the next call
        outs.emplace_back(static_cast<int>(o.shape.size()), o.shape.data(), CV_32F, o.h);
    return true;
}

bool TrtEngine::Infer(const cv::Mat& blob, cv::Mat& decoded)
{
    std::vector<cv::Mat> outs;
    if(!InferAll(blob, outs)) return false;
    for(const cv::Mat& o : outs)
        if(o.dims == 3) { decoded = o; return true; }
    return false;
}

#else   // built without TensorRT

struct TrtEngine::Impl { bool ok = false; };
TrtEngine::TrtEngine() : p(new Impl) {}
TrtEngine::~TrtEngine() { delete p; }
bool TrtEngine::Available() { return false; }
bool TrtEngine::Ok() const { return false; }
bool TrtEngine::Load(const std::string&)
{
    std::cerr << "[TensorRT] this build has no TensorRT (see scripts/trt/README.md); using OpenCV DNN" << std::endl;
    return false;
}
bool TrtEngine::Infer(const cv::Mat&, cv::Mat&) { return false; }
bool TrtEngine::InferAll(const cv::Mat&, std::vector<cv::Mat>&) { return false; }

#endif
