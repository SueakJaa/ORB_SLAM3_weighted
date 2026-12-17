#include "LandmarkWeight.h"
#include "DynamicConfig.h"

#include <algorithm>

namespace ORB_SLAM3
{
namespace LandmarkWeight
{

static float clamp01(float x) { return std::min(1.0f, std::max(0.0f, x)); }

float Evidence(bool inMask, float det, float motion, float regionMotion)
{
    const DynamicConfig& c = DynamicConfig::Get();
    if(inMask)
    {
        const float detW = clamp01(det / std::max(c.weightDetFull, 1e-3f));
        return clamp01(detW * std::max(clamp01(motion), clamp01(regionMotion)));
    }
    return clamp01(c.weightOutside * clamp01((clamp01(motion) - 0.5f) / 0.5f));
}

float Update(float w, float d)
{
    const DynamicConfig& c = DynamicConfig::Get();
    if(c.weightMode == 2)
        return d > c.weightNewThr ? 0.0f : 1.0f;
    return clamp01((1.0f - c.weightAlpha) * w + c.weightAlpha * (1.0f - clamp01(d)));
}

float Effective(float w)
{
    const DynamicConfig& c = DynamicConfig::Get();
    if(c.weightMode == 2)
        return w > 0.5f ? 1.0f : 0.0f;
    return std::max(c.weightMin, clamp01(w));
}

float Initial(float d)
{
    const DynamicConfig& c = DynamicConfig::Get();
    if(c.weightMode == 2)
        return 1.0f;   // points above the cut are not created at all
    return clamp01(1.0f - clamp01(d));
}

}
}
