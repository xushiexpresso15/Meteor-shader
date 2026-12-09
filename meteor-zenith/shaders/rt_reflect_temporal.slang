// Meteor Shader Pass 2c — Valid-Mask Disocclusion Temporal Reflection Denoiser (0.5x)
module meteor_rt_reflect_temporal;
import metality;

#include "lib/meteor_common.slang"

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<float4> rtReflectRaw;
Texture2D<float4> rtReflectHistory;
Texture2D<half4> rtGbufHistory;
Texture2D<half4> rtGbufCurr;

float4 sanitizeFiniteReflect4(float4 v, float4 fallback) {
    bool bad = !isfinite(v.r) || !isfinite(v.g) || !isfinite(v.b) || !isfinite(v.a);
    return bad ? fallback : v;
}

[shader("fragment")]
float4 fsRtReflectTemporal(float4 pixelPos : SV_Position) : SV_Target0 {
    int2 rawDim = max(metality_tex_size(rtReflectRaw), int2(1, 1));
    int2 rawPx = clamp(int2(pixelPos.xy), int2(0, 0), rawDim - int2(1, 1));
    float2 uv = texelCenterUv(rawPx, rawDim);
    half4 curGb = rtGbufCurr.Load(int3(rawPx, 0));
    float curZ = float(curGb.x);
    float4 rawCurr = sanitizeFiniteReflect4(rtReflectRaw.Load(int3(rawPx, 0)), float4(0.0f));
    if (rawCurr.a <= 0.01f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float cLuma = max(luminance(rawCurr.rgb), 0.0f);
    float3 curRgb = rawCurr.rgb * (1.0f / (1.0f + cLuma * 0.04f));
    float4 curr = float4(max(curRgb, float3(0.0f)), 1.0f);
    float3 mean1 = float3(0.0f);
    float3 mean2 = float3(0.0f);
    float vCnt = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 nPx = rawPx + int2(dx, dy);
            if (nPx.x < 0 || nPx.x >= rawDim.x || nPx.y < 0 || nPx.y >= rawDim.y) continue;
            float4 s = sanitizeFiniteReflect4(rtReflectRaw.Load(int3(nPx, 0)), float4(0.0f));
            if (s.a > 0.5f) {
                float sL = max(luminance(s.rgb), 0.0f);
                float3 sc = max(s.rgb * (1.0f / (1.0f + sL * 0.04f)), float3(0.0f));
                mean1 += sc;
                mean2 += sc * sc;
                vCnt += 1.0f;
            }
        }
    }
    mean1 /= max(vCnt, 1.0f);
    mean2 /= max(vCnt, 1.0f);
    float4 spatialFallback = float4(max(lerp(curRgb, mean1, 0.60f), float3(0.0f)), 1.0f);

    if (curZ <= 0.005f || (uFrame.tonemapMode & 1u) != 0u) {
        return spatialFallback;
    }

    float3 curViewPos = reconstructLinearViewPos(uFrame, uv, curZ);
    float3 relPos = mul(uFrame.invViewRot, float4(curViewPos, 0.0f)).xyz;
    float4 prevClip = mul(uFrame.prevViewProj, float4(relPos, 1.0f));
    if (prevClip.w <= 1e-4f) {
        return spatialFallback;
    }
    float2 prevUv = prevClip.xy / prevClip.w * 0.5f + 0.5f;
    if (prevUv.x < 0.002f || prevUv.x > 0.998f || prevUv.y < 0.002f || prevUv.y > 0.998f) {
        return spatialFallback;
    }

    float3 curN = float3(curGb.yzw);
    float3 curViewN = mul(uFrame.viewRot, float4(curN, 0.0f)).xyz;
    float cosView = max(abs(dot(curViewN, normalize(-curViewPos))), 0.18f);
    float depthThresh = clamp(0.085f / cosView, 0.085f, 0.28f);

    float4 prevGbuf = sanitizeFiniteReflect4(float4(rtGbufHistory.SampleLevel(metality_nearest_clamp, prevUv, 0.0f)), float4(0.0f));
    float depthErr = abs(prevGbuf.x - prevClip.w) / max(prevClip.w, 0.35f);
    float nDot = dot(prevGbuf.yzw, curN);
    bool disoccluded = (prevGbuf.x <= 0.005f) || (depthErr > depthThresh) || (nDot < 0.78f);
    if (disoccluded) {
        float2 histCoord = prevUv * float2(rawDim) - 0.5f;
        int2 h0 = int2(floor(histCoord));
        float bestErr = depthErr;
        for (int hy = 0; hy <= 1; ++hy) {
            for (int hx = 0; hx <= 1; ++hx) {
                int2 hPx = clamp(h0 + int2(hx, hy), int2(0, 0), rawDim - int2(1, 1));
                float4 g2 = sanitizeFiniteReflect4(float4(rtGbufHistory.Load(int3(hPx, 0))), float4(0.0f));
                if (g2.x > 0.005f && dot(g2.yzw, curN) >= 0.78f) {
                    float e2 = abs(g2.x - prevClip.w) / max(prevClip.w, 0.35f);
                    if (e2 <= depthThresh && e2 < bestErr) {
                        bestErr = e2;
                        disoccluded = false;
                    }
                }
            }
        }
    }

    float4 rawHist = sanitizeFiniteReflect4(rtReflectHistory.SampleLevel(metality_nearest_clamp, prevUv, 0.0f), float4(0.0f));
    if (disoccluded || rawHist.a <= 0.5f) {
        return spatialFallback;
    }

    float3 sigma = sqrt(max(mean2 - mean1 * mean1, float3(0.0f)));
    float3 margin = max(sigma * 1.25f, float3(0.010f));
    float3 clampedHist = clamp(max(rawHist.rgb, float3(0.0f)), mean1 - margin, mean1 + margin);

    float motion = length(prevUv - uv) * 24.0f;
    float blendRate = clamp(0.14f + smoothstep(0.02f, 0.35f, motion) * 0.41f, 0.14f, 0.55f);
    return float4(max(lerp(clampedHist, curRgb, blendRate), float3(0.0f)), 1.0f);
}
