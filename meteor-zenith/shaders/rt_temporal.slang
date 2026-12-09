// Meteor Shader Pass 2a — Geometric G-Buffer Disocclusion Temporal Reprojection + 3x3 Variance Clamp (0.5x MRT: GI + Tinted SunVis)
module meteor_rt_temporal;
import metality;

#include "lib/meteor_common.slang"

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<float4> rtGiRaw;
Texture2D<float4> rtGiHistory;
Texture2D<half4> rtGbufHistory;
Texture2D<float4> rtSunRaw;
Texture2D<float4> rtSunHistory;
Texture2D<half4> rtGbufCurr;

struct RtTemporalOut {
    float4 gi : SV_Target0;
    float4 sun : SV_Target1;
};

float4 sanitizeFinite4(float4 v, float4 fallback) {
    bool bad = !isfinite(v.r) || !isfinite(v.g) || !isfinite(v.b) || !isfinite(v.a);
    return bad ? fallback : v;
}

float3 sanitizeFinite3(float3 v, float3 fallback) {
    bool bad = !isfinite(v.r) || !isfinite(v.g) || !isfinite(v.b);
    return bad ? fallback : v;
}

[shader("fragment")]
RtTemporalOut fsRtTemporal(float4 pixelPos : SV_Position) {
    RtTemporalOut o;
    int2 rawDim = max(metality_tex_size(rtGiRaw), int2(1, 1));
    int2 rawPx = clamp(int2(pixelPos.xy), int2(0, 0), rawDim - int2(1, 1));
    float2 uv = texelCenterUv(rawPx, rawDim);
    half4 curGb = rtGbufCurr.Load(int3(rawPx, 0));
    float curZ = float(curGb.x);
    float4 curr = sanitizeFinite4(rtGiRaw.Load(int3(rawPx, 0)), float4(0.0f, 0.0f, 0.0f, 1.0f));
    float4 currSunFull = sanitizeFinite4(rtSunRaw.Load(int3(rawPx, 0)), float4(0.0f, 0.0f, 0.0f, 0.0f));
    float3 currSun = max(currSunFull.rgb, float3(0.0f));
    float waterHint = saturate(currSunFull.a);
    bool skipSunColor = (uFrame.dimensionId == -1);
    if (curZ <= 0.005f || curr.a < -0.5f) {
        o.gi = curr;
        o.sun = float4(currSun, waterHint);
        return o;
    }

    float3 curN = float3(curGb.yzw);
    float zNeighborThresh = max(curZ * 0.085f, 0.16f);
    float4 mean1 = float4(0.0f);
    float4 mean2 = float4(0.0f);
    float3 sunM1 = float3(0.0f);
    float3 sunM2 = float3(0.0f);
    float cnt = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 nPx = rawPx + int2(dx, dy);
            if (nPx.x < 0 || nPx.x >= rawDim.x || nPx.y < 0 || nPx.y >= rawDim.y) continue;
            float4 s = sanitizeFinite4(rtGiRaw.Load(int3(nPx, 0)), curr);
            if (s.a < -0.5f) continue;
            if (dx != 0 || dy != 0) {
                half4 nGb = rtGbufCurr.Load(int3(nPx, 0));
                if (nGb.x <= 0.005h || abs(float(nGb.x) - curZ) > zNeighborThresh || dot(float3(nGb.yzw), curN) < 0.82f) continue;
            }
            float3 ss = skipSunColor ? float3(0.0f) : max(sanitizeFinite3(rtSunRaw.Load(int3(nPx, 0)).rgb, currSun), float3(0.0f));
            mean1 += s;
            mean2 += s * s;
            sunM1 += ss;
            sunM2 += ss * ss;
            cnt += 1.0f;
        }
    }
    float invCnt = 1.0f / max(cnt, 1.0f);
    mean1 *= invCnt;
    mean2 *= invCnt;
    sunM1 *= invCnt;
    sunM2 *= invCnt;

    if ((uFrame.tonemapMode & 1u) != 0u) {
        o.gi = lerp(curr, mean1, 0.82f);
        o.sun = float4(skipSunColor ? float3(0.0f) : max(lerp(currSun, sunM1, 0.82f), float3(0.0f)), waterHint);
        return o;
    }

    float3 curViewPos = reconstructLinearViewPos(uFrame, uv, curZ);
    float3 relPos = mul(uFrame.invViewRot, float4(curViewPos, 0.0f)).xyz;
    float4 prevClip = mul(uFrame.prevViewProj, float4(relPos, 1.0f));
    if (prevClip.w <= 1e-4f) {
        o.gi = lerp(curr, mean1, 0.82f);
        o.sun = float4(skipSunColor ? float3(0.0f) : max(lerp(currSun, sunM1, 0.82f), float3(0.0f)), waterHint);
        return o;
    }
    float2 prevUv = prevClip.xy / prevClip.w * 0.5f + 0.5f;
    if (prevUv.x < 0.002f || prevUv.x > 0.998f || prevUv.y < 0.002f || prevUv.y > 0.998f) {
        o.gi = lerp(curr, mean1, 0.82f);
        o.sun = float4(skipSunColor ? float3(0.0f) : max(lerp(currSun, sunM1, 0.82f), float3(0.0f)), waterHint);
        return o;
    }

    float3 curViewN = mul(uFrame.viewRot, float4(curN, 0.0f)).xyz;
    float cosView = max(abs(dot(curViewN, normalize(-curViewPos))), 0.18f);
    float depthThresh = clamp(0.085f / cosView, 0.085f, 0.28f);

    float4 prevGbuf = sanitizeFinite4(float4(rtGbufHistory.SampleLevel(metality_nearest_clamp, prevUv, 0.0f)), float4(0.0f));
    float depthErr = abs(prevGbuf.x - prevClip.w) / max(prevClip.w, 0.35f);
    float nDot = dot(prevGbuf.yzw, curN);
    bool disoccluded = (prevGbuf.x <= 0.005f) || (depthErr > depthThresh) || (nDot < 0.74f);
    if (disoccluded) {
        float2 histCoord = prevUv * float2(rawDim) - 0.5f;
        int2 h0 = int2(floor(histCoord));
        float bestErr = depthErr;
        for (int hy = 0; hy <= 1; ++hy) {
            for (int hx = 0; hx <= 1; ++hx) {
                int2 hPx = clamp(h0 + int2(hx, hy), int2(0, 0), rawDim - int2(1, 1));
                float4 g2 = sanitizeFinite4(float4(rtGbufHistory.Load(int3(hPx, 0))), float4(0.0f));
                if (g2.x > 0.005f && dot(g2.yzw, curN) >= 0.74f) {
                    float e2 = abs(g2.x - prevClip.w) / max(prevClip.w, 0.35f);
                    if (e2 <= depthThresh && e2 < bestErr) {
                        bestErr = e2;
                        disoccluded = false;
                    }
                }
            }
        }
    }

    float4 sigma = sqrt(max(mean2 - mean1 * mean1, float4(0.0f)));
    float3 sunSigma = sqrt(max(sunM2 - sunM1 * sunM1, float3(0.0f)));

    float motion = length(prevUv - uv) * 24.0f;
    float motionW = smoothstep(0.02f, 0.45f, motion);

    float3 rgbMargin = max(sigma.rgb * lerp(3.80f, 2.50f, motionW), float3(lerp(0.14f, 0.055f, motionW)));
    float aMargin = max(sigma.a * lerp(3.80f, 2.75f, motionW), lerp(0.28f, 0.14f, motionW));
    float4 boxMin = float4(mean1.rgb - rgbMargin, mean1.a - aMargin);
    float4 boxMax = float4(mean1.rgb + rgbMargin, mean1.a + aMargin);

    float3 sunMargin = max(sunSigma * lerp(4.50f, 3.20f, motionW), float3(lerp(0.35f, 0.18f, motionW)));
    float3 sunMin = max(sunM1 - sunMargin, float3(0.0f));
    float3 sunMax = sunM1 + sunMargin;

    float4 rawHist = sanitizeFinite4(rtGiHistory.SampleLevel(metality_linear_clamp, prevUv, 0.0f), curr);
    float3 rawSunHist = skipSunColor ? float3(0.0f) : max(sanitizeFinite3(rtSunHistory.SampleLevel(metality_linear_clamp, prevUv, 0.0f).rgb, currSun), float3(0.0f));

    float4 hist = clamp(rawHist, boxMin, boxMax);
    float3 sunHist = clamp(rawSunHist, sunMin, sunMax);

    float blendRate = disoccluded ? 0.58f : clamp(0.040f + motionW * 0.120f, 0.040f, 0.16f);
    float sunBlend = disoccluded ? 0.55f : clamp(0.050f + motionW * 0.100f, 0.050f, 0.15f);
    float4 initCurr = disoccluded ? lerp(curr, mean1, 0.78f) : curr;
    float3 initSun = disoccluded ? lerp(currSun, sunM1, 0.78f) : currSun;
    o.gi = float4(lerp(hist.rgb, initCurr.rgb, blendRate), lerp(hist.a, initCurr.a, sunBlend));
    o.sun = float4(skipSunColor ? float3(0.0f) : max(lerp(sunHist, initSun, sunBlend), float3(0.0f)), waterHint);
    return o;
}
