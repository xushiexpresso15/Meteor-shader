// Meteor Dusk Pass 4 — Ultra-Fast Non-RT World Composite (1-Tap CSM Edge Sharpening + L2 Heightmap Sky/Fog + 3D Water/Waterfall + PBR + Aurora/Nebula/Moon)
module meteor_dusk_world_composite;
import metality;

#include "lib/meteor_common.slang"
#include "lib/meteor_sky_end_nether.slang"
#include "lib/meteor_water.slang"

ConstantBuffer<MetalityFrame> uFrame;
StructuredBuffer<uint> voxelGrid;
StructuredBuffer<float4> emissiveLights;
StructuredBuffer<float4> waterRipples;
StructuredBuffer<float4> shadowMatrices;
StructuredBuffer<uint> tileLightGrid;
StructuredBuffer<float4> entityShadowCasters;
Texture2D<float4> sceneColorTex;
Texture2D<float4> sceneDepthTex;
Texture2D<float4> duskLightingFiltered;
Texture2D<float4> duskReflRaw;
Texture2D<half4> skyViewLut;
Texture2D<half4> skyReflLut;
Texture2D<half4> cloudsQres;
DepthTexture2D<float> shadowMapTex;
Texture2D<half4> duskHalfGbuf;
DepthTexture2D<float> entityShadowMapTex;

float4 sampleHalfResBilateral(
    Texture2D<float4> halfTex,
    Texture2D<half4> halfGbufTex,
    Texture2D<float4> depthTex,
    MetalityFrame f,
    float2 uv,
    float3 centerRelPos,
    float3 surfNormal,
    bool rejectSkyAlpha
) {
    int2 hDim = max(metality_tex_size(halfTex), int2(1, 1));
    int2 maxH = hDim - int2(1, 1);
    float2 fCoord = uv * float2(hDim) - 0.5f;
    int2 i0 = int2(floor(fCoord));
    float2 fr = fCoord - float2(i0);

    half3 hN = half3(surfNormal);
    half cZ = half(max(-mul(f.viewRot, float4(centerRelPos, 0.0f)).z, 0.01f));
    half invZTol = half(1.0h) / max(0.14h, cZ * 0.055h);

    half4 accum = half4(0.0h, 0.0h, 0.0h, 0.0h);
    half wSum = half(0.0h);
    float4 bestTapVal = float4(0.0f, 0.0f, 0.0f, 0.5f);
    half bestScore = half(1e4h);
    bool bestFound = false;
    for (int oy = 0; oy <= 1; ++oy) {
        half wy = half((oy == 0) ? (1.0f - fr.y) : fr.y);
        for (int ox = 0; ox <= 1; ++ox) {
            half wx = half((ox == 0) ? (1.0f - fr.x) : fr.x);
            int2 hp = clamp(i0 + int2(ox, oy), int2(0, 0), maxH);
            half4 sGb = halfGbufTex.Load(int3(hp, 0));
            half sZ = abs(sGb.x);
            if (sZ <= 0.005h) continue;

            float4 val = halfTex.Load(int3(hp, 0));
            if (rejectSkyAlpha && val.a < -0.5f) continue;

            half dz = abs(sZ - cZ) * invZTol;
            half zW = half(1.0h) / (half(1.0h) + dz * dz);
            half nDot = saturate(dot(hN, sGb.yzw));
            half nW = nDot * nDot;
            nW *= nW;
            nW *= nW;
            half score = dz + (half(1.0h) - nDot) * half(4.0h);
            if (score < bestScore) {
                bestScore = score;
                bestTapVal = val;
                bestFound = true;
            }
            half w = max(wx * wy, half(0.02h)) * zW * max(nW, half(0.001h));
            accum += half4(val) * w;
            wSum += w;
        }
    }
    if (wSum > half(1e-4h)) {
        return float4(accum / wSum);
    }
    if (bestFound) {
        return bestTapVal;
    }
    int2 nearHp = clamp(int2(floor(uv * float2(hDim))), int2(0, 0), maxH);
    float4 fb = halfTex.Load(int3(nearHp, 0));
    if (rejectSkyAlpha && fb.a < -0.5f) {
        return float4(0.0f, 0.0f, 0.0f, 0.5f);
    }
    return fb;
}

struct HalfResLightResult {
    float4 a;
    float minSunA;
    float maxSunA;
};

HalfResLightResult sampleHalfResBilateralLightWithGbuf(
    Texture2D<float4> halfTexA,
    Texture2D<half4> halfGbufTex,
    MetalityFrame f,
    float2 uv,
    float3 centerRelPos,
    float3 centerViewPos,
    float centerViewZ,
    float3 surfNormal,
    int2 hDim,
    int2 i0,
    float2 fr,
    int2 p00,
    int2 p10,
    int2 p01,
    int2 p11,
    half4 g00,
    half4 g10,
    half4 g01,
    half4 g11
) {
    HalfResLightResult pairRes;
    half3 hN = half3(surfNormal);
    half cZ = half(centerViewZ);
    half zTolFast = max(0.12h, cZ * 0.045h);
    half gz00 = abs(g00.x);
    half gz10 = abs(g10.x);
    half gz01 = abs(g01.x);
    half gz11 = abs(g11.x);
    bool allFlat = (gz00 > 0.005h && gz10 > 0.005h && gz01 > 0.005h && gz11 > 0.005h)
        && (abs(gz00 - cZ) <= zTolFast)
        && (abs(gz10 - cZ) <= zTolFast)
        && (abs(gz01 - cZ) <= zTolFast)
        && (abs(gz11 - cZ) <= zTolFast)
        && (dot(hN, g00.yzw) >= 0.96h)
        && (dot(hN, g10.yzw) >= 0.96h)
        && (dot(hN, g01.yzw) >= 0.96h)
        && (dot(hN, g11.yzw) >= 0.96h);
    if (allFlat) {
        float4 linA = halfTexA.Load(int3(clamp(i0, int2(0, 0), hDim - int2(1, 1)), 0));
        float4 linS = halfTexA.SampleLevel(metality_linear_clamp, uv, 0.0f);
        if (linS.a >= -0.05f && linA.a >= -0.05f) {
            pairRes.a = linS;
            pairRes.minSunA = (linS.a > 0.998f) ? 1.0f : 0.0f;
            pairRes.maxSunA = (linS.a < 0.002f) ? 0.0f : 1.0f;
            return pairRes;
        }
    }

    half invZTol = half(1.0h) / max(0.14h, cZ * 0.055h);
    half4 accumA = half4(0.0h, 0.0h, 0.0h, 0.0h);
    half wSumA = half(0.0h);
    half4 bestA = half4(0.0h, 0.0h, 0.0h, 0.5h);
    half bestScoreA = half(1e4h);
    bool foundA = false;
    float minSunA = 1.0f;
    float maxSunA = 0.0f;

    for (int oy = 0; oy <= 1; ++oy) {
        half wy = half((oy == 0) ? (1.0f - fr.y) : fr.y);
        for (int ox = 0; ox <= 1; ++ox) {
            half wx = half((ox == 0) ? (1.0f - fr.x) : fr.x);
            int2 hp = (oy == 0) ? ((ox == 0) ? p00 : p10) : ((ox == 0) ? p01 : p11);
            half4 sGb = (oy == 0) ? ((ox == 0) ? g00 : g10) : ((ox == 0) ? g01 : g11);
            half sZ = abs(sGb.x);
            if (sZ <= 0.005h) continue;

            half dz = abs(sZ - cZ) * invZTol;
            half zW = half(1.0h) / (half(1.0h) + dz * dz);
            half nDot = saturate(dot(hN, sGb.yzw));
            half nW = nDot * nDot;
            nW *= nW;
            nW *= nW;
            half w = max(wx * wy, half(0.02h)) * zW * max(nW, half(0.001h));
            half bestScore = dz + (half(1.0h) - nDot) * half(4.0h);

            float4 valA = halfTexA.Load(int3(hp, 0));
            if (valA.a >= -0.5f) {
                accumA += half4(valA) * w;
                wSumA += w;
                minSunA = min(minSunA, valA.a);
                maxSunA = max(maxSunA, valA.a);
                if (bestScore < bestScoreA) {
                    bestScoreA = bestScore;
                    bestA = half4(valA);
                    foundA = true;
                }
            }
        }
    }

    int2 nearHp = clamp(int2(floor(uv * float2(hDim))), int2(0, 0), hDim - int2(1, 1));
    if (wSumA > half(1e-4h)) {
        pairRes.a = float4(accumA / wSumA);
    } else if (foundA) {
        pairRes.a = float4(bestA);
    } else {
        float4 fbA = halfTexA.Load(int3(nearHp, 0));
        pairRes.a = (fbA.a < -0.5f) ? float4(0.0f, 0.0f, 0.0f, 0.5f) : fbA;
        minSunA = pairRes.a.a;
        maxSunA = pairRes.a.a;
    }
    if (!foundA) {
        minSunA = pairRes.a.a;
        maxSunA = pairRes.a.a;
    }
    pairRes.minSunA = minSunA;
    pairRes.maxSunA = maxSunA;
    return pairRes;
}

// V8d: Lightweight depth-guarded 4-tap cross-bilateral filter on 0.5x Dusk water SSR (heals shattered reflections & sky holes)
float4 sampleFilteredDuskWaterRefl(
    Texture2D<float4> reflTex,
    Texture2D<float4> fullDepthTex,
    MetalityFrame f,
    float2 uv,
    float tWater
) {
    float4 center = sampleHalfResWaterRefl(reflTex, fullDepthTex, f, uv, tWater);
    if (center.a <= 0.05f || tWater > 92.0f) {
        return center;
    }
    int2 hDim = max(metality_tex_size(reflTex), int2(1, 1));
    int2 dDim = max(metality_tex_size(fullDepthTex), int2(1, 1));
    int2 cPx = clamp(int2(floor(uv * float2(hDim))), int2(0, 0), hDim - int2(1, 1));

    float4 clipRay = float4(uv.x * 2.0f - 1.0f, uv.y * 2.0f - 1.0f, 0.5f, 1.0f);
    float4 vRayH = mul(f.invProj, clipRay);
    float vRayScale = length(vRayH.xyz) / max(abs(vRayH.z), 1e-6f);

    half cLuma = half(luminance(center.rgb));
    half4 acc = half4(center) * half(1.15h);
    half wSum = half(1.15h);
    half4 nAcc = half4(0.0h, 0.0h, 0.0h, 0.0h);
    int nCnt = 0;

    for (int ni = 0; ni < 4; ++ni) {
        int dx = (ni == 0) ? -1 : ((ni == 1) ? 1 : 0);
        int dy = (ni == 2) ? -1 : ((ni == 3) ? 1 : 0);
        int2 hp = clamp(cPx + int2(dx, dy), int2(0, 0), hDim - int2(1, 1));
        float4 val = reflTex.Load(int3(hp, 0));
        if (val.a <= 0.05f) continue;

        float2 hUv = texelCenterUv(hp, hDim);
        int2 dPx = snapDepthCoord(dDim, hUv);
        float sd = fullDepthTex.Load(int3(dPx, 0)).r;
        bool behindWater = isSkyDepth(sd);
        if (!behindWater) {
            float sViewZ = fastLinearViewZ(f, sd);
            behindWater = (sViewZ * vRayScale > tWater - 0.15f);
        }
        if (behindWater) {
            half nLuma = half(luminance(val.rgb));
            half lumaDiff = abs(nLuma - cLuma);
            half w = half(0.85h) / (half(1.0h) + lumaDiff * half(1.10h));
            if (nLuma > cLuma * half(2.2h) + half(0.35h)) {
                w *= half(0.25h);
            }
            acc += half4(val) * w;
            wSum += w;
            nAcc += half4(val);
            ++nCnt;
        }
    }
    half4 filtered = acc / max(wSum, half(1e-4h));
    if (nCnt >= 3) {
        half4 nAvg = nAcc / half(nCnt);
        half nAvgLuma = half(luminance(float3(nAvg.rgb)));
        // Heal isolated bright sky-punchthrough holes or waterline speckle dots surrounded by darker reflection hits
        if (cLuma > nAvgLuma * half(1.75h) + half(0.18h)) {
            filtered = lerp(filtered, nAvg, half(0.75h));
        }
    }
    return float4(filtered);
}

float4 sampleFilteredDuskSsrFast(
    Texture2D<float4> halfTex,
    Texture2D<half4> halfGbufTex,
    float2 uv,
    float centerViewZ,
    float3 surfNormal,
    bool useFlatShortcut,
    int2 p00,
    int2 p10,
    int2 p01,
    int2 p11,
    float2 fr
) {
    int2 hDim = max(metality_tex_size(halfTex), int2(1, 1));
    int2 maxH = hDim - int2(1, 1);

    half3 hN = half3(surfNormal);
    half cZ = half(max(centerViewZ, 0.01f));
    half invZTol = half(1.0h) / max(0.14h, cZ * 0.055h);

    half3 rgbAccum = half3(0.0h, 0.0h, 0.0h);
    half rgbWSum = half(0.0h);
    half aAccum = half(0.0h);
    half aWSum = half(0.0h);
    half maxA = half(0.0h);
    half minA = half(1.0h);
    half minL = half(1e4h);
    half maxL = half(0.0h);
    for (int oy = 0; oy <= 1; ++oy) {
        half wy = half((oy == 0) ? (1.0f - fr.y) : fr.y);
        for (int ox = 0; ox <= 1; ++ox) {
            half wx = half((ox == 0) ? (1.0f - fr.x) : fr.x);
            int2 hp = (oy == 0) ? ((ox == 0) ? p00 : p10) : ((ox == 0) ? p01 : p11);
            half w = max(wx * wy, half(0.02h));
            if (!useFlatShortcut) {
                half4 sGb = halfGbufTex.Load(int3(hp, 0));
                half sZ = abs(sGb.x);
                if (sZ <= 0.005h) continue;
                half dz = abs(sZ - cZ) * invZTol;
                half zW = half(1.0h) / (half(1.0h) + dz * dz);
                half nDot = saturate(dot(hN, sGb.yzw));
                if (nDot < half(0.75h)) continue;
                w *= zW * (nDot * nDot);
            }
            float4 val = halfTex.Load(int3(hp, 0));
            half va2 = saturate(half(val.a));
            maxA = max(maxA, va2);
            minA = min(minA, va2);
            if (va2 > half(0.005h)) {
                half wRgb = w * va2;
                rgbAccum += half3(val.rgb) * wRgb;
                rgbWSum += wRgb;
                half vL = half(luminance(val.rgb));
                minL = min(minL, vL);
                maxL = max(maxL, vL);
            }
            aAccum += va2 * w;
            aWSum += w;
        }
    }

    if (aWSum <= half(1e-4h) || maxA <= half(0.01h)) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    half4 center = (rgbWSum > half(1e-4h))
        ? half4(rgbAccum / rgbWSum, saturate(aAccum / aWSum))
        : half4(0.0h, 0.0h, 0.0h, 0.0h);
    half cLuma = half(luminance(float3(center.rgb)));
    if ((minA > half(0.05h) && (maxL - minL) <= max(cLuma * half(0.45h), half(0.12h))) ||
        (useFlatShortcut && !(maxA > half(0.05h) && minA <= half(0.05h)))) {
        return float4(float3(center.rgb), float(center.a));
    }

    int2 cPx = clamp(int2(floor(uv * float2(hDim))), int2(0, 0), maxH);
    half rgbW = (center.a > half(0.005h)) ? (half(1.15h) * center.a) : half(0.0h);
    half3 rgbSum = center.rgb * rgbW;
    half aSum = center.a * half(1.15h);
    half aW = half(1.15h);
    half3 nAcc = half3(0.0h, 0.0h, 0.0h);
    half nASum = half(0.0h);
    int nCnt = 0;
    const int2 kCross[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int ni = 0; ni < 4; ++ni) {
        int2 hp = clamp(cPx + kCross[ni], int2(0, 0), maxH);
        half4 sGb = halfGbufTex.Load(int3(hp, 0));
        half sZ = abs(sGb.x);
        if (sZ <= 0.005h) continue;
        half dz = abs(sZ - cZ) * invZTol;
        half zW = half(1.0h) / (half(1.0h) + dz * dz);
        half nDot = saturate(dot(hN, sGb.yzw));
        if (nDot < half(0.80h)) continue;
        half geomW = zW * (nDot * nDot);
        float4 val = halfTex.Load(int3(hp, 0));
        half va = saturate(half(val.a));
        if (va > half(0.005h)) {
            half nLuma = half(luminance(val.rgb));
            half lumaDiff = (center.a > half(0.01h)) ? abs(nLuma - cLuma) : half(0.0h);
            half lumaW = half(0.75h) / (half(1.0h) + lumaDiff * half(0.95h));
            if (center.a > half(0.01h) && nLuma > cLuma * half(2.2h) + half(0.35h)) {
                lumaW *= half(0.25h);
            }
            half wr = geomW * lumaW * va;
            rgbSum += half3(val.rgb) * wr;
            rgbW += wr;
            nAcc += half3(val.rgb);
            nASum += va;
            ++nCnt;
        }
        half wa = geomW * half(0.75h);
        aSum += va * wa;
        aW += wa;
    }
    if (rgbW <= half(1e-4h) || aW <= half(1e-4h)) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    half3 outRgb = rgbSum / rgbW;
    half outA = saturate(aSum / aW);
    if (nCnt >= 3) {
        half3 nAvg = nAcc / half(nCnt);
        half nAvgLuma = half(luminance(float3(nAvg)));
        if (cLuma > nAvgLuma * half(1.75h) + half(0.18h) || center.a < half(0.05h)) {
            outRgb = lerp(outRgb, nAvg, half(0.65h));
            outA = max(outA, (nASum / half(nCnt)) * half(0.70h));
        }
    }
    return float4(float3(outRgb), float(outA));
}

float4 sampleFilteredDuskSsr(
    Texture2D<float4> halfTex,
    Texture2D<half4> halfGbufTex,
    float2 uv,
    float centerViewZ,
    float3 surfNormal
) {
    int2 hDim = max(metality_tex_size(halfTex), int2(1, 1));
    int2 maxH = hDim - int2(1, 1);
    float2 fCoord = uv * float2(hDim) - 0.5f;
    int2 i0 = int2(floor(fCoord));
    float2 fr = fCoord - float2(i0);

    half3 hN = half3(surfNormal);
    half cZ = half(max(centerViewZ, 0.01f));
    half invZTol = half(1.0h) / max(0.14h, cZ * 0.055h);

    half3 rgbAccum = half3(0.0h, 0.0h, 0.0h);
    half rgbWSum = half(0.0h);
    half aAccum = half(0.0h);
    half aWSum = half(0.0h);
    half maxA = half(0.0h);
    half minA = half(1.0h);
    half minL = half(1e4h);
    half maxL = half(0.0h);
    for (int oy = 0; oy <= 1; ++oy) {
        half wy = half((oy == 0) ? (1.0f - fr.y) : fr.y);
        for (int ox = 0; ox <= 1; ++ox) {
            half wx = half((ox == 0) ? (1.0f - fr.x) : fr.x);
            int2 hp = clamp(i0 + int2(ox, oy), int2(0, 0), maxH);
            half4 sGb = halfGbufTex.Load(int3(hp, 0));
            half sZ = abs(sGb.x);
            if (sZ <= 0.005h) continue;
            half dz = abs(sZ - cZ) * invZTol;
            half zW = half(1.0h) / (half(1.0h) + dz * dz);
            half nDot = saturate(dot(hN, sGb.yzw));
            if (nDot < half(0.75h)) continue;
            half w = max(wx * wy, half(0.02h)) * zW * (nDot * nDot);
            float4 val = halfTex.Load(int3(hp, 0));
            half va2 = saturate(half(val.a));
            maxA = max(maxA, va2);
            minA = min(minA, va2);
            if (va2 > half(0.005h)) {
                half wRgb = w * va2;
                rgbAccum += half3(val.rgb) * wRgb;
                rgbWSum += wRgb;
                half vL = half(luminance(val.rgb));
                minL = min(minL, vL);
                maxL = max(maxL, vL);
            }
            aAccum += va2 * w;
            aWSum += w;
        }
    }

    if (aWSum <= half(1e-4h) || maxA <= half(0.01h)) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    half4 center = (rgbWSum > half(1e-4h))
        ? half4(rgbAccum / rgbWSum, saturate(aAccum / aWSum))
        : half4(0.0h, 0.0h, 0.0h, 0.0h);
    half cLuma = half(luminance(float3(center.rgb)));
    if (minA > half(0.05h) && (maxL - minL) <= max(cLuma * half(0.45h), half(0.12h))) {
        return float4(float3(center.rgb), float(center.a));
    }

    int2 cPx = clamp(int2(floor(uv * float2(hDim))), int2(0, 0), maxH);
    half rgbW = (center.a > half(0.005h)) ? (half(1.15h) * center.a) : half(0.0h);
    half3 rgbSum = center.rgb * rgbW;
    half aSum = center.a * half(1.15h);
    half aW = half(1.15h);
    half3 nAcc = half3(0.0h, 0.0h, 0.0h);
    half nASum = half(0.0h);
    int nCnt = 0;
    const int2 kCross[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int ni = 0; ni < 4; ++ni) {
        int2 hp = clamp(cPx + kCross[ni], int2(0, 0), maxH);
        half4 sGb = halfGbufTex.Load(int3(hp, 0));
        half sZ = abs(sGb.x);
        if (sZ <= 0.005h) continue;
        half dz = abs(sZ - cZ) * invZTol;
        half zW = half(1.0h) / (half(1.0h) + dz * dz);
        half nDot = saturate(dot(hN, sGb.yzw));
        if (nDot < half(0.80h)) continue;
        half geomW = zW * (nDot * nDot);
        float4 val = halfTex.Load(int3(hp, 0));
        half va = saturate(half(val.a));
        if (va > half(0.005h)) {
            half nLuma = half(luminance(val.rgb));
            half lumaDiff = (center.a > half(0.01h)) ? abs(nLuma - cLuma) : half(0.0h);
            half lumaW = half(0.75h) / (half(1.0h) + lumaDiff * half(0.95h));
            if (center.a > half(0.01h) && nLuma > cLuma * half(2.2h) + half(0.35h)) {
                lumaW *= half(0.25h);
            }
            half wr = geomW * lumaW * va;
            rgbSum += half3(val.rgb) * wr;
            rgbW += wr;
            nAcc += half3(val.rgb);
            nASum += va;
            ++nCnt;
        }
        half wa = geomW * half(0.75h);
        aSum += va * wa;
        aW += wa;
    }
    if (rgbW <= half(1e-4h) || aW <= half(1e-4h)) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    half3 outRgb = rgbSum / rgbW;
    half outA = saturate(aSum / aW);
    if (nCnt >= 3) {
        half3 nAvg = nAcc / half(nCnt);
        half nAvgLuma = half(luminance(float3(nAvg)));
        if (cLuma > nAvgLuma * half(1.75h) + half(0.18h) || center.a < half(0.05h)) {
            outRgb = lerp(outRgb, nAvg, half(0.65h));
            outA = max(outA, (nASum / half(nCnt)) * half(0.70h));
        }
    }
    return float4(float3(outRgb), float(outA));
}

float3 evalDuskCompositeCascadePos(
    StructuredBuffer<float4> sMats,
    int ci,
    float3 relPos,
    float3 surfNormal,
    float3 keyDir,
    float ndotl,
    bool isPassThroughVeg,
    bool backlitLeaf,
    bool isSubBlockTop
) {
    float halfM = (ci == 0)
        ? max(metality_shadow_cascade_half_extent(sMats, 0), 12.0f)
        : max(metality_shadow_cascade_half_extent(sMats, 1), 48.0f);
    float texelWorld = (2.0f * halfM) * max(metality_shadow_inv_resolution(sMats), 1.0f / 2048.0f);
    float3 p;
    if (isPassThroughVeg) {
        p = relPos + keyDir * clamp(texelWorld * 2.5f, 0.10f, 0.24f) + float3(0.0f, clamp(texelWorld * 1.5f, 0.06f, 0.14f), 0.0f);
    } else if (backlitLeaf) {
        p = relPos + keyDir * ((ci == 0) ? 0.90f : 0.95f);
    } else {
        float sinT = sqrt(max(1.0f - saturate(ndotl) * saturate(ndotl), 0.0f));
        float nOff = clamp(texelWorld * (0.42f + 0.75f * sinT), 0.012f, 0.075f);
        float kOff = clamp(texelWorld * 0.16f, 0.005f, 0.040f);
        p = relPos + surfNormal * nOff + keyDir * kOff;
    }
    if (isSubBlockTop) {
        p.y += (ci == 0) ? 0.032f : 0.045f;
    }
    return p;
}

float sampleDuskCompositeEdgePcf5(
    MetalityFrame f,
    DepthTexture2D<float> shadowAtlas,
    StructuredBuffer<float4> sMats,
    int ci,
    float3 sampleRelPos,
    float3 surfNormal,
    float ndotl,
    bool useReceiverPlane,
    int tapCount
) {
    float4 row0 = metality_shadow_cascade_row(sMats, ci, 0u);
    float4 row1 = metality_shadow_cascade_row(sMats, ci, 1u);
    float4 row2 = metality_shadow_cascade_row(sMats, ci, 2u);
    float invRes = metality_shadow_inv_resolution(sMats);
    float uScale = 1.0f / max(float(metality_shadow_cascade_count(sMats)), 1.0f);

    float ndcX = dot(row0, float4(sampleRelPos, 1.0f));
    float ndcY = dot(row1, float4(sampleRelPos, 1.0f));
    float zRef = dot(row2, float4(sampleRelPos, 1.0f));
    if (abs(ndcX) >= 0.992f || abs(ndcY) >= 0.992f || zRef <= 0.002f || zRef >= 0.998f) {
        return 1.0f;
    }

    float uLoc = ndcX * 0.5f + 0.5f;
    float vLoc = 0.5f - ndcY * 0.5f;
    float uBase = float(ci) * uScale;
    float cascadeBiasScale = (ci == 0) ? 1.0f : 1.35f;
    float zEps = (0.00012f + 0.00024f * (1.0f - saturate(ndotl))) * cascadeBiasScale;

    float rainF = saturate(f.rainStrength);
    float rainF2 = rainF * rainF;
    float halfM = (ci == 0)
        ? max(metality_shadow_cascade_half_extent(sMats, 0), 12.0f)
        : max(metality_shadow_cascade_half_extent(sMats, 1), 48.0f);
    float invWorldSpan = 1.0f / (2.0f * halfM);
    float stepRad = (ci == 0)
        ? clamp(0.072f * (1.0f + rainF2 * 3.5f) * invWorldSpan, 1.00f * invRes, 1.35f * (1.0f + rainF2 * 2.5f) * invRes)
        : clamp(0.160f * (1.0f + rainF2 * 3.5f) * invWorldSpan, 1.00f * invRes, 1.55f * invRes);
    stepRad *= lerp(lerp(0.62f, 0.90f, rainF2), 1.0f, smoothstep(0.06f, 0.35f, saturate(ndotl)));
    float pad = max(stepRad * 1.15f + 1.5f * invRes, 3.0f * invRes);

    float zHalfM = (ci == 0) ? max(metality_shadow_cascade_z_half_extent(sMats, 0), 60.0f) : max(metality_shadow_cascade_z_half_extent(sMats, 1), 100.0f);
    float nr = dot(surfNormal, row0.xyz) * halfM;
    float nu = dot(surfNormal, row1.xyz) * halfM;
    float nl = max(-dot(surfNormal, row2.xyz) * (2.0f * zHalfM), 0.18f);
    float planeScale = useReceiverPlane ? (halfM / (zHalfM * nl)) : 0.0f;
    float maxTapDz = (2.0f * halfM * stepRad / zHalfM) * 1.25f;

    float visSum = 0.0f;
    if (tapCount >= 9) {
        const float2 kTent9[9] = {
            float2(-1.0f, -1.0f), float2( 0.0f, -1.0f), float2( 1.0f, -1.0f),
            float2(-1.0f,  0.0f), float2( 0.0f,  0.0f), float2( 1.0f,  0.0f),
            float2(-1.0f,  1.0f), float2( 0.0f,  1.0f), float2( 1.0f,  1.0f)
        };
        const float kTentW9[9] = {
            0.0625f, 0.1250f, 0.0625f,
            0.1250f, 0.2500f, 0.1250f,
            0.0625f, 0.1250f, 0.0625f
        };
        for (int i = 0; i < 9; ++i) {
            float2 vo = kTent9[i] * stepRad;
            float uTap = clamp(uLoc + vo.x, pad, 1.0f - pad);
            float vTap = clamp(vLoc + vo.y, pad, 1.0f - pad);
            float dzPlane = clamp(planeScale * (vo.x * nr - vo.y * nu), -maxTapDz, maxTapDz);
            visSum += metality_shadow_cmp_sample(shadowAtlas, float2(uBase + uTap * uScale, vTap), saturate(zRef + dzPlane - zEps)) * kTentW9[i];
        }
        return visSum;
    }

    const float2 kQ5[5] = {
        float2( 0.00f,  0.00f),
        float2( 0.90f,  0.90f),
        float2(-0.90f,  0.90f),
        float2(-0.90f, -0.90f),
        float2( 0.90f, -0.90f)
    };
    const float kW5[5] = { 0.28f, 0.18f, 0.18f, 0.18f, 0.18f };
    for (int i = 0; i < 5; ++i) {
        float2 vo = kQ5[i] * stepRad;
        float uTap = clamp(uLoc + vo.x, pad, 1.0f - pad);
        float vTap = clamp(vLoc + vo.y, pad, 1.0f - pad);
        float dzPlane = clamp(planeScale * (vo.x * nr - vo.y * nu), -maxTapDz, maxTapDz);
        visSum += metality_shadow_cmp_sample(shadowAtlas, float2(uBase + uTap * uScale, vTap), saturate(zRef + dzPlane - zEps)) * kW5[i];
    }
    return visSum;
}

float3 evalSpecularBrdfGgxDusk(float3 nrm, float3 viewDir, float3 lightDir, float roughness, float3 f0) {
    float ndotl = max(dot(nrm, lightDir), 0.0f);
    float ndotv = max(dot(nrm, viewDir), 1e-4f);
    if (ndotl <= 0.0f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 hSum = viewDir + lightDir;
    float hLen2 = dot(hSum, hSum);
    if (hLen2 <= 1e-6f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 halfV = hSum * rsqrt(hLen2);
    float ndoth = saturate(dot(nrm, halfV));
    float vdoth = saturate(dot(viewDir, halfV));
    float a = clamp(roughness * roughness, 0.0012f, 1.0f);
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    float dTerm = a2 / max(METEOR_PI * denom * denom, 1e-5f);
    float k = (roughness + 1.0f);
    float kGeo = (k * k) * 0.125f;
    float gV = ndotv / max(ndotv * (1.0f - kGeo) + kGeo, 1e-4f);
    float gL = ndotl / max(ndotl * (1.0f - kGeo) + kGeo, 1e-4f);
    float3 fresnel = f0 + (float3(1.0f, 1.0f, 1.0f) - f0) * pow(saturate(1.0f - vdoth), 5.0f);
    return (dTerm * gV * gL * fresnel) / max(4.0f * ndotv * ndotl, 1e-4f) * ndotl;
}

float3 applyMeteorUnderwaterFog(MetalityFrame f, MeteorEnvFactors env, float3 colorLin, float3 relPos, float3 worldPos, float dist) {
    if (f.submergedMode != 1) {
        return applyUnderwaterOverlay(f, env, colorLin, relPos, worldPos, dist);
    }
    float clarity = clamp(f.userParams.z, 0.4f, 1.8f);
    float densityScale = clamp(1.38f - clarity * 0.32f, 0.80f, 1.55f);
    float3 uwSigma = float3(0.26f, 0.125f, 0.088f) * densityScale;
    float dClamped = clamp(dist, 0.0f, 48.0f);
    float3 uwTrans = exp(-uwSigma * dClamped);
    float depthBelowSea = max((f.seaLevel - 0.111111f) - worldPos.y, 0.0f);
    float depthDark = lerp(1.0f, 0.42f, smoothstep(1.5f, 14.0f, depthBelowSea));
    float3 dayWaterFog = lerp(float3(0.018f, 0.19f, 0.29f), float3(0.036f, 0.14f, 0.22f), env.sunsetFactor) * depthDark;
    float3 waterFog = lerp(dayWaterFog, float3(0.006f, 0.028f, 0.072f), env.nightFactor) * lerp(1.0f, 0.65f, env.rainFactor);
    return colorLin * uwTrans + waterFog * (float3(1.0f, 1.0f, 1.0f) - uwTrans);
}

float2 duskVogelOffset(int idx, int totalCount, float phi) {
    float r = sqrt((float(idx) + 0.5f) / max(float(totalCount), 1.0f));
    float theta = float(idx) * 2.39996323f + phi;
    return float2(cos(theta), sin(theta)) * r;
}

bool isPrimaryGlassVoxelDusk(StructuredBuffer<uint> vGrid, int3 vOrg, float3 worldPos, float3 rayDir) {
    int3 cIn = int3(floor(worldPos - rayDir * 0.04f)) - vOrg;
    if (inVoxelBounds512Common(cIn)) {
        uint idxIn = voxelLinearIndex512Common(cIn);
        if (metality_voxel_tag(metality_voxel_read_byte(vGrid, idxIn)) == 8u) return true;
    }
    int3 cOut = int3(floor(worldPos + rayDir * 0.02f)) - vOrg;
    if (inVoxelBounds512Common(cOut)) {
        uint idxOut = voxelLinearIndex512Common(cOut);
        if (metality_voxel_tag(metality_voxel_read_byte(vGrid, idxOut)) == 8u) return true;
    }
    return false;
}

float evalDuskWallBlkY(StructuredBuffer<uint> vGrid, int gx, int gz, int eyeGy0, int eyeGy1, float yBlend) {
    if (gx < 0 || gx >= 512 || gz < 0 || gz >= 512) return 0.0f;
    float blk0 = 0.0f;
    if (eyeGy0 >= 0 && eyeGy0 < 128) {
        uint mIdx0 = voxelLinearIndex512Common(int3(gx, eyeGy0, gz));
        uint mTag0 = metality_voxel_tag(metality_voxel_read_byte(vGrid, mIdx0));
        if (isOpaqueShadowVoxelCommon(mTag0) && mTag0 != 2u) blk0 = 1.0f;
    }
    float blk1 = 0.0f;
    if (eyeGy1 >= 0 && eyeGy1 < 128) {
        uint mIdx1 = voxelLinearIndex512Common(int3(gx, eyeGy1, gz));
        uint mTag1 = metality_voxel_tag(metality_voxel_read_byte(vGrid, mIdx1));
        if (isOpaqueShadowVoxelCommon(mTag1) && mTag1 != 2u) blk1 = 1.0f;
    }
    return lerp(blk0, blk1, yBlend);
}

float evalDuskSoftRoofGuarded(StructuredBuffer<uint> vGrid, int3 vOrg, float3 worldPos) {
    float wyThresh = worldPos.y + 0.35f;
    float2 gp = (worldPos.xz - float2(float(vOrg.x), float(vOrg.z))) - float2(0.5f, 0.5f);
    int2 g0 = int2(floor(gp));
    float2 fr = gp - float2(g0);
    int y00 = sampleTopSolidWorldY(vGrid, g0.x, g0.y);
    int y10 = sampleTopSolidWorldY(vGrid, g0.x + 1, g0.y);
    int y01 = sampleTopSolidWorldY(vGrid, g0.x, g0.y + 1);
    int y11 = sampleTopSolidWorldY(vGrid, g0.x + 1, g0.y + 1);
    float o00 = (y00 > -9000 && float(y00) > wyThresh) ? 0.0f : 1.0f;
    float o10 = (y10 > -9000 && float(y10) > wyThresh) ? 0.0f : 1.0f;
    float o01 = (y01 > -9000 && float(y01) > wyThresh) ? 0.0f : 1.0f;
    float o11 = (y11 > -9000 && float(y11) > wyThresh) ? 0.0f : 1.0f;
    if (o00 == o10 && o00 == o01 && o00 == o11) {
        return o00;
    }

    int gxSelf = int(floor(worldPos.x)) - vOrg.x;
    int gzSelf = int(floor(worldPos.z)) - vOrg.z;
    int sx = clamp(gxSelf - g0.x, 0, 1);
    int sz = clamp(gzSelf - g0.y, 0, 1);
    int dxS = (sx == 0) ? 1 : -1;
    int dzS = (sz == 0) ? 1 : -1;
    float oSelf = (sz == 0) ? ((sx == 0) ? o00 : o10) : ((sx == 0) ? o01 : o11);
    float oAdjX = (sz == 0) ? ((sx == 0) ? o10 : o00) : ((sx == 0) ? o11 : o01);
    float oAdjZ = (sz == 0) ? ((sx == 0) ? o01 : o11) : ((sx == 0) ? o00 : o10);
    float oDiag = (sz == 0) ? ((sx == 0) ? o11 : o01) : ((sx == 0) ? o10 : o00);
    if (oSelf < 0.5f && oAdjX < 0.5f && oAdjZ < 0.5f && oDiag > 0.5f) {
        int gy0 = int(floor(wyThresh)) - vOrg.y;
        int gy1 = gy0 + 1;
        float fX = evalDuskWallBlkY(vGrid, gxSelf + dxS, gzSelf, gy0, gy1, 0.5f);
        float fZ = evalDuskWallBlkY(vGrid, gxSelf, gzSelf + dzS, gy0, gy1, 0.5f);
        if (fX >= 0.45f && fZ >= 0.45f) {
            if (sx == 0) {
                if (sz == 0) o11 = 0.0f; else o10 = 0.0f;
            } else {
                if (sz == 0) o01 = 0.0f; else o00 = 0.0f;
            }
        }
    }
    return saturate(lerp(lerp(o00, o10, fr.x), lerp(o01, o11, fr.x), fr.y));
}

[shader("fragment")]
float4 fsDuskWorldComposite(float4 pixelPos : SV_Position) : SV_Target0 {
    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    MeteorDepthSample ds = loadDepthAtUv(sceneDepthTex, uv);
    float depth = ds.depth;
    float3 rawSrgb = sceneColorTex.Load(int3(ds.px, 0)).rgb;
    float3 rawLin = srgbToLinear(rawSrgb);

    bool enableShadows = meteorFeatureShadows(uFrame);
    bool enableWater = meteorFeatureWater(uFrame);
    bool enableRefl = meteorFeatureReflections(uFrame);
    bool enableClouds = meteorFeatureClouds(uFrame);
    bool enableGiAo = meteorFeatureGiAo(uFrame);
    bool enablePbrRain = meteorFeaturePbrRain(uFrame);

    // Compute hardware quad derivatives in uniform control flow BEFORE any water/sky early returns
    float rawLumaCenter = luminance(rawSrgb);
    float microGradX = enablePbrRain ? ddx(rawLumaCenter) : 0.0f;
    float microGradY = enablePbrRain ? ddy(rawLumaCenter) : 0.0f;
    float quadDepthJump = max(abs(ddx(depth)), abs(ddy(depth)));

    MeteorEnvFactors env = analyzeMeteorEnv(uFrame);
    float3 rayDir = reconstructSkyWorldDir(uFrame, ds.centerUv);
    float3 camPos = uFrame.camWorldPos.xyz;
    int3 vOrg = uFrame.voxelOrigin.xyz;
    bool isSky = isSkyDepth(depth);

    float3 viewPos = isSky ? float3(0.0f, 0.0f, 0.0f) : reconstructViewPos(uFrame, ds.centerUv, depth);
    float3 relPos = isSky ? (rayDir * 280.0f) : mul(uFrame.invViewRot, float4(viewPos, 0.0f)).xyz;
    float3 quadDx = enablePbrRain ? ddx(relPos) : float3(0.0f, 0.0f, 0.0f);
    float3 quadDy = enablePbrRain ? ddy(relPos) : float3(0.0f, 0.0f, 0.0f);
    float3 worldPos = camPos + relPos;
    float terrainT = isSky ? 1e6f : length(viewPos);

    float3 sunDir = normalize(uFrame.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 keyDir = sunDir;
    if (sunDir.y < -0.05f && uFrame.dimensionId == 0) {
        keyDir = normalize(uFrame.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    } else if (uFrame.dimensionId == 1) {
        keyDir = getMeteorBlackHoleDir();
    }

    float3 directCol = evalMeteorDirectLight(uFrame, env);

    float highlightBoost = clamp(uFrame.lightingParams.x, 0.4f, 2.5f);
    float shadowDepth = clamp(uFrame.lightingParams.y, 0.5f, 2.0f);
    float emissiveScale = clamp(uFrame.lightingParams.z, 0.0f, 3.0f);
    float hazeScale = clamp(uFrame.lightingParams.w, 0.0f, 2.5f);
    float waveHeightScale = clamp(uFrame.surfaceParams.x, 0.0f, 2.5f);
    float rippleStrength = clamp(uFrame.surfaceParams.y, 0.0f, 2.5f);
    float specularStrength = clamp(uFrame.surfaceParams.z, 0.0f, 2.5f);
    float reflectionStrength = clamp(uFrame.surfaceParams.w, 0.0f, 2.5f);
    float claritySetting = clamp(uFrame.userParams.z, 0.4f, 1.8f);

    // -------------------------------------------------------------------------
    // 1. Unified 512x128x512 Analytical + Voxel Water Surface Detection
    // -------------------------------------------------------------------------
    bool isWater = false;
    bool underwaterCeiling = false;
    bool isWaterfallFace = false;
    float tWater = 1e6f;
    float3 waterGeoNormal = float3(0.0f, 1.0f, 0.0f);
    float2 waterFlowVec = float2(0.0f, 0.0f);

    float seaSurfaceY = uFrame.seaLevel - 0.111111f;
    int seaBlockY = int(floor(uFrame.seaLevel)) - 1;
    bool canSampleVoxels = ((uFrame.voxelOrigin.w & 1) != 0);
    bool has3dWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & 2) != 0);
    bool hasWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & (2 | 8)) != 0);
    bool hasStainedGlass = canSampleVoxels && ((uFrame.voxelOrigin.w & 4) != 0);

    if (metality_spec_is_submerged(uFrame.submergedMode) && uFrame.dimensionId != -1 && uFrame.submergedMode == 1 && rayDir.y > 0.005f) {
        float ceilY = seaSurfaceY;
        if (canSampleVoxels) {
            int3 startCell = int3(floor(camPos)) - vOrg;
            for (int upStep = 0; upStep <= 16; ++upStep) {
                int3 probe = int3(startCell.x, startCell.y + upStep, startCell.z);
                int3 probeAbove = int3(startCell.x, startCell.y + upStep + 1, startCell.z);
                if (!inVoxelBounds512Common(probe)) break;
                uint idxP = voxelLinearIndex512Common(probe);
                uint bP = metality_voxel_read_byte(voxelGrid, idxP);
                if (metality_voxel_tag(bP) == 3u && inVoxelBounds512Common(probeAbove)) {
                    uint idxA = voxelLinearIndex512Common(probeAbove);
                    uint bA = metality_voxel_read_byte(voxelGrid, idxA);
                    if (metality_voxel_tag(bA) != 3u) {
                        ceilY = float(int(floor(camPos.y)) + upStep) + 0.888f;
                        break;
                    }
                }
            }
        }
        if (camPos.y < ceilY - 0.01f) {
            float tCeil = (ceilY - camPos.y) / max(rayDir.y, 1e-4f);
            if (tCeil > 0.02f && tCeil < terrainT - 0.01f && tCeil < 160.0f) {
                isWater = true;
                underwaterCeiling = true;
                tWater = tCeil;
                waterGeoNormal = float3(0.0f, -1.0f, 0.0f);
            }
        }
    }

    int2 hDim = max(metality_tex_size(duskLightingFiltered), int2(1, 1));
    int2 maxH = hDim - int2(1, 1);
    float2 fCoord = ds.centerUv * float2(hDim) - 0.5f;
    int2 i0 = int2(floor(fCoord));
    float2 fr = fCoord - float2(i0);
    int2 p00 = clamp(i0, int2(0, 0), maxH);
    int2 p10 = clamp(i0 + int2(1, 0), int2(0, 0), maxH);
    int2 p01 = clamp(i0 + int2(0, 1), int2(0, 0), maxH);
    int2 p11 = clamp(i0 + int2(1, 1), int2(0, 0), maxH);
    bool loadHalfGbuf = hasWaterVoxels || !isSky;
    half4 g00 = loadHalfGbuf ? duskHalfGbuf.Load(int3(p00, 0)) : half4(0.0h);
    half4 g10 = loadHalfGbuf ? duskHalfGbuf.Load(int3(p10, 0)) : half4(0.0h);
    half4 g01 = loadHalfGbuf ? duskHalfGbuf.Load(int3(p01, 0)) : half4(0.0h);
    half4 g11 = loadHalfGbuf ? duskHalfGbuf.Load(int3(p11, 0)) : half4(0.0h);

    bool checkWater = enableWater && hasWaterVoxels && uFrame.submergedMode == 0;
    if (checkWater) {
        bool wHint = (g00.x < 0.0h || g10.x < 0.0h || g01.x < 0.0h || g11.x < 0.0h);
        if (!wHint) {
            if ((isSky || abs(worldPos.y - seaSurfaceY) < 8.0f || abs(g00.x - g11.x) > 0.35h || abs(g10.x - g01.x) > 0.35h) &&
                rayOverlapsWaterYBounds(uFrame, camPos.y, worldPos.y, rayDir, isSky)) {
                wHint = (duskHalfGbuf.Load(int3(clamp(i0 + int2(-1, -1), int2(0, 0), maxH), 0)).x < 0.0h)
                     || (duskHalfGbuf.Load(int3(clamp(i0 + int2( 2, -1), int2(0, 0), maxH), 0)).x < 0.0h)
                     || (duskHalfGbuf.Load(int3(clamp(i0 + int2(-1,  2), int2(0, 0), maxH), 0)).x < 0.0h)
                     || (duskHalfGbuf.Load(int3(clamp(i0 + int2( 2,  2), int2(0, 0), maxH), 0)).x < 0.0h);
            }
        }
        checkWater = wHint;
    }

    if (!isWater && checkWater) {
        int glassState = (isSky || !canSampleVoxels) ? 0 : -1;
        bool waterRayBlocked = false;
        if (uFrame.dimensionId == 0 && camPos.y > seaSurfaceY + 0.01f && rayDir.y < -0.0005f) {
            float tSea = (seaSurfaceY - camPos.y) / rayDir.y;
            if (tSea > 0.04f && tSea < terrainT - 0.004f) {
                if (glassState < 0) {
                    glassState = isPrimaryGlassVoxelDusk(voxelGrid, vOrg, worldPos, rayDir) ? 1 : 0;
                }
                if (glassState == 0) {
                    float3 seaHitProbe = camPos + rayDir * tSea - float3(0.0f, 0.08f, 0.0f);
                    int3 vcSea = int3(floor(seaHitProbe)) - vOrg;
                    if (has3dWaterVoxels && inVoxelBounds512Common(vcSea)) {
                        uint idxSea = voxelLinearIndex512Common(vcSea);
                        uint bSea = metality_voxel_read_byte(voxelGrid, idxSea);
                        uint tagSea = metality_voxel_tag(bSea);
                        uint subSea = metality_voxel_sub(bSea);
                        if (tagSea == 3u && (subSea == 8u || subSea == 0u || subSea >= 9u)) {
                            int3 vcAbove = vcSea + int3(0, 1, 0);
                            uint tagAbove = 0u;
                            if (inVoxelBounds512Common(vcAbove)) {
                                uint idxA = voxelLinearIndex512Common(vcAbove);
                                tagAbove = metality_voxel_tag(metality_voxel_read_byte(voxelGrid, idxA));
                            }
                            if (tagAbove != 3u) {
                                isWater = true;
                                tWater = tSea;
                                waterGeoNormal = float3(0.0f, 1.0f, 0.0f);
                            }
                        }
                    } else if (isFarOrHighSeaWaterAt(voxelGrid, vOrg, seaHitProbe, seaBlockY)) {
                        isWater = true;
                        tWater = tSea;
                        waterGeoNormal = float3(0.0f, 1.0f, 0.0f);
                    }
                }
            }
        }

        bool hasElevatedWaterAboveSea = (uFrame.dimensionId != 0) ||
            ((uint(uFrame.voxelOrigin.w) & 0x80u) == 0u) ||
            ((int((uint(uFrame.voxelOrigin.w) >> 19u) & 0x7FFu) - 512) > seaBlockY);
        bool runWaterDda = !isWater;
        if (isSky && !isWater) {
            WaterYBounds wbSky = decodeWaterYBounds(uFrame.voxelOrigin.w);
            runWaterDda = hasElevatedWaterAboveSea &&
                (!wbSky.valid || (rayDir.y < -0.0005f && camPos.y > wbSky.yMin) || (rayDir.y <= 0.02f && camPos.y < wbSky.yMax));
        }
        if (isWater && enableWater && hasElevatedWaterAboveSea && camPos.y > float(seaBlockY) + 1.02f) {
            float3 seaHitPos = camPos + rayDir * tWater;
            int tw0 = sampleTopWaterWorldY(voxelGrid, vOrg, int2(floor(camPos.xz)));
            int tw1 = sampleTopWaterWorldY(voxelGrid, vOrg, int2(floor(seaHitPos.xz)));
            int tw2 = sampleTopWaterWorldY(voxelGrid, vOrg, int2(floor(lerp(camPos.xz, seaHitPos.xz, 0.33f))));
            int tw3 = sampleTopWaterWorldY(voxelGrid, vOrg, int2(floor(lerp(camPos.xz, seaHitPos.xz, 0.67f))));
            runWaterDda = (max(max(tw0, tw1), max(tw2, tw3)) > seaBlockY);
        }
        if (runWaterDda && has3dWaterVoxels) {
            float ddaMaxT = isWater
                ? min(tWater, max((float(seaBlockY) + 0.98f - camPos.y) / min(rayDir.y, -0.0005f), 0.04f))
                : (isSky ? 160.0f : min(terrainT, 160.0f));
            float ddaEndY = isWater ? (camPos.y + rayDir.y * ddaMaxT) : worldPos.y;
            if (ddaMaxT > 0.045f && rayOverlapsWaterYBounds(uFrame, camPos.y, ddaEndY, rayDir, isSky && !isWater)) {
                WaterDdaHit wh = traceWaterMacroDda(voxelGrid, vOrg, camPos, rayDir, 0.04f, ddaMaxT, uFrame.voxelOrigin.w);
                if (wh.hit) {
                    isWater = true;
                    isWaterfallFace = wh.isVertical;
                    tWater = wh.t;
                    waterGeoNormal = wh.nrm;
                    waterFlowVec = wh.flowVec;
                } else if (wh.blocked) {
                    isWater = false;
                    waterRayBlocked = true;
                }
            }
        }
        if (!isWater && !waterRayBlocked && !isSky && uFrame.dimensionId == 0 && rayDir.y < -0.0005f) {
            int twY = sampleTopWaterWorldY(voxelGrid, vOrg, int2(floor(worldPos.xz)));
            if (twY > -9000 && float(twY) + 0.888f > worldPos.y + 0.05f && camPos.y > float(twY) + 0.90f) {
                float lakeSurfY = float(twY) + 0.888f;
                float tLake = (lakeSurfY - camPos.y) / rayDir.y;
                if (tLake > 0.04f && tLake < terrainT - 0.015f) {
                    if (glassState < 0) {
                        glassState = isPrimaryGlassVoxelDusk(voxelGrid, vOrg, worldPos, rayDir) ? 1 : 0;
                    }
                    float3 lakeHit = camPos + rayDir * tLake;
                    if (glassState == 0 && !inVoxelBounds512Common(int3(floor(lakeHit)) - vOrg)) {
                        int2 lakeXZ = int2(floor(lakeHit.xz));
                        int twHit = sampleTopWaterWorldY(voxelGrid, vOrg, lakeXZ);
                        int topOpHit = sampleTopOpaqueWorldY(voxelGrid, lakeXZ.x - vOrg.x, lakeXZ.y - vOrg.z);
                        if (twHit > -9000 && abs(twHit - twY) <= 1 && topOpHit <= twHit + 1) {
                            isWater = true;
                            tWater = tLake;
                            waterGeoNormal = float3(0.0f, 1.0f, 0.0f);
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Render 3D Rippled Liquid Water (PCSS Caustics + Binary-Refined SSR + Snell's Window)
    // -------------------------------------------------------------------------
    if (isWater) {
        if (!enableWater) {
            // Ultra-fast LOW-mode Beer-Lambert water (no waves/refraction/caustics/SSR/point-spec; zero chunk-reload on profile toggle)
            float3 surfRelLow = rayDir * tWater;
            float3 surfWorldLow = camPos + surfRelLow;
            float waterThicknessLow = isSky ? 18.0f : clamp(terrainT - tWater, 0.04f, 48.0f);
            if (metality_spec_is_submerged(uFrame.submergedMode) && underwaterCeiling) {
                float cosULow = clamp(dot(-rayDir, waterGeoNormal), 0.0f, 1.0f);
                float3 refrSkyDirLow = normalize(float3(rayDir.x * 1.25f, max(rayDir.y * 0.85f, 0.04f), rayDir.z * 1.25f));
                float3 aboveBgLow = isSky
                    ? ((uFrame.dimensionId == 0) ? float3(sampleSkyLut(skyViewLut, refrSkyDirLow)) : evalDimensionSkyFast(refrSkyDirLow, uFrame, env, false))
                    : (rawLin * 1.15f);
                float snellWinLow = smoothstep(0.60f, 0.78f, cosULow);
                float3 tirLow = float3(0.016f, 0.135f, 0.215f)
                              * lerp(1.0f, 0.12f, env.nightFactor) * lerp(1.0f, 0.62f, env.rainFactor);
                float3 ceilColLow = lerp(tirLow, aboveBgLow * float3(0.78f, 0.94f, 0.99f), snellWinLow);
                ceilColLow = applyMeteorUnderwaterFog(uFrame, env, ceilColLow, surfRelLow, surfWorldLow, tWater);
                return float4(max(ceilColLow, float3(0.0f, 0.0f, 0.0f)), 1.0f);
            }
            float waterDepthYLow = isSky ? 12.0f : max(surfWorldLow.y - worldPos.y, 0.04f);
            bool caveBlockedLow = metality_spec_is_overworld(uFrame.dimensionId) && canSampleVoxels && isColumnSkyBlockedFast(voxelGrid, vOrg, surfWorldLow);
            float surfSkyVisLow = caveBlockedLow ? 0.22f : 1.0f;
            float3 openWaterGiLow = evalDirectionalSkyIrradiance(waterGeoNormal, uFrame, env) * 0.65f;
            float surfSunVisLow = (caveBlockedLow ? 0.0f : 1.0f) * smoothstep(-0.02f, 0.12f, keyDir.y);
            float3 waterIllumLow = directCol * surfSunVisLow * (0.40f + 0.60f * max(keyDir.y, 0.0f)) * (1.0f - env.nightFactor * 0.90f)
                                 + openWaterGiLow * surfSkyVisLow * 1.15f + float3(0.008f, 0.012f, 0.018f);
            float wetMaskLow = smoothstep(0.02f, 0.12f, waterDepthYLow);
            float3 seabedColLow = isSky
                ? float3(0.008f, 0.025f, 0.06f)
                : (rawLin * lerp(float3(1.0f, 1.0f, 1.0f), float3(0.74f, 0.77f, 0.80f), wetMaskLow)
                    * (directCol * surfSunVisLow * max(keyDir.y, 0.0f) * (1.0f - env.nightFactor * 0.90f)
                        + openWaterGiLow * surfSkyVisLow * 1.15f + float3(0.008f, 0.012f, 0.018f)));
            float clarityScaleLow = clamp(1.52f - claritySetting * 0.42f, 0.85f, 1.80f);
            float3 sigmaExtLow = float3(0.68f, 0.36f, 0.25f) * clarityScaleLow;
            float effThickLow = isWaterfallFace ? (waterThicknessLow * 0.95f + 0.18f) : lerp(waterDepthYLow, waterThicknessLow, 0.52f);
            float3 transLow = exp(-sigmaExtLow * effThickLow);
            float depthBlendLow = smoothstep(0.25f, 4.20f, isWaterfallFace ? waterThicknessLow : waterDepthYLow);
            float3 waterLightFactorLow = (waterIllumLow * 0.32f + float3(0.008f, 0.015f, 0.025f)) * lerp(1.0f, 0.60f, env.rainFactor);
            float3 waterScatterLow = lerp(float3(0.048f, 0.34f, 0.42f), float3(0.014f, 0.105f, 0.24f), depthBlendLow) * waterLightFactorLow;
            if (isWaterfallFace) {
                float3 aerateLow = float3(0.14f, 0.54f, 0.64f) * (waterIllumLow * 0.35f + float3(0.012f, 0.024f, 0.032f)) * lerp(1.0f, 0.60f, env.rainFactor);
                waterScatterLow = lerp(waterScatterLow, aerateLow, 0.35f);
            }
            waterScatterLow = lerp(waterScatterLow, waterScatterLow * float3(1.42f, 0.84f, 0.44f), saturate(env.sunsetFactor * 0.78f + env.goldenFactor * 0.40f));
            float shoreFadeLow = smoothstep(0.02f, 0.35f, waterThicknessLow);
            float deepTurbLow = smoothstep(1.6f, 6.5f, effThickLow);
            float bodyVeilLow = isWaterfallFace
                ? (0.16f + 0.18f * (1.0f - exp(-effThickLow * 0.72f)))
                : ((0.30f * (1.0f - exp(-effThickLow * 0.90f)) + 0.42f * deepTurbLow) * shoreFadeLow);
            float3 bodyColLow = seabedColLow * transLow * (1.0f - bodyVeilLow) + waterScatterLow * (1.0f - transLow * (1.0f - bodyVeilLow));
            float3 reflDirLow = reflect(rayDir, waterGeoNormal);
            if (!isWaterfallFace && reflDirLow.y < 0.02f) {
                reflDirLow = normalize(float3(reflDirLow.x, 0.02f, reflDirLow.z));
            }
            float3 skyReflLow = caveBlockedLow
                ? (openWaterGiLow * 0.22f + float3(0.008f, 0.014f, 0.022f))
                : (metality_spec_is_overworld(uFrame.dimensionId) ? float3(sampleSkyLut(skyViewLut, reflDirLow)) : evalDimensionSkyFast(reflDirLow, uFrame, env, false));
            if (!isWaterfallFace && !caveBlockedLow && uFrame.dimensionId == 0) {
                float grazingHorizonLow = smoothstep(0.14f, 0.01f, reflDirLow.y) * smoothstep(18.0f, 65.0f, tWater);
                skyReflLow *= lerp(float3(1.0f, 1.0f, 1.0f), float3(0.76f, 0.82f, 0.90f), grazingHorizonLow * (1.0f - env.sunsetFactor * 0.65f));
            }
            float cosVLow = saturate(dot(-rayDir, waterGeoNormal));
            float shoreReflFadeLow = isWaterfallFace ? 1.0f : smoothstep(0.01f, 0.18f, waterThicknessLow);
            float fresnelLow = clamp(0.055f + 0.78f * pow(saturate(1.0f - cosVLow), 4.6f), 0.07f, 0.78f) * shoreReflFadeLow;
            float3 waterLitLow = lerp(bodyColLow, skyReflLow, fresnelLow);
            float fogDistLow = max(tWater - 44.0f, 0.0f);
            float fogLow = clamp(1.0f - exp(-fogDistLow * (0.00125f + env.rainFactor * 0.0022f) * hazeScale), 0.0f, 0.72f);
            float horizDistLow = length(surfRelLow.xz);
            float horizonFadeLow = smoothstep(0.55f, 0.06f, abs(rayDir.y)) * smoothstep(lerp(76.0f, 58.0f, env.nightFactor), lerp(136.0f, 112.0f, env.nightFactor), horizDistLow);
            float totalFogLow = saturate(max(fogLow, horizonFadeLow));
            if (totalFogLow > 1e-4f) {
                float3 airDirLow = normalize(float3(rayDir.x, max(rayDir.y, -0.02f), rayDir.z));
                float3 midAirLow = (uFrame.dimensionId == 0) ? evalOverworldHorizonFogColor(airDirLow, skyViewLut, uFrame, env) : float3(0.003f, 0.005f, 0.008f);
                float3 exactSkyLow = (uFrame.dimensionId == 0) ? evalOverworldHorizonFogColor(rayDir, skyViewLut, uFrame, env) : float3(0.003f, 0.005f, 0.008f);
                float3 skyFogLow = lerp(midAirLow, exactSkyLow, horizonFadeLow);
                float3 airColLow = caveBlockedLow ? float3(0.003f, 0.005f, 0.008f) : skyFogLow;
                waterLitLow = lerp(waterLitLow, airColLow, totalFogLow);
            }
            return float4(max(waterLitLow, float3(0.0f, 0.0f, 0.0f)), 1.0f);
        }

        float3 surfRel = rayDir * tWater;
        float3 surfWorld = camPos + surfRel;
        float ndotvGeo = clamp(abs(dot(-rayDir, waterGeoNormal)), 0.05f, 1.0f);

        float4 waveData = isWaterfallFace
            ? evalMeteorWaterfallWaves((abs(waterGeoNormal.x) > 0.5f) ? surfWorld.zy : surfWorld.xy, uFrame.timeSeconds, tWater, waveHeightScale)
            : ((length(waterFlowVec) > 0.08f)
                ? evalMeteorFlowingWaves(surfWorld.xz, waterFlowVec, uFrame.timeSeconds, tWater, ndotvGeo, waveHeightScale)
                : evalMeteorWaterWaves(surfWorld.xz, uFrame.timeSeconds, tWater, ndotvGeo, waveHeightScale));

        float2 rippleGrad = float2(0.0f, 0.0f);
        float rippleFoam = 0.0f;
        if (!isWaterfallFace && rippleStrength > 0.01f && tWater < 32.0f) {
            uint rippleCount = min(uint(waterRipples[0].x + 0.5f), 16u);
            for (uint ri = 0u; ri < rippleCount; ++ri) {
                float4 rPosAge = waterRipples[1u + ri * 2u];
                if (abs(surfRel.y - rPosAge.y) < 1.6f) {
                    float4 rDirAmpKind = waterRipples[2u + ri * 2u];
                    float4 rc = evalRippleContribution(surfRel.xz, rPosAge, rDirAmpKind);
                    rippleGrad += rc.xy * rippleStrength;
                    rippleFoam = max(rippleFoam, rc.w * rippleStrength);
                }
            }
        }

        float3 waveNrm = waveData.xyz;
        if (underwaterCeiling) {
            waveNrm = normalize(float3(waveData.x - rippleGrad.x, -max(abs(waveData.y), 0.22f), waveData.z - rippleGrad.y));
        } else if (isWaterfallFace) {
            float3 wTangent = abs(waterGeoNormal.x) > 0.5f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
            waveNrm = normalize(waterGeoNormal + wTangent * waveData.x + float3(0.0f, waveData.y, 0.0f));
        } else {
            waveNrm = normalize(waterGeoNormal + float3(waveData.x - rippleGrad.x, 0.0f, waveData.z - rippleGrad.y));
        }

        float waterThickness = isSky ? 18.0f : clamp(terrainT - tWater, 0.04f, 48.0f);

        if (underwaterCeiling) {
            float cosU = clamp(dot(-rayDir, waveNrm), 0.0f, 1.0f);
            float3 refrSkyDir = normalize(float3(rayDir.x * 1.25f + waveNrm.x * 0.45f, max(rayDir.y * 0.85f, 0.04f), rayDir.z * 1.25f + waveNrm.z * 0.45f));
            float3 aboveBg = isSky
                ? ((uFrame.dimensionId == 0)
                    ? float3(sampleSkyLut(enableClouds ? skyReflLut : skyViewLut, refrSkyDir))
                    : evalDimensionSkyFast(refrSkyDir, uFrame, env, false))
                : (rawLin * 1.15f);
            float snellWindow = smoothstep(0.60f, 0.78f, cosU);

            float3 tirReflDir = reflect(rayDir, waveNrm);
            float horizFactor = pow(clamp(1.0f - abs(tirReflDir.y), 0.0f, 1.0f), 1.35f);
            float2 lightDirXZ = normalize(sunDir.xz + float2(0.18f, 0.12f));
            float2 viewDirXZ = normalize(rayDir.xz + float2(1e-4f, 0.0f));
            float slopeLight = dot(waveNrm.xz, lightDirXZ) * 3.2f + dot(waveNrm.xz, viewDirXZ) * 2.4f;
            float waveSlopeCatch = clamp(0.5f + slopeLight + waveData.w * 4.2f, 0.0f, 1.0f);
            float distFadeU = exp(-tWater * 0.045f);

            float3 deepTir = float3(0.008f, 0.075f, 0.145f);
            float3 brightTir = float3(0.032f, 0.245f, 0.340f);
            float3 tirBase = lerp(deepTir, brightTir, clamp(horizFactor * 0.55f + waveSlopeCatch * 0.50f * distFadeU, 0.0f, 1.0f));
            tirBase = lerp(tirBase, tirBase * float3(1.18f, 0.80f, 0.62f), env.sunsetFactor * 0.55f);
            tirBase *= lerp(1.0f, 0.12f, env.nightFactor) * lerp(1.0f, 0.62f, env.rainFactor);

            float cr = (cosU - 0.67f) * 9.5f;
            float criticalRim = exp(-(cr * cr)) * distFadeU;
            float3 rimTint = lerp(float3(0.28f, 0.66f, 0.78f), float3(0.75f, 0.48f, 0.30f), env.sunsetFactor * 0.65f)
                           * lerp(1.0f, 0.10f, env.nightFactor) * (1.0f - env.rainFactor * 0.65f);
            float3 tirColor = tirBase + rimTint * criticalRim * (0.35f + 0.65f * waveSlopeCatch) * 0.42f;

            float3 transmitted = aboveBg * float3(0.78f, 0.94f, 0.99f);
            float sunThrough = pow(max(dot(refrSkyDir, sunDir), 0.0f), 96.0f) * (1.0f - env.nightFactor) * (1.0f - env.rainFactor * 0.85f);
            transmitted += directCol * sunThrough * 0.45f * highlightBoost;

            float3 ceilCol = lerp(tirColor, transmitted, snellWindow);
            ceilCol = applyMeteorUnderwaterFog(uFrame, env, ceilCol, surfRel, surfWorld, tWater);
            return float4(max(ceilCol, float3(0.0f, 0.0f, 0.0f)), 1.0f);
        }

        float2 refrUv = uv;
        float3 refrLin = rawLin;
        float3 refrWorld = worldPos;
        bool refrIsSky = isSky;
        float rawWaterDepthY = isSky ? 12.0f : max(surfWorld.y - worldPos.y, 0.04f);
        if (!isSky && !isWaterfallFace && !(rawWaterDepthY > 12.0f && tWater > 24.0f)) {
            float refrScale = clamp(waterThickness * 0.12f, 0.025f, 0.18f)
                            * smoothstep(0.03f, 0.22f, waterThickness)
                            * clamp(14.0f / max(tWater, 4.0f), 0.30f, 1.0f);
            if (refrScale > 1e-4f) {
                float3 probeRel = lerp(surfRel, relPos, 0.45f) + float3(waveNrm.x, 0.0f, waveNrm.z) * refrScale;
                float2 candUv = worldToScreenUv(uFrame, probeRel);
                if (candUv.x > 0.002f && candUv.x < 0.998f && candUv.y > 0.002f && candUv.y < 0.998f) {
                    float candD = sceneDepthTex.SampleLevel(metality_nearest_clamp, candUv, 0.0f).r;
                    if (!isSkyDepth(candD)) {
                        float3 candRel = reconstructRelWorldPos(uFrame, candUv, candD);
                        float candT = length(candRel);
                        float3 candW = camPos + candRel;
                        if (candW.y < surfWorld.y - 0.01f && abs(candT - terrainT) <= max(0.35f, waterThickness * 0.45f)) {
                            refrUv = candUv;
                            refrLin = srgbToLinear(sceneColorTex.SampleLevel(metality_nearest_clamp, candUv, 0.0f).rgb);
                            refrWorld = candW;
                            refrIsSky = false;
                        }
                    }
                }
            }
        } else if (isWaterfallFace && !isSky) {
            float2 wfUv = clamp(uv + float2(waveData.x, waveData.y) * 0.012f, float2(0.002f), float2(0.998f));
            float wfD = sceneDepthTex.SampleLevel(metality_nearest_clamp, wfUv, 0.0f).r;
            if (!isSkyDepth(wfD)) {
                float3 wfRel = reconstructRelWorldPos(uFrame, wfUv, wfD);
                if (length(wfRel) >= tWater + 0.04f && length(wfRel) >= terrainT - 0.15f) {
                    refrUv = wfUv;
                    refrLin = srgbToLinear(sceneColorTex.SampleLevel(metality_nearest_clamp, wfUv, 0.0f).rgb);
                    refrWorld = camPos + wfRel;
                    refrIsSky = false;
                }
            }
        }

        float refrThickness = refrIsSky ? 18.0f : clamp(length(refrWorld - surfWorld), 0.04f, 48.0f);
        float waterDepthY = refrIsSky ? 12.0f : max(surfWorld.y - refrWorld.y, 0.04f);

        float surfSkyVis = (uFrame.dimensionId == 0 && canSampleVoxels)
            ? evalWaterSurfaceSkyVisFast(voxelGrid, vOrg, surfWorld, tWater)
            : 1.0f;
        float surfSunShadow = (uFrame.dimensionId == 0 && canSampleVoxels)
            ? evalWaterSurfaceSunShadowFast(voxelGrid, vOrg, surfWorld, keyDir, tWater)
            : 1.0f;
        float3 openWaterGi = evalDirectionalSkyIrradiance(waveNrm, uFrame, env) * 0.65f;

        float3 seabedCol;
        float3 seabedNrm = float3(0.0f, 1.0f, 0.0f);
        float sunVisW = isSky ? 0.65f : 0.0f;
        float3 caveGiW = float3(0.0f, 0.0f, 0.0f);
        if (refrIsSky) {
            seabedCol = float3(0.008f, 0.025f, 0.06f);
        } else if (waterDepthY > 7.5f && surfSkyVis > 0.15f) {
            // P1 Deep-Ocean Seabed Skip: Beer-Lambert extinction hides >97% of deep seabed; avoid normal + bilateral GI loads
            sunVisW = surfSkyVis * surfSunShadow;
            caveGiW = openWaterGi * surfSkyVis;
            float3 seaDirect = directCol * sunVisW * max(keyDir.y, 0.0f) * (1.0f - env.nightFactor * 0.9f);
            seabedCol = refrLin * float3(0.74f, 0.77f, 0.80f) * (seaDirect + caveGiW * 1.15f);
        } else {
            seabedNrm = reconstructFastNormal(uFrame, refrUv, refrWorld - camPos, sceneDepthTex);
            float4 seabedGi = sampleHalfResBilateral(duskLightingFiltered, duskHalfGbuf, sceneDepthTex, uFrame, refrUv, refrWorld - camPos, seabedNrm, true);
            sunVisW = clamp(seabedGi.a, 0.0f, 1.0f);
            caveGiW = seabedGi.rgb;
            bool isSubmergedVeg = false;
            // V9b: 2-ALU chroma guard prevents blue SuspendedParticle (0.4, 0.4, 0.7) from triggering submerged vegetation HDR boost
            if (canSampleVoxels && abs(seabedNrm.y) < 0.78f && refrLin.g >= refrLin.b * 0.85f) {
                uint rvIn = sampleVoxelTag(voxelGrid, int3(floor(refrWorld - seabedNrm * 0.04f)) - vOrg);
                uint rvOut = sampleVoxelTag(voxelGrid, int3(floor(refrWorld + seabedNrm * 0.04f)) - vOrg);
                isSubmergedVeg = (rvIn == 3u && rvOut == 3u);
            }
            if (isSubmergedVeg) {
                float seaWrap = 0.45f + 0.55f * abs(dot(seabedNrm, keyDir));
                float vegSunVis = max(sunVisW, surfSkyVis * surfSunShadow * 0.80f);
                float3 seaDirect = directCol * vegSunVis * seaWrap * (1.0f - env.nightFactor * 0.9f);
                float3 vegGi = max(seabedGi.rgb, openWaterGi * surfSkyVis * 0.65f);
                seabedCol = refrLin * (seaDirect + vegGi * 1.15f);
            } else {
                float topFaceAtten = pow(saturate(seabedNrm.y * 0.85f + 0.15f), 1.6f);
                float causticVis = (1.0f - env.nightFactor * 0.92f) * (1.0f - env.rainFactor * 0.78f) * smoothstep(0.08f, 0.34f, sunDir.y) * sunVisW;
                float shallowCausticFade = smoothstep(0.08f, 0.55f, waterDepthY);
                float causticWeight = isWaterfallFace ? 0.0f : (exp(-waterDepthY * 0.20f) * shallowCausticFade * causticVis * topFaceAtten);
                float caustic = 0.0f;
                if (causticWeight > 0.015f && tWater < 48.0f) {
                    float2 cCoord = refrWorld.xz + refrWorld.y * 0.22f + waterDepthY * sunDir.xz * 0.45f;
                    caustic = evalFastWaterCaustic(cCoord + waveNrm.xz * 0.22f, uFrame.timeSeconds) * causticWeight;
                }
                float seaWrap = 0.18f * max(keyDir.y, 0.0f) + 0.82f * max(dot(seabedNrm, keyDir), 0.0f);
                float3 seaDirect = directCol * sunVisW * seaWrap * (1.0f - env.nightFactor * 0.9f);
                float3 bedGi = lerp(max(seabedGi.rgb, openWaterGi * surfSkyVis * 0.45f), seabedGi.rgb, smoothstep(0.15f, 0.55f, seabedNrm.y));
                // V6a: Physical ~24% wet-seabed darkening under water film + visible sunlit shallow caustics
                float wetMask = smoothstep(0.02f, 0.12f, waterDepthY);
                float3 wetBedAlb = refrLin * lerp(float3(1.0f, 1.0f, 1.0f), float3(0.74f, 0.77f, 0.80f), wetMask);
                seabedCol = wetBedAlb * (seaDirect + bedGi * 1.15f + caustic * directCol * float3(0.45f, 0.92f, 1.0f) * 0.28f * highlightBoost);
            }
        }

        if (!refrIsSky && seabedNrm.y > 0.55f && waterThickness < 4.5f) {
            float flatShallowW = smoothstep(0.55f, 0.85f, seabedNrm.y) * (1.0f - smoothstep(1.2f, 4.5f, waterThickness));
            surfSunShadow = lerp(surfSunShadow, min(surfSunShadow, sunVisW), flatShallowW);
        }
        float surfSunVis = surfSkyVis * surfSunShadow * smoothstep(-0.02f, 0.12f, keyDir.y);
        float3 surfGiW = lerp(caveGiW, max(caveGiW, openWaterGi * surfSkyVis), surfSkyVis);

        float3 waterIllum = directCol * surfSunVis * (0.40f + 0.60f * max(keyDir.y, 0.0f)) * (1.0f - env.nightFactor * 0.90f) + surfGiW * 1.15f;
        float clarityScale = clamp(1.52f - claritySetting * 0.42f, 0.85f, 1.80f);
        float3 sigmaExt = float3(0.52f, 0.24f, 0.14f) * clarityScale;
        float effThick = isWaterfallFace ? (waterThickness * 0.95f + 0.18f) : lerp(waterDepthY, refrThickness, 0.52f);
        float3 trans = exp(-sigmaExt * effThick);
        float3 shallowTurq = float3(0.075f, 0.38f, 0.56f);
        float3 deepSapphire = float3(0.022f, 0.115f, 0.23f);
        float depthBlend = smoothstep(0.25f, 4.20f, isWaterfallFace ? waterThickness : waterDepthY);
        float3 waterLightFactor = (waterIllum * 0.32f + float3(0.008f, 0.015f, 0.025f) + float3(0.010f, 0.020f, 0.036f) * env.nightFactor) * lerp(1.0f, 0.60f, env.rainFactor);
        float3 waterScatter = lerp(shallowTurq, deepSapphire, depthBlend) * waterLightFactor;
        if (isWaterfallFace) {
            float3 aerateCol = float3(0.14f, 0.54f, 0.64f) * (waterIllum * 0.35f + float3(0.012f, 0.024f, 0.032f)) * lerp(1.0f, 0.60f, env.rainFactor);
            waterScatter = lerp(waterScatter, aerateCol, 0.35f);
        }
        waterScatter = lerp(waterScatter, waterScatter * float3(1.42f, 0.84f, 0.44f), saturate(env.sunsetFactor * 0.78f + env.goldenFactor * 0.40f));
        float shoreFade = smoothstep(0.02f, 0.35f, waterThickness);
        float deepTurbidity = smoothstep(1.6f, 6.5f, effThick);
        float bodyVeil = isWaterfallFace
            ? (0.16f + 0.18f * (1.0f - exp(-effThick * 0.72f)))
            : ((0.15f * (1.0f - exp(-effThick * 0.65f)) + 0.36f * deepTurbidity) * shoreFade);
        float3 bodyCol = seabedCol * trans * (1.0f - bodyVeil) + waterScatter * (1.0f - trans * (1.0f - bodyVeil));

        float3 reflDir = reflect(rayDir, waveNrm);
        if (!isWaterfallFace && reflDir.y < 0.02f) {
            reflDir = normalize(float3(reflDir.x, 0.02f, reflDir.z));
        }
        float4 ssrRefl = enableRefl ? sampleFilteredDuskWaterRefl(duskReflRaw, sceneDepthTex, uFrame, ds.centerUv, tWater) : float4(0.0f);
        bool caveBlockedW = (uFrame.dimensionId == 0) && canSampleVoxels && (surfSkyVis < 0.04f);
        float skyVisW = caveBlockedW ? 0.0f : clamp(surfSkyVis * lerp(0.55f, 1.0f, surfSkyVis), 0.0f, 1.0f);
        float3 gatedSkyRefl = lerp(float3(0.004f, 0.007f, 0.012f), float3(0.007f, 0.012f, 0.024f), env.nightFactor);
        if (!caveBlockedW && ssrRefl.a < 0.98f && skyVisW > 0.01f) {
            float3 skyRefl = (uFrame.dimensionId == 0)
                ? float3(sampleSkyLut(enableClouds ? skyReflLut : skyViewLut, reflDir))
                : evalDimensionSkyFast(reflDir, uFrame, env, false);
            gatedSkyRefl = lerp(gatedSkyRefl, skyRefl, skyVisW);
        }
        float3 totalRefl = lerp(gatedSkyRefl, ssrRefl.rgb, clamp(ssrRefl.a, 0.0f, 1.0f));
        // V10: Gentle grazing horizon-reflection balance prevents blown-out pale cyan-white far shoreline strip
        if (!isWaterfallFace && !caveBlockedW && uFrame.dimensionId == 0) {
            float grazingHorizon = smoothstep(0.14f, 0.01f, reflDir.y) * smoothstep(18.0f, 65.0f, tWater);
            totalRefl *= lerp(float3(1.0f, 1.0f, 1.0f), float3(0.76f, 0.82f, 0.90f), grazingHorizon * (1.0f - saturate(env.sunsetFactor * 0.75f + env.nightFactor * 0.75f)));
        }

        float cosV = saturate(dot(-rayDir, waveNrm));
        float shoreReflFade = isWaterfallFace ? 1.0f : smoothstep(0.01f, 0.18f, waterThickness);
        float waveTilt = saturate(length(waveNrm.xz) * 3.5f);
        float fresnelMin = lerp(0.030f, 0.065f, waveTilt);
        float shallowReflScale = isWaterfallFace ? 1.0f : lerp(0.55f, 1.0f, smoothstep(0.35f, 2.6f, waterDepthY));
        float fresnel = clamp((0.025f + 0.84f * pow(saturate(1.0f - cosV), 5.0f)) * reflectionStrength * shallowReflScale, fresnelMin * shallowReflScale, 0.82f) * shoreReflFade;
        float rainClear = pow(clamp(1.0f - env.rainFactor, 0.0f, 1.0f), 3.0f);
        float glitter = evalGgxSunHighlight(-rayDir, reflDir, waveNrm, keyDir, lerp(0.048f, 0.14f, env.rainFactor)) * rainClear;
        float3 sunGlow = directCol * glitter * (highlightBoost * 1.25f) * (1.0f - env.nightFactor * 0.85f) * surfSunVis * lerp(0.18f, 1.0f, fresnel);

        float3 pointWaterSpec = float3(0.0f, 0.0f, 0.0f);
        if (specularStrength > 0.01f) {
            bool waterSsrCov = enableRefl;
            uint wLightCnt = metality_light_total_count(emissiveLights);
            float waterViewZ = max(-mul(uFrame.viewRot, float4(surfRel, 0.0f)).z, 0.01f);
            MetalityLightCluster wCluster = metality_light_cluster_query(tileLightGrid, wLightCnt, uv, waterViewZ, 16u);
            bool isDayWater = (uFrame.dimensionId == 0 && env.nightFactor < 0.15f);
            uint wScanCap = wCluster.count;
            uint li0 = 0xFFFFFFFFu, li1 = 0xFFFFFFFFu;
            float pk0 = 0.0f, pk1 = 0.0f;
            for (uint ti = 0u; ti < wScanCap; ++ti) {
                uint li = metality_light_cluster_index(tileLightGrid, wCluster, ti);
                if (li >= wLightCnt) continue;
                float4 lp = metality_light_pos_power(emissiveLights, li);
                if (isDayWater && surfSunVis > 0.7f && lp.w < 20.0f) continue;
                float4 lcPre = metality_light_color_radius(emissiveLights, li);
                float3 specLp = resolveSpecularLightRelPos(lp.xyz, lcPre.w, uFrame.camWorldPos.xyz);
                float ssrScaleW = evalSsrSolidSpecSuppress(uFrame, sceneDepthTex, specLp, reflDir, lcPre.w, waterSsrCov);
                if (ssrScaleW <= 0.005f) continue;
                float3 toL = specLp - surfRel;
                float d2 = dot(toL, toL);
                float maxR = evalPointLightMaxRange(lp.w);
                if (d2 >= maxR * maxR || d2 < 0.02f) continue;
                float dDist = sqrt(d2);
                float3 lDir = toL / dDist;
                if (dot(waveNrm, lDir) <= 0.0f) continue;
                float rFade = evalPointLightWindow(dDist, maxR);
                float atten = (lp.w / (d2 + 1.15f)) * rFade * specularStrength * highlightBoost * 1.15f * ssrScaleW;
                if (atten <= 0.0005f) continue;
                float3 specBrdf = evalSpecularBrdfGgxDusk(waveNrm, -rayDir, lDir, 0.09f, float3(0.04f));
                float specPeakW = max(specBrdf.r, max(specBrdf.g, specBrdf.b)) * atten;
                if (specPeakW < 0.00015f || specPeakW <= pk1) continue;
                if (specPeakW > pk0) {
                    pk1 = pk0; li1 = li0;
                    pk0 = specPeakW; li0 = li;
                } else {
                    pk1 = specPeakW; li1 = li;
                }
            }
            float3 wRayStartW = surfWorld + waterGeoNormal * 0.08f;
            for (uint ki = 0u; ki < 2u; ++ki) {
                uint li = (ki == 0u) ? li0 : li1;
                float pk = (ki == 0u) ? pk0 : pk1;
                if (li >= wLightCnt) break;
                float4 lp = metality_light_pos_power(emissiveLights, li);
                float4 lc = metality_light_color_radius(emissiveLights, li);
                float3 specLp = resolveSpecularLightRelPos(lp.xyz, lc.w, uFrame.camWorldPos.xyz);
                float ssrScaleW = evalSsrSolidSpecSuppress(uFrame, sceneDepthTex, specLp, reflDir, lc.w, waterSsrCov);
                float3 lVisW = float3(1.0f, 1.0f, 1.0f);
                float3 toLVisW = (camPos + lp.xyz) - wRayStartW;
                float dVisW = length(toLVisW);
                if (canSampleVoxels && dVisW > 0.35f) {
                    int maxStepsW = clamp(int(ceil(dVisW * 1.25f)) + 1, 4, 12);
                    lVisW = tracePointLightVoxelVisibilityAndGlassDda(
                        voxelGrid, vOrg, wRayStartW, toLVisW / dVisW, dVisW, hasStainedGlass, maxStepsW);
                }
                if (dot(lVisW, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
                float3 toL = specLp - surfRel;
                float d2 = dot(toL, toL);
                float dDist = sqrt(max(d2, 0.02f));
                float maxR = evalPointLightMaxRange(lp.w);
                float3 lDir = toL / dDist;
                float rFade = evalPointLightWindow(dDist, maxR);
                float atten = (lp.w / (d2 + 1.15f)) * rFade * specularStrength * highlightBoost * 1.15f * ssrScaleW;
                float3 specBrdf = evalSpecularBrdfGgxDusk(waveNrm, -rayDir, lDir, 0.09f, float3(0.04f));
                float specWinW = smoothstep(0.00015f, 0.0025f, pk);
                pointWaterSpec += specBrdf * (lc.rgb * lVisW) * (atten * specWinW);
            }
        }

        float shoreFoam = isWaterfallFace
            ? saturate(waveData.z * 0.32f)
            : ((1.0f - smoothstep(0.06f, 0.22f, waterThickness)) * smoothstep(0.01f, 0.06f, waterThickness) * 0.035f * max(0.0f, waveData.w * 2.5f + 0.35f));
        float crestFoam = clamp(rippleFoam * 0.45f + shoreFoam, 0.0f, 0.55f);
        float3 foamCol = lerp(float3(0.42f, 0.52f, 0.60f), float3(0.72f, 0.74f, 0.76f), max(sunDir.y, 0.0f))
                       * clamp(luminance(waterIllum) * 0.45f, 0.02f, 1.15f);

        float3 waterLit = lerp(bodyCol, totalRefl, fresnel) + sunGlow + pointWaterSpec;
        waterLit = lerp(waterLit, foamCol, crestFoam);

        float fogDistW = max(tWater - 44.0f, 0.0f);
        float fogW = clamp(1.0f - exp(-fogDistW * (0.00125f + env.rainFactor * 0.0022f) * hazeScale), 0.0f, 0.72f);
        float horizDistW = length(surfRel.xz);
        float horizonFadeW = smoothstep(0.55f, 0.06f, abs(rayDir.y)) * smoothstep(lerp(76.0f, 58.0f, env.nightFactor), lerp(136.0f, 112.0f, env.nightFactor), horizDistW);
        float totalFogW = saturate(max(fogW, horizonFadeW));
        if (totalFogW > 1e-4f) {
            float caveFogW = caveBlockedW ? 1.0f : (1.0f - smoothstep(0.02f, 0.25f, surfSkyVis));
            float3 airDirW = normalize(float3(rayDir.x, max(rayDir.y, -0.02f), rayDir.z));
            float3 midAirW = evalOverworldHorizonFogColor(airDirW, skyViewLut, uFrame, env);
            float3 exactSkyW = evalOverworldHorizonFogColor(rayDir, skyViewLut, uFrame, env);
            float3 skyFogW = lerp(midAirW, exactSkyW, horizonFadeW);
            float3 airColW = (uFrame.dimensionId == 0)
                ? lerp(skyFogW, float3(0.003f, 0.005f, 0.008f), caveFogW)
                : float3(0.003f, 0.005f, 0.008f);
            waterLit = lerp(waterLit, airColW, totalFogW);
        }
        return float4(max(waterLit, float3(0.0f, 0.0f, 0.0f)), 1.0f);
    }

    // -------------------------------------------------------------------------
    // 3. Sky Background Early Return (192x96 Sky-View LUT + 0.25x Smooth Clouds + 1.0x Crisp Celestials)
    // -------------------------------------------------------------------------
    if (isSky) {
        float3 skyCol;
        if (metality_spec_is_overworld(uFrame.dimensionId)) {
            half3 skyBase = sampleSkyLut(skyViewLut, rayDir);
            half4 cld = enableClouds ? sampleCloudsQres(cloudsQres, ds.centerUv) : half4(0.0h, 0.0h, 0.0h, 0.0h);
            half cloudTrans = saturate(half(1.0h) - cld.a);
            float3 softSky = float3(skyBase * cloudTrans + cld.rgb);
            skyCol = evalOverworldCrispCelestials(rayDir, uFrame, env, softSky, float(cloudTrans));
        } else {
            skyCol = evalDimensionSky(rayDir, uFrame, env, false);
        }
        if (metality_spec_is_submerged(uFrame.submergedMode)) {
            skyCol = applyMeteorUnderwaterFog(uFrame, env, skyCol, rayDir * 60.0f, camPos + rayDir * 60.0f, 60.0f);
        }
        return float4(max(skyCol, float3(0.0f, 0.0f, 0.0f)), 1.0f);
    }

    // -------------------------------------------------------------------------
    // 4. Geometry Reconstruction + Exact Integer Normals + Hardware-Derivative Micro-Bevel
    // -------------------------------------------------------------------------
    float dist = terrainT;
    float centerViewZ = max(-viewPos.z, 0.01f);

    half cZ = half(centerViewZ);
    half zTolFlat = max(0.12h, cZ * 0.045h);
    half gz00 = abs(g00.x);
    half gz10 = abs(g10.x);
    half gz01 = abs(g01.x);
    half gz11 = abs(g11.x);
    bool halfGbufFlat = (gz00 > 0.005h && gz10 > 0.005h && gz01 > 0.005h && gz11 > 0.005h)
        && (abs(gz00 - cZ) <= zTolFlat)
        && (abs(gz10 - cZ) <= zTolFlat)
        && (abs(gz01 - cZ) <= zTolFlat)
        && (abs(gz11 - cZ) <= zTolFlat)
        && (dot(g00.yzw, g10.yzw) >= 0.985h)
        && (dot(g00.yzw, g01.yzw) >= 0.985h)
        && (dot(g00.yzw, g11.yzw) >= 0.985h)
        && (quadDepthJump < max(depth * 0.015f, 1e-5f))
        && (dot(float3(g00.yzw), -rayDir) > 0.05f);
    float4 flatLinA = halfGbufFlat ? duskLightingFiltered.SampleLevel(metality_linear_clamp, ds.centerUv, 0.0f) : float4(0.0f, 0.0f, 0.0f, -2.0f);
    bool useFlatShortcut = halfGbufFlat && (flatLinA.a >= -0.05f);

    float maxDepthJump = quadDepthJump;
    float3 surfNormal;
    float3 ndDx = quadDx;
    float3 ndDy = quadDy;
    HalfResLightResult duskPair;
    if (useFlatShortcut) {
        surfNormal = normalize(float3(g00.yzw));
        duskPair.a = flatLinA;
        duskPair.minSunA = (flatLinA.a > 0.998f) ? 1.0f : 0.0f;
        duskPair.maxSunA = (flatLinA.a < 0.002f) ? 0.0f : 1.0f;
    } else {
        float2 texelSz = float2(1.0f, 1.0f) / float2(ds.dim);
        int2 pxL = int2(max(ds.px.x - 1, 0), ds.px.y);
        int2 pxR = int2(min(ds.px.x + 1, ds.dim.x - 1), ds.px.y);
        int2 pxD = int2(ds.px.x, max(ds.px.y - 1, 0));
        int2 pxU = int2(ds.px.x, min(ds.px.y + 1, ds.dim.y - 1));
        float2 uvL = texelCenterUv(pxL, ds.dim);
        float2 uvR = texelCenterUv(pxR, ds.dim);
        float2 uvD = texelCenterUv(pxD, ds.dim);
        float2 uvU = texelCenterUv(pxU, ds.dim);

        float dL = sceneDepthTex.Load(int3(pxL, 0)).r;
        float dR = sceneDepthTex.Load(int3(pxR, 0)).r;
        float dD = sceneDepthTex.Load(int3(pxD, 0)).r;
        float dU = sceneDepthTex.Load(int3(pxU, 0)).r;

        maxDepthJump = max(max(abs(dL - depth), abs(dR - depth)), max(abs(dD - depth), abs(dU - depth)));
        MeteorNormalDiffs nd = reconstructWorldNormalWithDiffsFromView(uFrame, ds.centerUv, texelSz, relPos, viewPos, dL, dR, dD, dU, uvL, uvR, uvD, uvU);
        surfNormal = nd.nrm;
        ndDx = nd.dx;
        ndDy = nd.dy;
        duskPair = sampleHalfResBilateralLightWithGbuf(
            duskLightingFiltered, duskHalfGbuf,
            uFrame, ds.centerUv, relPos, viewPos, centerViewZ, surfNormal,
            hDim, i0, fr, p00, p10, p01, p11, g00, g10, g01, g11);
    }

    uint solidTag = 0u, solidSub = 0u, spriteTag = 0u, frontTag = 0u, upTag = 0u, activeTag = 0u, activeSub = 0u, emitLvl = 0u;
    if (uFrame.voxelOrigin.w != 0) {
        MeteorSurfaceVoxel sv = sampleMeteorSurfaceVoxel(voxelGrid, vOrg, worldPos, rayDir, surfNormal);
        solidTag = sv.solidTag; solidSub = sv.solidSub; spriteTag = sv.spriteTag; frontTag = sv.frontTag; upTag = sv.upTag;
        activeTag = sv.activeTag; activeSub = sv.activeSub; emitLvl = (sv.activeTag >= 14u) ? 0u : sv.emitLvl;
    }
    bool isPassThroughVeg = (activeTag == 14u && activeSub == 15u) ||
        (activeTag == 0u && abs(surfNormal.y) < 0.28f && abs(surfNormal.x) > 0.42f && abs(surfNormal.z) > 0.42f && rawLin.g >= rawLin.b * 0.80f);
    MeteorPbrMaterial pbr;
    if (enablePbrRain) {
        pbr = decodePbrMaterial(activeTag, activeSub, rawSrgb, rawLin);
    } else {
        pbr.metallic = 0.0f; pbr.roughness = 0.85f; pbr.f0Scalar = 0.04f;
        pbr.bumpScale = 0.0f; pbr.reflectivity = 0.0f; pbr.active = false;
    }

    // P5: Zero-extra-fetch Micro-Bevel using hardware quad derivatives (ddx/ddy) + reused dx/dy
    float3 shadedNormal = surfNormal;
    if (enablePbrRain && dist < 18.0f && activeTag != 8u && !isPassThroughVeg && maxDepthJump < max(depth * 0.015f, 1e-5f)) {
        float3 tanU = ndDx - surfNormal * dot(ndDx, surfNormal);
        float3 tanV = ndDy - surfNormal * dot(ndDy, surfNormal);
        float lenU = length(tanU);
        float lenV = length(tanV);
        if (lenU > 1e-5f && lenV > 1e-5f) {
            tanU /= lenU;
            tanV /= lenV;
            float bumpGain = pbr.active ? (pbr.bumpScale * 1.25f) : 0.38f;
            float3 deltaN = (tanU * (microGradX * 1.8f) + tanV * (microGradY * 1.8f)) * (bumpGain * (1.0f - smoothstep(3.0f, 18.0f, dist)));
            float deltaLen = length(deltaN);
            if (deltaLen > 0.16f) deltaN *= (0.16f / deltaLen);
            shadedNormal = normalize(surfNormal - deltaN);
        }
    }
    float3 specNormal = normalize(lerp(surfNormal, shadedNormal, 0.25f));
    float3 absSurfN = abs(surfNormal);
    float3 cardSurfN = (absSurfN.y >= absSurfN.x && absSurfN.y >= absSurfN.z)
        ? float3(0.0f, (surfNormal.y >= 0.0f) ? 1.0f : -1.0f, 0.0f)
        : ((absSurfN.x >= absSurfN.z)
            ? float3((surfNormal.x >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f)
            : float3(0.0f, 0.0f, (surfNormal.z >= 0.0f) ? 1.0f : -1.0f));
    if (dot(cardSurfN, -rayDir) < 0.0f) cardSurfN = -cardSurfN;
    float flatReflSnap = smoothstep(0.68f, 0.86f, saturate(dot(surfNormal, cardSurfN)));
    float3 flatReflNormal = normalize(lerp(surfNormal, cardSurfN, flatReflSnap));
    float3 pbrReflNrm = normalize(lerp(flatReflNormal, shadedNormal, 0.04f));

    // -------------------------------------------------------------------------
    // 5. Fast Stylized Sun/Moon Composite (1-Tap CSM Edge Sharpening + L2 Heightmap Sky, ZERO Full-Res DDA)
    // -------------------------------------------------------------------------
    float4 duskLight = duskPair.a;
    float3 giCol = duskLight.rgb;

    float geoNdotl = isPassThroughVeg
        ? max(abs(dot(surfNormal, keyDir)) * 0.65f, max(keyDir.y * 0.72f, 0.0f))
        : max(dot(surfNormal, keyDir), 0.0f);
    float ndotlKey = isPassThroughVeg
        ? max(abs(dot(shadedNormal, keyDir)) * 0.65f, max(keyDir.y * 0.72f, 0.0f))
        : max(dot(shadedNormal, keyDir), 0.0f);

    bool isEmissiveBlock = (activeTag == 4u || activeTag == 5u || activeTag == 6u || activeTag == 7u ||
                            activeTag == 9u || activeTag == 10u || activeTag == 11u || activeTag == 13u ||
                            (emitLvl >= 12u && activeTag != 3u && activeTag != 8u && activeTag != 12u && activeTag < 14u));
    float3 originNrm = isPassThroughVeg ? normalize(surfNormal * 0.35f + float3(0.0f, 0.94f, 0.0f)) : surfNormal;
    bool allowSunDirect = (geoNdotl > 0.002f) || isEmissiveBlock || (activeTag == 2u) || (activeTag == 8u) || (activeTag == 3u) || isPassThroughVeg;
    float openRoofW = 1.0f;
    if (uFrame.dimensionId == 0 && canSampleVoxels) {
        float3 rpW = worldPos + originNrm * 0.06f;
        int yTop = sampleTopSolidWorldY(voxelGrid, int(floor(rpW.x)) - vOrg.x, int(floor(rpW.z)) - vOrg.z);
        openRoofW = (yTop > -9000 && float(yTop) > rpW.y + 0.35f) ? 0.0f : 1.0f;
    }
    bool overworldSunOrMoonAbove = (uFrame.dimensionId != 0) ||
        (sunDir.y >= -0.05f) ||
        (normalize(uFrame.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f)).y > 0.01f);

    float sunVis = (uFrame.dimensionId == -1) ? 0.0f : clamp(duskLight.a, 0.0f, 1.0f);
    if (uFrame.dimensionId != -1) {
        bool backlitLeaf = (activeTag == 2u && geoNdotl <= 0.02f && keyDir.y > 0.02f);
        if (!allowSunDirect || !overworldSunOrMoonAbove) {
            sunVis = isEmissiveBlock ? 0.92f : 0.0f;
        } else if (uFrame.dimensionId == 0 && !isEmissiveBlock && !backlitLeaf && !isPassThroughVeg &&
                   openRoofW < 0.02f && duskLight.a <= 0.002f && duskPair.maxSunA <= 0.002f) {
            sunVis = 0.0f;
        } else {
            uint csmTier = meteorShadowTier(uFrame);
            bool onSunEdge = (duskPair.minSunA < 0.985f && duskPair.maxSunA > 0.015f)
                          || (sunVis > 0.008f && sunVis < 0.992f)
                          || (!useFlatShortcut && dist < 36.0f && (openRoofW > 0.02f || duskPair.maxSunA > 0.02f));
            uint duskCascadeCnt = metality_shadow_cascade_count(shadowMatrices);
            if (onSunEdge && enableShadows && duskCascadeCnt > 0u && !isEmissiveBlock && dist < 56.0f && csmTier >= 1u && env.rainFactor < 0.48f) {
                float3 shadowKeyDir = (uFrame.dimensionId == 0) ? normalize(float3(keyDir.x, max(keyDir.y, 0.10f), keyDir.z)) : keyDir;
                bool isSubBlockTop = (activeTag >= 14u && activeSub != 15u && surfNormal.y > 0.7f);
                bool useReceiverPlane = (!isPassThroughVeg && !backlitLeaf);
                float3 posC0 = evalDuskCompositeCascadePos(shadowMatrices, 0, relPos, surfNormal, shadowKeyDir, geoNdotl, isPassThroughVeg, backlitLeaf, isSubBlockTop);
                float4 proj0 = metality_shadow_project_cascade(shadowMatrices, 0, posC0);
                float maxNdc0 = max(abs(proj0.x), abs(proj0.y));
                float zRef0 = proj0.z;
                float w0 = (1.0f - smoothstep(0.68f, 0.94f, maxNdc0)) * smoothstep(0.006f, 0.040f, zRef0) * (1.0f - smoothstep(0.960f, 0.994f, zRef0));

                float w1 = 0.0f;
                float3 posC1 = posC0;
                if (duskCascadeCnt > 1u && metality_shadow_cascade_half_extent(shadowMatrices, 1) > 1.0f && w0 < 0.99f) {
                    posC1 = evalDuskCompositeCascadePos(shadowMatrices, 1, relPos, surfNormal, shadowKeyDir, geoNdotl, isPassThroughVeg, backlitLeaf, isSubBlockTop);
                    float4 proj1 = metality_shadow_project_cascade(shadowMatrices, 1, posC1);
                    float maxNdc1 = max(abs(proj1.x), abs(proj1.y));
                    float zRef1 = proj1.z;
                    w1 = (1.0f - smoothstep(0.78f, 0.96f, maxNdc1)) * smoothstep(0.006f, 0.040f, zRef1) * (1.0f - smoothstep(0.960f, 0.994f, zRef1));
                }

                float edgeVis = sunVis;
                int edgeTaps = 5;
                int c1EdgeTaps = (dist < 40.0f) ? 5 : 1;
                if (w1 > 0.01f && w0 < 0.99f) {
                    float v1 = sampleDuskCompositeEdgePcf5(uFrame, shadowMapTex, shadowMatrices, 1, posC1, surfNormal, geoNdotl, useReceiverPlane, c1EdgeTaps);
                    edgeVis = lerp(edgeVis, v1, w1);
                }
                if (w0 > 0.01f) {
                    float v0 = sampleDuskCompositeEdgePcf5(uFrame, shadowMapTex, shadowMatrices, 0, posC0, surfNormal, geoNdotl, useReceiverPlane, edgeTaps);
                    edgeVis = lerp(edgeVis, v0, w0);
                }
                if (edgeVis > 0.005f && uFrame.dimensionId == 0 && canSampleVoxels && !isEmissiveBlock && shadowKeyDir.y > 0.02f) {
                    float3 roofProbeW = worldPos + originNrm * 0.06f;
                    if (isColumnSkyBlockedFast(voxelGrid, vOrg, roofProbeW)) {
                        int rTopY = sampleTopSolidWorldY(voxelGrid, int(floor(roofProbeW.x)) - vOrg.x, int(floor(roofProbeW.z)) - vOrg.z);
                        bool deepSealedCave = (openRoofW < 0.02f) && (luminance(giCol) < 0.025f) && (rTopY > -9000) && (float(rTopY) - roofProbeW.y > 4.5f);
                        if (deepSealedCave || (max(w0, w1) <= 0.25f && isSunRayBlockedByHeightmapRoof(voxelGrid, vOrg, roofProbeW, shadowKeyDir))) {
                            edgeVis = 0.0f;
                        }
                    }
                }
                sunVis = lerp(edgeVis, sunVis, smoothstep(0.08f, 0.48f, env.rainFactor));
            }
            if (backlitLeaf) sunVis *= 0.55f;
            if (uFrame.dimensionId != -1 && enableShadows && sunVis > 0.01f && geoNdotl > 0.01f && !isEmissiveBlock && dist < 72.0f) {
                float sunVisTerrain = sunVis;
                float entVis = 1.0f;
                float entMapVis = sampleEntityShadowMapPcf4(entityShadowMapTex, shadowMatrices, relPos, surfNormal, keyDir, geoNdotl);
                if (entMapVis >= 0.0f) {
                    entVis = entMapVis;
                } else {
                    uint entCount = metality_entity_caster_count(entityShadowCasters, 24u);
                    if (entCount > 0u) {
                        float entMaxRay = min(64.0f, 48.0f / max(abs(keyDir.y), 0.14f));
                        entVis = evalEntitySunShadowCrisp(entityShadowCasters, relPos, relPos + surfNormal * 0.025f, keyDir, entMaxRay);
                    }
                }
                sunVis = min(sunVis, entVis);
                if (entVis < 0.99f && sunVisTerrain > 0.05f && uFrame.dimensionId == 0) {
                    giCol *= lerp(1.0f, 0.90f, (1.0f - entVis) * smoothstep(0.05f, 0.45f, sunVisTerrain) * openRoofW * (1.0f - env.nightFactor * 0.9f));
                }
            }
            if (isEmissiveBlock) sunVis = max(sunVis, 0.92f);
        }
    }
    float3 sunVisRgb = float3(sunVis, sunVis, sunVis);
    float3 sunHorizDir = normalize(float3(sunDir.x, max(sunDir.y, 0.28f), sunDir.z));
    float lowSunUpWrap = (env.goldenFactor * 0.11f + env.sunsetFactor * 0.14f) * smoothstep(0.35f, 0.90f, shadedNormal.y);
    float solarWrap = (uFrame.dimensionId == 0)
        ? (((env.goldenFactor * 0.08f + env.sunsetFactor * 0.14f)
                * smoothstep(-0.20f, 0.65f, dot(shadedNormal, sunHorizDir)) + lowSunUpWrap)
            * smoothstep(-0.04f, 0.08f, sunDir.y)
            * smoothstep(0.002f, 0.06f, geoNdotl)
            * (1.0f - env.nightFactor) * (1.0f - env.rainFactor * 0.85f))
        : 0.0f;
    float effHighlight = lerp(1.0f, highlightBoost, 0.65f);
    float3 directTone = (uFrame.dimensionId == 0) ? float3(1.03f, 1.00f, 0.95f) : float3(1.0f);
    float3 directSun = (uFrame.dimensionId == -1) ? float3(0.0f) : (directCol * directTone * sunVisRgb * ((ndotlKey + solarWrap) * effHighlight * 0.92f));

    float enclosedW = (1.0f - openRoofW) * (1.0f - smoothstep(0.025f, 0.095f, luminance(giCol)));
    float3 baseOverworldAmb = lerp(float3(0.016f, 0.019f, 0.024f), float3(0.003f, 0.005f, 0.008f), enclosedW);
    float3 skyAmbient = baseOverworldAmb * (1.0f / max(shadowDepth, 0.8f)) * lerp(1.0f, lerp(0.36f, 0.25f, enclosedW), env.nightFactor);
    if (uFrame.dimensionId == -1) {
        float3 crimsonAmb = float3(0.16f, 0.06f, 0.02f);
        float3 warpedAmb = float3(0.04f, 0.15f, 0.14f);
        float3 soulAmb = float3(0.05f, 0.18f, 0.22f);
        skyAmbient = lerp(lerp(crimsonAmb, warpedAmb, env.netherWarpedFactor), soulAmb, env.netherSoulFactor);
    } else if (uFrame.dimensionId == 1) {
        skyAmbient = float3(0.06f, 0.035f, 0.11f);
    }

    float3 diffuseAlbedo = pbr.active ? (rawLin * (1.0f - pbr.metallic * 0.88f)) : rawLin;
    float3 foliageSss = float3(0.0f);
    if ((activeTag == 2u || isPassThroughVeg) && uFrame.dimensionId == 0) {
        float vegLuma = luminance(diffuseAlbedo);
        diffuseAlbedo = lerp(diffuseAlbedo, float3(vegLuma), 0.11f * env.dayFactor * (1.0f - env.rainFactor));
        float sssGain = isPassThroughVeg ? 0.78f : 1.0f;
        float sssForward = pow(saturate(dot(rayDir, keyDir)), 2.8f);
        float3 sssLeafTint = lerp(float3(1.02f, 1.05f, 0.84f), float3(1.26f, 0.90f, 0.42f), saturate(env.sunsetFactor + env.goldenFactor * 0.55f));
        if (sunVis > 0.01f) {
            foliageSss += diffuseAlbedo * directCol * sunVisRgb
                        * (0.10f + 0.36f * sssForward) * sssLeafTint * highlightBoost * sssGain;
        }
        float openCanopyMask = smoothstep(0.03f, 0.16f, luminance(giCol));
        if (openCanopyMask > 0.01f) {
            float dayWrap = smoothstep(-0.04f, 0.25f, keyDir.y) * (1.0f - env.nightFactor * 0.92f) * (1.0f - env.rainFactor * 0.55f);
            float3 canopyFill = lerp(float3(0.052f, 0.072f, 0.068f), float3(0.115f, 0.088f, 0.052f), saturate(env.sunsetFactor * 0.72f + env.goldenFactor * 0.45f));
            float backWrap = 0.08f + 0.22f * sssForward;
            foliageSss += diffuseAlbedo * (canopyFill * (1.0f - env.nightFactor * 0.88f) + directCol * (backWrap * 0.13f * dayWrap * sssLeafTint)) * (openCanopyMask * sssGain);
        }
        float giLumF = luminance(giCol);
        if (giLumF > 0.015f) {
            foliageSss += diffuseAlbedo * giCol * float3(0.12f, 0.14f, 0.09f)
                        * (smoothstep(0.015f, 0.22f, giLumF) * sssGain);
        }
    }
    float3 lit = diffuseAlbedo * (directSun + giCol * 0.92f + skyAmbient) + foliageSss;
    float overhangBounceW = max(openRoofW, smoothstep(0.045f, 0.18f, luminance(giCol)));
    if (uFrame.dimensionId == 0 && overhangBounceW > 0.05f && sunVis < 0.45f) {
        float albLum = luminance(diffuseAlbedo);
        float darkMatMask = (1.0f - smoothstep(0.10f, 0.42f, albLum)) * smoothstep(0.0012f, 0.015f, albLum);
        float dayShdW = overhangBounceW * (1.0f - smoothstep(0.05f, 0.45f, sunVis)) * (1.0f - env.nightFactor * 0.92f) * (1.0f - env.rainFactor * 0.55f);
        float3 shadowAlb = max(diffuseAlbedo, float3(0.026f, 0.026f, 0.026f) * (1.0f - smoothstep(0.01f, 0.06f, albLum)));
        float3 warmGroundFill = directCol * float3(0.24f, 0.21f, 0.16f) * (0.68f * dayShdW * darkMatMask);
        lit += shadowAlb * warmGroundFill;
    }
    if (uFrame.dimensionId == 0 && env.nightFactor > 0.01f && openRoofW > 0.01f) {
        float torchWarmth = smoothstep(0.05f, 0.35f, max(giCol.r - giCol.b, 0.0f));
        float scotopicMix = env.nightFactor * 0.34f * (1.0f - torchWarmth) * openRoofW;
        lit = lerp(lit, float3(luminance(lit)) * float3(0.86f, 0.96f, 1.16f), scotopicMix);
    }

    float3 viewDir = -rayDir;
    bool isOpaqueGlass = (solidTag == 8u) || (solidTag == 0u && activeTag == 8u && activeSub <= 1u);
    bool useStableReflNrm = isOpaqueGlass || (enablePbrRain && pbr.active && pbr.roughness <= 0.36f && pbr.reflectivity >= 0.14f);
    float3 reflDir = reflect(rayDir, useStableReflNrm ? pbrReflNrm : specNormal);

    if (isOpaqueGlass) {
        float4 ssrSurf = enableRefl
            ? sampleFilteredDuskSsrFast(duskReflRaw, duskHalfGbuf, ds.centerUv, centerViewZ, pbrReflNrm, useFlatShortcut, p00, p10, p01, p11, fr)
            : float4(0.0f);
        float3 fallbackRefl = giCol * lerp(0.72f, 0.48f, openRoofW) + directCol * sunVis * 0.05f + float3(0.006f, 0.009f, 0.013f);
        if (enableRefl && ssrSurf.a < 0.98f) {
            if (uFrame.dimensionId != 0) {
                fallbackRefl = evalDimensionSkyFast(reflDir, uFrame, env, false);
            } else {
                float skyUpW = smoothstep(-0.18f, 0.08f, reflDir.y);
                float skyReflMask = max(smoothstep(0.08f, 0.42f, openRoofW) * (1.0f - env.nightFactor * 0.35f), smoothstep(0.10f, 0.35f, luminance(giCol)) * (1.0f - env.nightFactor * 0.55f)) * openRoofW * skyUpW;
                if (skyReflMask > 0.02f) {
                    float3 envRefl = float3(sampleSkyLut(enableClouds ? skyReflLut : skyViewLut, float3(reflDir.x, max(reflDir.y, 0.01f), reflDir.z)));
                    fallbackRefl = lerp(fallbackRefl, envRefl, smoothstep(0.02f, 0.28f, skyReflMask));
                }
            }
        }
        float3 reflRadiance = lerp(fallbackRefl, ssrSurf.rgb, clamp(ssrSurf.a * 0.90f, 0.0f, 0.92f));
        float ndotv = saturate(dot(pbrReflNrm, viewDir));
        float glassFresnel = clamp((0.075f + 0.36f * pow(saturate(1.0f - ndotv), 3.8f)) * (enableRefl ? reflectionStrength : 0.20f), 0.03f, 0.40f);
        float3 glassTint = (activeSub >= 2u) ? decodeStainedGlassColor(activeSub) : float3(0.95f, 0.98f, 1.0f);
        float3 glassSpec = evalSpecularBrdfGgxDusk(specNormal, viewDir, keyDir, 0.055f, float3(0.06f)) * directCol * sunVisRgb * specularStrength * highlightBoost;
        lit = lerp(lit * lerp(float3(1.0f), glassTint, 0.25f), reflRadiance * lerp(float3(1.0f), glassTint, 0.16f), glassFresnel) + glassSpec;
    } else if (enablePbrRain && pbr.active) {
        bool wantPbrSsr = enableRefl && (pbr.roughness <= 0.36f) && (pbr.reflectivity >= 0.14f);
        float4 ssrSurf = wantPbrSsr
            ? sampleFilteredDuskSsrFast(duskReflRaw, duskHalfGbuf, ds.centerUv, centerViewZ, pbrReflNrm, useFlatShortcut, p00, p10, p01, p11, fr)
            : float4(0.0f);
        float3 fallbackRefl = giCol * lerp(0.82f, 0.52f, openRoofW) + directCol * sunVis * 0.08f + float3(0.010f, 0.013f, 0.018f);
        if (wantPbrSsr && ssrSurf.a < 0.98f) {
            if (uFrame.dimensionId != 0) {
                fallbackRefl = evalDimensionSkyFast(reflDir, uFrame, env, false);
            } else {
                float skyUpW = smoothstep(-0.18f, 0.08f, reflDir.y);
                float skyReflMask = max(sunVis * 0.85f, smoothstep(0.10f, 0.35f, luminance(giCol)) * (1.0f - env.nightFactor * 0.55f)) * openRoofW * skyUpW;
                if (skyReflMask > 0.02f) {
                    float3 envRefl = float3(sampleSkyLut(enableClouds ? skyReflLut : skyViewLut, float3(reflDir.x, max(reflDir.y, 0.01f), reflDir.z)));
                    fallbackRefl = lerp(fallbackRefl, envRefl, smoothstep(0.02f, 0.28f, skyReflMask));
                }
            }
        }
        float roughness = clamp(pbr.roughness, 0.04f, 0.92f);
        float ssrMix = clamp(ssrSurf.a * smoothstep(0.38f, 0.10f, roughness), 0.0f, 1.0f);
        float3 reflRadiance = wantPbrSsr ? lerp(fallbackRefl, ssrSurf.rgb, ssrMix) : fallbackRefl;
        float ndotv = saturate(dot(pbrReflNrm, viewDir));
        float3 baseF0 = lerp(float3(pbr.f0Scalar), max(rawLin, float3(0.08f)), pbr.metallic);
        float3 maxF = lerp(max(float3(1.0f - roughness), baseF0), lerp(baseF0, float3(1.0f - roughness), 0.35f), pbr.metallic);
        float3 schlickF = baseF0 + (maxF - baseF0) * pow(saturate(1.0f - ndotv), 5.0f);
        float smoothFade = (1.0f - roughness) * (1.0f - roughness);
        float reflCap = wantPbrSsr ? lerp(lerp(0.62f, 0.74f, openRoofW), 0.74f, ssrMix) : 0.62f;
        float reflWeight = enableRefl ? clamp(pbr.reflectivity * reflectionStrength * smoothFade * lerp(0.85f, 0.78f, pbr.metallic), 0.0f, reflCap) : 0.0f;
        float3 kSpecRefl = clamp(schlickF * reflWeight * lerp(1.0f, 1.12f, pbr.metallic), float3(0.0f), float3(reflCap));
        lit = lit * (float3(1.0f) - kSpecRefl * lerp(0.85f, 0.72f, pbr.metallic)) + reflRadiance * kSpecRefl;
        float3 sunSpecRaw = evalSpecularBrdfGgxDusk(specNormal, viewDir, keyDir, roughness, baseF0) * directCol * sunVisRgb * specularStrength * highlightBoost * 1.52f;
        lit += sunSpecRaw / (float3(1.0f) + max(sunSpecRaw, float3(0.0f)) * 0.30f);

        uint lightCnt = metality_light_total_count(emissiveLights);
        if (specularStrength > 0.01f && lightCnt > 0u && roughness < 0.34f && dist < 22.0f) {
            bool pbrSsrActive = wantPbrSsr && (roughness <= 0.34f) && (pbr.reflectivity >= 0.14f);
            MetalityLightCluster pCluster = metality_light_cluster_query(tileLightGrid, lightCnt, uv, centerViewZ, 8u);
            uint loopCntP = pCluster.count;
            float specRough = max(roughness, 0.12f);
            float a0 = specRough * specRough;
            float areaScale = lerp(0.55f, 0.16f, pbr.metallic);
            uint li0 = 0xFFFFFFFFu, li1 = 0xFFFFFFFFu;
            float pk0 = 0.0f, pk1 = 0.0f;
            float rad0 = 0.5f, rad1 = 0.5f;
            float3 spec0 = float3(0.0f), spec1 = float3(0.0f);
            for (uint ti = 0u; ti < loopCntP; ++ti) {
                uint li = metality_light_cluster_index(tileLightGrid, pCluster, ti);
                if (li >= lightCnt) continue;
                float4 lp = metality_light_pos_power(emissiveLights, li);
                float3 rawToL = lp.xyz - relPos;
                float maxR = evalPointLightMaxRange(lp.w);
                float rawD2 = dot(rawToL, rawToL);
                if (rawD2 >= (maxR + 1.0f) * (maxR + 1.0f) || dot(specNormal, rawToL) <= -0.8f) continue;
                float4 lcPre = metality_light_color_radius(emissiveLights, li);
                float3 specLp = resolveSpecularLightRelPos(lp.xyz, lcPre.w, uFrame.camWorldPos.xyz);
                float3 toL = specLp - relPos;
                float d2 = dot(toL, toL);
                if (d2 >= maxR * maxR || d2 < 0.02f || dot(specNormal, toL) <= 0.0f) continue;
                float lightRad = clamp(lcPre.w, 0.18f, 1.40f);
                float dDist = sqrt(d2);
                float3 lDir = toL / dDist;
                float rFade = evalPointLightWindow(dDist, maxR);
                float attenBase = (lp.w / (d2 + 1.35f)) * rFade * specularStrength * 1.02f;
                if (attenBase <= 0.0005f) continue;
                float areaSpread = clamp(lightRad * areaScale / max(dDist, 0.75f), 0.0f, 0.42f);
                float aArea = saturate(a0 + areaSpread);
                float effRough = sqrt(aArea);
                float areaEnergyNorm = clamp(a0 / max(aArea, 1e-4f), 0.14f, 1.0f) * lerp(1.0f, 1.28f, pbr.metallic);
                float3 specBrdf = evalSpecularBrdfGgxDusk(specNormal, viewDir, lDir, effRough, baseF0) * areaEnergyNorm;
                float specPeakBase = max(specBrdf.r, max(specBrdf.g, specBrdf.b)) * attenBase;
                if (specPeakBase <= 0.00015f || specPeakBase <= pk1) continue;
                float ssrScaleP = pbrSsrActive
                    ? evalSsrSolidSpecSuppress(uFrame, sceneDepthTex, specLp, reflDir, lcPre.w, true)
                    : 1.0f;
                if (ssrScaleP <= 0.005f) continue;
                float atten = attenBase * ssrScaleP;
                float specPeak = specPeakBase * ssrScaleP;
                float3 candSpec = specBrdf * lcPre.rgb * atten;
                if (specPeak > pk0) {
                    pk1 = pk0; li1 = li0; rad1 = rad0; spec1 = spec0;
                    pk0 = specPeak; li0 = li; rad0 = lightRad; spec0 = candSpec;
                } else if (specPeak > pk1) {
                    pk1 = specPeak; li1 = li; rad1 = lightRad; spec1 = candSpec;
                }
            }
            if (li0 < lightCnt) {
                float3 pRayStartW = worldPos + originNrm * 0.08f;
                float3 ptSpecSum = float3(0.0f);
                for (uint si = 0u; si < 2u; ++si) {
                    uint liW = (si == 0u) ? li0 : li1;
                    float pkW = (si == 0u) ? pk0 : pk1;
                    if (liW >= lightCnt || pkW <= 0.00015f || (si == 1u && pkW <= pk0 * 0.22f)) break;
                    float3 lpP = metality_light_pos_power(emissiveLights, liW).xyz;
                    float3 lVisP = float3(1.0f, 1.0f, 1.0f);
                    float3 toLVisP = (camPos + lpP) - pRayStartW;
                    float dVisP = length(toLVisP);
                    if (canSampleVoxels && dVisP > 0.35f) {
                        int maxStepsP = clamp(int(ceil(dVisP * 1.15f)) + 1, 4, 8);
                        lVisP = tracePointLightVoxelVisibilityAndGlassDda(
                            voxelGrid, vOrg, pRayStartW, toLVisP / dVisP, dVisP, hasStainedGlass, maxStepsP);
                    }
                    if (dot(lVisP, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
                    float3 candS = (si == 0u) ? spec0 : spec1;
                    ptSpecSum += (candS * lVisP) * smoothstep(0.00015f, 0.0025f, pkW);
                }
                if (dot(ptSpecSum, float3(1.0f)) > 1e-5f) {
                    float ptSpecDistW = 1.0f - smoothstep(17.0f, 22.0f, dist);
                    ptSpecSum *= ptSpecDistW;
                    float capK = lerp(1.05f, 0.72f, smoothstep(0.32f, 0.12f, roughness) * (0.45f + 0.55f * pbr.metallic));
                    lit += ptSpecSum / (float3(1.0f) + max(ptSpecSum, float3(0.0f)) * capK);
                }
            }
        }
    } else if (enablePbrRain && metality_spec_is_overworld(uFrame.dimensionId) && metality_spec_is_raining(uFrame.rainStrength) && env.rainFactor > 0.05f && surfNormal.y > 0.78f) {
        float rainExpose = canSampleVoxels ? evalSoftRainExposure(voxelGrid, vOrg, worldPos) : 1.0f;
        float2 pw = evalRainPuddleMask(worldPos.xz, env.rainFactor);
        float flatNrmW = smoothstep(0.78f, 0.90f, surfNormal.y);
        pw *= flatNrmW;
        pw.y *= rainExpose;
        pw.x *= smoothstep(0.22f, 0.92f, rainExpose);
        if (pw.y > 0.01f) {
            float4 ssrSurf = enableRefl
                ? sampleFilteredDuskSsrFast(duskReflRaw, duskHalfGbuf, ds.centerUv, centerViewZ, shadedNormal, useFlatShortcut, p00, p10, p01, p11, fr)
                : float4(0.0f);
            float3 fallbackRefl = giCol * lerp(0.76f, 0.48f, openRoofW) + directCol * sunVis * 0.06f + float3(0.005f, 0.008f, 0.012f);
            if (enableRefl && ssrSurf.a < 0.98f && rainExpose > 0.01f && reflDir.y > -0.05f) {
                float3 envRefl = float3(sampleSkyLut(enableClouds ? skyReflLut : skyViewLut, reflDir));
                fallbackRefl = lerp(fallbackRefl, envRefl, rainExpose);
            }
            float3 reflRadiance = lerp(fallbackRefl, ssrSurf.rgb, clamp(ssrSurf.a, 0.0f, 1.0f));
            float2 ripGrad = evalRaindropRippleNormal(worldPos.xz, uFrame.timeSeconds, pw.x);
            float3 puddleNrm = normalize(float3(-ripGrad.x, 1.0f, -ripGrad.y));
            lit *= lerp(1.0f, 0.62f, pw.y * 0.65f + pw.x * 0.35f);
            float ndotvP = saturate(dot(puddleNrm, viewDir));
            float wetMix = 0.28f * pw.y + 0.72f * pw.x;
            float fresP = clamp((0.05f + 0.95f * pow(saturate(1.0f - ndotvP), 4.2f)) * wetMix * (enableRefl ? reflectionStrength : 0.20f), 0.0f, 0.92f);
            lit = lerp(lit, reflRadiance, fresP);

            if (specularStrength > 0.01f) {
                bool rainSsrCov = enableRefl;
                uint pLightCnt = metality_light_total_count(emissiveLights);
                MetalityLightCluster rCluster = metality_light_cluster_query(tileLightGrid, pLightCnt, uv, centerViewZ, 16u);
                uint pLoopCnt = rCluster.count;
                float pRough = lerp(0.24f, 0.055f, pw.x);
                uint liR0 = 0xFFFFFFFFu;
                float pkR0 = 0.0f;
                float3 bestRainSpec = float3(0.0f);
                for (uint ti = 0u; ti < pLoopCnt; ++ti) {
                    uint li = metality_light_cluster_index(tileLightGrid, rCluster, ti);
                    if (li >= pLightCnt) continue;
                    float4 lp = metality_light_pos_power(emissiveLights, li);
                    float4 lcPre = metality_light_color_radius(emissiveLights, li);
                    float3 specLp = resolveSpecularLightRelPos(lp.xyz, lcPre.w, uFrame.camWorldPos.xyz);
                    float3 toL = specLp - relPos;
                    float d2 = dot(toL, toL);
                    float maxR = evalPointLightMaxRange(lp.w);
                    if (d2 >= maxR * maxR || d2 < 0.02f || dot(puddleNrm, toL) <= 0.0f) continue;
                    float dDist = sqrt(d2);
                    float3 lDir = toL / dDist;
                    float rFade = evalPointLightWindow(dDist, maxR);
                    float attenBase = (lp.w / (d2 + 1.15f)) * rFade * (0.25f * pw.y + 0.75f * pw.x) * specularStrength * highlightBoost;
                    if (attenBase <= 0.0005f) continue;
                    float3 specBrdf = evalSpecularBrdfGgxDusk(puddleNrm, viewDir, lDir, pRough, float3(0.04f));
                    float specPeakBase = max(specBrdf.r, max(specBrdf.g, specBrdf.b)) * attenBase;
                    if (specPeakBase <= 0.00015f || specPeakBase <= pkR0) continue;
                    float ssrScaleR = evalSsrSolidSpecSuppress(uFrame, sceneDepthTex, specLp, reflDir, lcPre.w, rainSsrCov);
                    if (ssrScaleR <= 0.005f) continue;
                    float atten = attenBase * ssrScaleR;
                    float specPeakP = specPeakBase * ssrScaleR;
                    if (specPeakP > 0.00015f && specPeakP > pkR0) {
                        pkR0 = specPeakP;
                        liR0 = li;
                        bestRainSpec = specBrdf * lcPre.rgb * atten;
                    }
                }
                if (pkR0 > 0.00015f && liR0 < pLightCnt) {
                    float3 rRayStartW = worldPos + originNrm * 0.08f;
                    float3 lpR = metality_light_pos_power(emissiveLights, liR0).xyz;
                    float3 toLVisR = (camPos + lpR) - rRayStartW;
                    float dVisR = length(toLVisR);
                    float3 lVisR = float3(1.0f, 1.0f, 1.0f);
                    if (canSampleVoxels && dVisR > 0.35f) {
                        int maxStepsR = clamp(int(ceil(dVisR * 1.25f)) + 1, 4, 12);
                        lVisR = tracePointLightVoxelVisibilityAndGlassDda(
                            voxelGrid, vOrg, rRayStartW, toLVisR / dVisR, dVisR, hasStainedGlass, maxStepsR);
                    }
                    if (dot(lVisR, float3(1.0f, 1.0f, 1.0f)) > 0.001f) {
                        lit += (bestRainSpec * lVisR) * smoothstep(0.00015f, 0.0025f, pkR0);
                    }
                }
            }
        }
    } else if (enableRefl && uFrame.dimensionId == 1 && shadedNormal.y > 0.72f) {
        float4 ssrSurf = sampleHalfResBilateral(duskReflRaw, duskHalfGbuf, sceneDepthTex, uFrame, ds.centerUv, relPos, shadedNormal, false);
        float3 reflRadiance = (ssrSurf.a < 0.98f)
            ? lerp(evalDimensionSkyFast(reflDir, uFrame, env, false), ssrSurf.rgb, clamp(ssrSurf.a, 0.0f, 1.0f))
            : ssrSurf.rgb;
        float ndotvE = saturate(dot(shadedNormal, viewDir));
        float fresE = (0.04f + 0.96f * pow(saturate(1.0f - ndotvE), 4.5f)) * 0.28f * reflectionStrength;
        lit = lerp(lit, reflRadiance, clamp(fresE, 0.0f, 0.45f));
    }

    // -------------------------------------------------------------------------
    // 6. Semantic Emission + Atmospheric Fog + Underwater Tint
    // -------------------------------------------------------------------------
    bool isEmissiveSurface = false;
    uint effEmitTag = activeTag;
    uint effEmitSub = (activeTag == 12u) ? activeSub : emitLvl;
    if (effEmitTag >= 14u) {
        if (solidTag == 4u || (solidTag >= 5u && solidTag <= 7u) || (solidTag >= 9u && solidTag <= 11u) || solidTag == 13u) {
            effEmitTag = solidTag;
            effEmitSub = solidSub;
        } else if (canSampleVoxels && luminance(rawSrgb) > 0.78f) {
            int3 deepC = int3(floor(worldPos - surfNormal * 0.14f)) - vOrg;
            if (inVoxelBounds512Common(deepC)) {
                uint dIdx = voxelLinearIndex512Common(deepC);
                uint db = metality_voxel_read_byte(voxelGrid, dIdx);
                uint dTag = metality_voxel_tag(db);
                if (dTag == 4u || (dTag >= 5u && dTag <= 7u) || (dTag >= 9u && dTag <= 11u) || dTag == 13u) {
                    effEmitTag = dTag;
                    effEmitSub = metality_voxel_sub(db);
                }
            }
        }
    }
    bool isMoltenLava = (effEmitTag == 4u && (effEmitSub == 0u || effEmitSub >= 10u));
    float3 semEmit = (effEmitTag >= 14u) ? float3(0.0f) : evaluateSemanticEmission(effEmitTag, effEmitSub, rawSrgb, rawLin, dist, uFrame);
    if (dot(semEmit, float3(1.0f, 1.0f, 1.0f)) > 1e-4f) {
        lit = isMoltenLava ? (semEmit + rawLin * 0.08f) : (max(lit, rawLin * 0.25f) + semEmit);
        isEmissiveSurface = true;
    }

    if (uFrame.dimensionId == 1 && !isEmissiveSurface && solidTag == 0u && spriteTag == 0u && dist < 110.0f) {
        if (max(rawSrgb.r, rawSrgb.b) > 0.35f && rawSrgb.b >= rawSrgb.g * 0.85f) {
            lit = rawLin * 4.2f + float3(0.65f, 0.25f, 1.05f) * 1.8f * max(emissiveScale, 0.5f);
            isEmissiveSurface = true;
        }
    }

    // Subtle underwater tip blend strictly for diagonal submerged seagrass/kelp blades poking above seaSurfaceY
    // inside a water voxel (never solid bank walls, waterlogged cardinal blocks, lily pads, or boats)
    if (uFrame.dimensionId == 0 && uFrame.submergedMode == 0 && canSampleVoxels &&
        worldPos.y > seaSurfaceY - 0.02f && worldPos.y <= uFrame.seaLevel + 0.02f &&
        solidTag == 3u && spriteTag == 3u &&
        abs(surfNormal.y) < 0.55f && abs(surfNormal.x) > 0.25f && abs(surfNormal.z) > 0.25f &&
        rawLin.g > rawLin.r * 1.08f && rawLin.g >= rawLin.b * 0.85f) {
        uint tipCellTag = sampleVoxelTag(voxelGrid, int3(floor(worldPos - float3(0.0f, 0.04f, 0.0f))) - vOrg);
        if (tipCellTag == 3u) {
            float3 tipLight = directCol * max(sunVisRgb, float3(0.0f)) * (0.22f * (1.0f - env.nightFactor * 0.90f)) + giCol * 0.65f;
            float3 subTint = float3(0.048f, 0.34f, 0.42f) * tipLight;
            lit = lerp(lit * float3(0.76f, 0.92f, 0.96f), subTint, 0.22f);
        }
    }

    if (metality_spec_is_overworld(uFrame.dimensionId)) {
        float fogStart = lerp(lerp(58.0f, 42.0f, saturate(env.sunsetFactor + env.goldenFactor * 0.5f)), 34.0f, env.nightFactor);
        fogStart = lerp(fogStart, 28.0f, env.rainFactor * 0.65f);
        float fogDist = max(dist - fogStart, 0.0f);
        float horizDistT = length(relPos.xz);
        float rawFarMelt = smoothstep(0.55f, 0.06f, abs(rayDir.y)) * smoothstep(118.0f, 210.0f, horizDistT) * smoothstep(0.0f, 0.20f, hazeScale);
        if (fogDist > 1e-4f || rawFarMelt > 1e-4f) {
            float outdoorAir = openRoofW;
            float caveFogMask = 1.0f - outdoorAir;
            float farMelt = rawFarMelt * outdoorAir;
            float heightMist = exp(-max(worldPos.y - (uFrame.seaLevel - 2.0f), 0.0f) * 0.045f) * outdoorAir;
            float warmHaze = saturate(env.sunsetFactor + env.goldenFactor * 0.55f);
            float baseHazeCoeff = lerp(lerp(0.00055f, 0.00110f, warmHaze), 0.00135f, env.nightFactor);
            float heightMistCoeff = lerp(lerp(0.00038f, 0.00062f, warmHaze), 0.00075f, env.nightFactor);
            float fogRamp = smoothstep(0.0f, 28.0f, fogDist);
            float valleyFog = (1.0f - exp(-fogDist * (baseHazeCoeff + heightMistCoeff * heightMist + env.rainFactor * 0.0024f) * hazeScale)) * fogRamp;
            float fogW = clamp(valleyFog, 0.0f, 0.78f) * (isEmissiveSurface ? 0.28f : 1.0f);
            float totalFogW = saturate(max(fogW, farMelt * (isEmissiveSurface ? 0.35f : 1.0f)));
            if (totalFogW > 1e-4f) {
                float3 horizonAirDir = normalize(float3(rayDir.x, max(rayDir.y, 0.015f), rayDir.z));
                float3 rawSkyAir = float3(sampleSkyLut(skyViewLut, horizonAirDir));
                float3 dayAerialCap = rawSkyAir / (float3(1.0f, 1.0f, 1.0f) + rawSkyAir * 0.52f);
                float3 aerialCol = lerp(rawSkyAir, dayAerialCap * float3(0.76f, 0.84f, 0.96f), env.dayFactor * (1.0f - env.rainFactor * 0.65f));
                float cosSunF = dot(rayDir, sunDir);
                float sunScat = pow(saturate(cosSunF), 4.0f) * smoothstep(-0.05f, 0.05f, rayDir.y)
                              * (1.0f - env.rainFactor * 0.88f) * (1.0f - env.nightFactor * 0.95f);
                float3 warmMieCol = lerp(float3(0.28f, 0.25f, 0.22f), float3(1.15f, 0.56f, 0.20f), warmHaze);
                aerialCol += warmMieCol * (sunScat * lerp(0.14f, 0.42f, warmHaze));

                float3 exactSkyBg = evalOverworldHorizonFogColor(rayDir, skyViewLut, uFrame, env);
                float3 mistBase = lerp(float3(0.54f, 0.62f, 0.74f), float3(1.15f, 0.64f, 0.32f), env.goldenFactor);
                mistBase = lerp(mistBase, float3(1.52f, 0.66f, 0.24f), env.sunsetFactor);
                mistBase = lerp(mistBase, float3(0.28f, 0.18f, 0.30f), env.twilightFactor * 0.55f);
                float3 mistTint = lerp(aerialCol, mistBase, heightMist * 0.16f);
                float3 nightMist = float3(0.014f, 0.022f, 0.042f) * (0.75f + 0.25f * env.moonFullness);
                mistTint = lerp(mistTint, lerp(aerialCol, nightMist, 0.55f), env.nightFactor * 0.65f);
                mistTint = lerp(mistTint, exactSkyBg, farMelt);
                mistTint = lerp(mistTint, float3(0.003f, 0.005f, 0.008f), caveFogMask);
                lit = lerp(lit, mistTint, totalFogW);
            }
        }
    } else if (uFrame.dimensionId == -1) {
        float fogDist = max(dist - 8.0f, 0.0f);
        float density = lerp(0.0085f, 0.0125f, env.netherSoulFactor);
        float netherFogAmt = 1.0f - exp(-fogDist * density);
        float3 netherHaze = evalNetherSky(normalize(relPos), uFrame, env) * lerp(0.95f, 1.15f, env.netherSoulFactor);
        bool isTinyBillboard = (uFrame.voxelOrigin.w != 0 && dist < 96.0f && solidTag == 0u && spriteTag == 0u && frontTag == 0u && upTag == 0u && maxDepthJump > depth * 0.045f);
        if (isTinyBillboard && !isEmissiveSurface) {
            lit = lerp(max(lit, netherHaze * 0.72f + rawLin * 0.85f), netherHaze, 0.65f);
        } else {
            float emissiveFogScale = isMoltenLava ? 0.34f : (isEmissiveSurface ? 0.22f : 1.0f);
            float fogW = clamp(netherFogAmt, 0.0f, 0.86f) * emissiveFogScale;
            lit = lerp(lit, netherHaze, fogW);
        }
    } else {
        float fogDist = max(dist - 18.0f, 0.0f);
        float endFogAmt = 1.0f - exp(-fogDist * 0.0040f);
        float3 endFogCol = float3(0.40f, 0.16f, 0.62f);
        lit = lerp(lit, endFogCol, clamp(endFogAmt, 0.0f, 0.76f) * (isEmissiveSurface ? 0.30f : 1.0f));
    }

    if (metality_spec_is_submerged(uFrame.submergedMode)) {
        lit = applyMeteorUnderwaterFog(uFrame, env, lit, relPos, worldPos, dist);
    }
    return float4(max(lit, float3(0.0f, 0.0f, 0.0f)), 1.0f);
}
