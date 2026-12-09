// Meteor Dusk Pass 3 — Fast Stylized Binary-Refined Screen-Space Reflections (SSR) for Water, Metals, Stained Glass & Rain Puddles (0.5x, Zero RT)
module meteor_dusk_ssr;
import metality;

#include "lib/meteor_common.slang"
#include "lib/meteor_sky_end_nether.slang"
#include "lib/meteor_water.slang"

ConstantBuffer<MetalityFrame> uFrame;
StructuredBuffer<uint> voxelGrid;
StructuredBuffer<float4> emissiveLights;
StructuredBuffer<float4> waterRipples;
Texture2D<float4> sceneColorTex;
Texture2D<float4> sceneDepthTex;
Texture2D<float4> duskLightingFiltered;
Texture2D<half4> duskHalfGbuf;
Texture2D<half4> skyReflLut;

float4 traceBinaryRefinedSsr(
    MetalityFrame f,
    StructuredBuffer<uint> vGrid,
    int3 vOrg,
    Texture2D<float4> colorTex,
    Texture2D<float4> depthTex,
    Texture2D<float4> lightingTex,
    Texture2D<half4> halfGbufTex,
    Texture2D<half4> skyLutTex,
    float3 startRel,
    float3 reflDir,
    float3 reflNrm,
    float minPlaneDot,
    float ign,
    int maxSteps,
    int refineSteps,
    float minHitRelY
) {
    float3 reflView = mul(f.viewRot, float4(reflDir, 0.0f)).xyz;
    bool isWaterRay = (minHitRelY > -1e5f);
    float backFade = isWaterRay
        ? smoothstep(-0.88f, -0.45f, -reflView.z)
        : smoothstep(-0.985f, -0.78f, -reflView.z);
    if (backFade <= 0.01f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float3 startView = mul(f.viewRot, float4(startRel, 0.0f)).xyz;
    float startZ = -startView.z;
    if (startZ <= 0.08f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float clipMinW = isWaterRay ? 0.12f : 0.24f;
    float maxRayDist = 200.0f;
    if (reflView.z > 1e-5f) {
        maxRayDist = min(maxRayDist, (startZ - clipMinW) / reflView.z);
    }
    if (maxRayDist <= 0.05f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float4 clip0 = mul(f.proj, float4(startView, 1.0f));
    float4 clip1 = mul(f.proj, float4(startView + reflView * maxRayDist, 1.0f));
    if (clip0.w <= 0.08f || clip1.w <= 0.08f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float invW0 = 1.0f / max(clip0.w, 1e-4f);
    float invW1 = 1.0f / max(clip1.w, 1e-4f);
    float2 uv0 = clip0.xy * invW0 * 0.5f + 0.5f;
    float2 uv1 = clip1.xy * invW1 * 0.5f + 0.5f;
    if (uv0.x <= 0.0025f || uv0.x >= 0.9975f || uv0.y <= 0.0025f || uv0.y >= 0.9975f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float2 dUv = uv1 - uv0;
    float sMax = 1.0f;
    if (abs(dUv.x) > 1e-6f) {
        float tx = ((dUv.x > 0.0f ? 0.998f : 0.002f) - uv0.x) / dUv.x;
        sMax = min(sMax, tx);
    }
    if (abs(dUv.y) > 1e-6f) {
        float ty = ((dUv.y > 0.0f ? 0.998f : 0.002f) - uv0.y) / dUv.y;
        sMax = min(sMax, ty);
    }
    if (sMax <= 1e-5f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float tMin = isWaterRay ? 0.06f : 0.055f;
    float denomMin = tMin * (invW0 - invW1) + maxRayDist * invW1;
    float sMin = (abs(denomMin) > 1e-6f) ? clamp((tMin * invW0) / denomMin, 0.0f, sMax * 0.45f) : 0.0f;
    if (sMax <= sMin + 1e-5f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    int2 depthDim = max(metality_tex_size(depthTex), int2(1, 1));
    int2 gbDim = max(metality_tex_size(halfGbufTex), int2(1, 1));
    float pixLen = length(dUv * (sMax - sMin) * float2(depthDim));
    int stepCap = clamp(maxSteps, 16, 80);
    int stepCount = (pixLen < 4.0f) ? min(stepCap, 32) : clamp(int(ceil(pixLen * 1.15f)), 24, stepCap);

    float3 reflViewNrm = mul(f.viewRot, float4(reflNrm, 0.0f)).xyz;
    bool enforceMinY = isWaterRay;
    bool allowTowardCross = (reflView.z > 0.0f);

    float3 hitUvDepth = float3(-1.0f, -1.0f, 0.0f);
    float hitThickConf = 1.0f;
    float3 hitSurfNrm = float3(0.0f, 1.0f, 0.0f);
    bool hasHitNrm = false;
    bool hitIsSilhouetteEdge = false;
    bool found = false;
    float prevS = sMin;
    float prevT = 0.0f;
    float2 prevUv = float2(-1.0f, -1.0f);
    bool prevInFront = true;
    bool prevCanHit = false;
    float prevDiff = -1.0f;
    float prevSceneZ = 1e9f;

    float uPrev = 0.0f;
    for (int i = 0; i < 80; ++i) {
        if (i >= stepCount) break;
        float uJitter = (float(i) + 0.35f + ign * 0.30f) / float(stepCount);
        float uStep = (i + 1 == stepCount) ? 1.0f : clamp(uJitter, uPrev + 1e-4f, 1.0f);
        uPrev = uStep;
        float curS = (i + 1 == stepCount) ? sMax : min(sMin + (sMax - sMin) * (uStep * (0.28f + 0.72f * uStep)), sMax);
        float2 pUv = uv0 + dUv * curS;
        float curInvW = lerp(invW0, invW1, curS);
        float curT = (curS * maxRayDist * invW1) / max(curInvW, 1e-6f);
        float rayZ = -(startView.z + reflView.z * curT);

        int2 gPx = snapDepthCoord(depthDim, pUv);
        float gD = depthTex.Load(int3(gPx, 0)).r;
        bool isSkySample = isSkyDepth(gD);
        bool canHit = false;
        bool sampleInFront = true;
        float curDiff = -1.0f;
        float curSceneZ = 1e9f;
        if (!isSkySample) {
            float3 gView = reconstructViewPos(f, texelCenterUv(gPx, depthDim), gD);
            curSceneZ = -gView.z;
            float rawDiff = rayZ - curSceneZ;
            sampleInFront = (rawDiff <= 0.0f);
            bool yOk = !enforceMinY || (mul(f.invViewRot, float4(gView, 0.0f)).y >= minHitRelY);
            if (yOk && dot(gView - startView, reflViewNrm) >= max(minPlaneDot, isWaterRay ? minPlaneDot : 0.04f)) {
                canHit = true;
                curDiff = rawDiff;
            }
        }
        float stepLen = max(curT - prevT, 0.04f);
        float bracketThick = isWaterRay
            ? clamp(max(0.24f, stepLen * 1.45f + curT * 0.045f), 0.24f, 5.5f)
            : clamp(max(0.38f, stepLen * 1.65f + curT * 0.045f), 0.38f, 6.0f);
        float towardFactor = smoothstep(0.0f, 0.55f, reflView.z);
        float towardCap = isWaterRay
            ? clamp(max(0.38f, stepLen * 1.0f + curT * 0.04f), 0.38f, 3.0f)
            : clamp(max(0.50f, stepLen * 1.20f + curT * 0.042f), 0.50f, 3.5f);
        float frontCrossThick = lerp(bracketThick, min(bracketThick, towardCap), towardFactor);
        bool occluderReentry = !isWaterRay && !prevInFront && !isSkySample && (curSceneZ > prevSceneZ + 0.35f);
        bool frontCross = ((prevInFront || occluderReentry) && canHit && curDiff > 0.0f && curDiff < frontCrossThick);
        float backToFrontPrevMax = isWaterRay ? bracketThick : clamp(bracketThick * 2.8f, 3.0f, 10.0f);
        float backToFrontCurMax = isWaterRay ? bracketThick : clamp(bracketThick * 2.2f, 2.5f, 8.0f);
        bool backToFront = (isWaterRay ? allowTowardCross : (reflView.z > -0.04f)) && prevCanHit && prevDiff > 0.0f && prevDiff < backToFrontPrevMax && !isSkySample && sampleInFront && canHit && (-curDiff) < backToFrontCurMax;
        bool towardExitToSky = allowTowardCross && prevCanHit && prevDiff > 0.0f && prevDiff < frontCrossThick && isSkySample;
        bool grazeExitToSky = !isWaterRay && isSkySample && prevCanHit && prevDiff <= 0.0f && (-prevDiff) < max(0.35f, stepLen * 0.85f);
        if (frontCross || backToFront || towardExitToSky || grazeExitToSky) {
            float sLo = prevS;
            float sHi = curS;
            bool bisectToward = (backToFront || towardExitToSky);
            bool bisectGraze = (!bisectToward && grazeExitToSky);
            bool usePrevInit = towardExitToSky || (backToFront && abs(prevDiff) < abs(curDiff));
            float bestT = usePrevInit ? prevT : curT;
            float2 bestUv = (usePrevInit && prevUv.x >= 0.0f) ? prevUv : pUv;
            float bestDiff = usePrevInit ? prevDiff : curDiff;
            float bestAbsDiff = bisectGraze ? 1e9f : abs(bestDiff);
            bool bisectFoundCross = !bisectGraze;
            for (int b = 0; b < 5; ++b) {
                if (b >= refineSteps) break;
                float sMid = 0.5f * (sLo + sHi);
                float2 mUv = uv0 + dUv * sMid;
                float mInvW = lerp(invW0, invW1, sMid);
                float mT = (sMid * maxRayDist * invW1) / max(mInvW, 1e-6f);
                float mRayZ = -(startView.z + reflView.z * mT);
                int2 mPx = snapDepthCoord(depthDim, mUv);
                float mD = depthTex.Load(int3(mPx, 0)).r;
                if (!isSkyDepth(mD)) {
                    float3 mgView = reconstructViewPos(f, texelCenterUv(mPx, depthDim), mD);
                    float md = mRayZ - (-mgView.z);
                    bool myOk = !enforceMinY || (mul(f.invViewRot, float4(mgView, 0.0f)).y >= minHitRelY);
                    bool mPlaneOk = myOk && (dot(mgView - startView, reflViewNrm) >= max(minPlaneDot, isWaterRay ? minPlaneDot : 0.04f));
                    if (bisectToward) {
                        if (mPlaneOk && abs(md) < bestAbsDiff) {
                            bestAbsDiff = abs(md);
                            bestDiff = md;
                            bestT = mT;
                            bestUv = mUv;
                        }
                        if (md > 0.0f) sLo = sMid; else sHi = sMid;
                    } else {
                        if (mPlaneOk && md > 0.0f && md < frontCrossThick) {
                            bisectFoundCross = true;
                            if (md < bestAbsDiff) {
                                bestAbsDiff = md;
                                bestDiff = md;
                                bestT = mT;
                                bestUv = mUv;
                            }
                            sHi = sMid;
                        } else {
                            sLo = sMid;
                        }
                    }
                } else {
                    if (bisectToward || bisectGraze) {
                        sHi = sMid;
                    } else {
                        sLo = sMid;
                    }
                }
            }
            if (bisectFoundCross) {
                float refinedStep = stepLen * ((refineSteps >= 4) ? 0.0625f : 0.125f);
                float tightThick = isWaterRay
                    ? clamp(max(0.14f, refinedStep * 2.5f + bestT * 0.020f), 0.14f, 0.72f)
                    : max(0.12f, refinedStep * 2.2f + bestT * 0.022f);
                float surfTightThick = tightThick;
                bool isSilhouetteEdge = false;
                bool topEdgeBackface = false;
                if (!isSkySample || !isWaterRay) {
                    int2 hPx = snapDepthCoord(depthDim, bestUv);
                    float hdC = depthTex.Load(int3(hPx, 0)).r;
                    if (!isSkyDepth(hdC)) {
                        int2 pxL = int2(max(hPx.x - 1, 0), hPx.y);
                        int2 pxR = int2(min(hPx.x + 1, depthDim.x - 1), hPx.y);
                        int2 pxD = int2(hPx.x, max(hPx.y - 1, 0));
                        int2 pxU = int2(hPx.x, min(hPx.y + 1, depthDim.y - 1));
                        float hdL = depthTex.Load(int3(pxL, 0)).r;
                        float hdR = depthTex.Load(int3(pxR, 0)).r;
                        float hdD = depthTex.Load(int3(pxD, 0)).r;
                        float hdU = depthTex.Load(int3(pxU, 0)).r;
                        float hdMaxDiff = max(max(abs(hdL - hdC), abs(hdR - hdC)), max(abs(hdD - hdC), abs(hdU - hdC)));
                        float tolH = max(hdC * 0.03f, 5e-6f);
                        isSilhouetteEdge = (hdMaxDiff > max(hdC * 0.04f, 5e-6f));
                        bool vL = (pxL.x < hPx.x) && !isSkyDepth(hdL) && (abs(hdL - hdC) <= tolH);
                        bool vR = (pxR.x > hPx.x) && !isSkyDepth(hdR) && (abs(hdR - hdC) <= tolH);
                        bool vD = (pxD.y < hPx.y) && !isSkyDepth(hdD) && (abs(hdD - hdC) <= tolH);
                        bool vU = (pxU.y > hPx.y) && !isSkyDepth(hdU) && (abs(hdU - hdC) <= tolH);
                        float zC = fastLinearViewZ(f, hdC);
                        float dxZ = (vL || vR)
                            ? abs(zC - fastLinearViewZ(f, (vR && (!vL || abs(hdR - hdC) < abs(hdL - hdC))) ? hdR : hdL))
                            : 0.0f;
                        float dyZ = (vD || vU)
                            ? abs(zC - fastLinearViewZ(f, (vU && (!vD || abs(hdU - hdC) < abs(hdD - hdC))) ? hdU : hdD))
                            : 0.0f;
                        float pixelDz = max(dxZ, dyZ);
                        if (!isWaterRay) {
                            surfTightThick = isSilhouetteEdge
                                ? tightThick
                                : max(tightThick, min(pixelDz * 1.15f + 0.04f, 0.42f));
                            float3 pCView = reconstructViewPos(f, texelCenterUv(hPx, depthDim), hdC);
                            float3 pCWorld = mul(f.invViewRot, float4(pCView, 0.0f)).xyz;
                            bool yUpIsPlus = (mul(f.proj, float4(mul(f.viewRot, float4(0.0f, 1.0f, 0.0f, 0.0f)).xyz, 0.0f)).y >= 0.0f);
                            float hdSkyTop = yUpIsPlus ? hdU : hdD;
                            float hdBodyBot = yUpIsPlus ? hdD : hdU;
                            bool vBodyBot = yUpIsPlus ? vD : vU;
                            topEdgeBackface = (reflDir.y > 0.05f) && (pCWorld.y < -0.05f)
                                           && isSkyDepth(hdSkyTop) && vBodyBot && (hdBodyBot > hdC + hdC * 3e-4f);
                        }
                    }
                }
                if (abs(bestDiff) < surfTightThick && (isWaterRay || bestT > 0.14f || (bestT > 0.07f && abs(bestDiff) < 0.05f))) {
                    int2 hGbPx = clamp(int2(floor(bestUv * float2(gbDim))), int2(0, 0), gbDim - int2(1, 1));
                    half4 hitGb = halfGbufTex.Load(int3(hGbPx, 0));
                    float normalConf = topEdgeBackface ? 0.0f : 1.0f;
                    if (!topEdgeBackface && abs(hitGb.x) > 0.005h) {
                        float hitDot = dot(float3(hitGb.yzw), reflDir);
                        normalConf = isWaterRay
                            ? ((hitDot > 0.42f) ? 0.0f : 1.0f)
                            : (isSilhouetteEdge
                                ? (1.0f - smoothstep(-0.02f, 0.14f, hitDot))
                                : (1.0f - smoothstep(0.18f, 0.45f, hitDot)));
                    }
                    if (normalConf > 0.01f) {
                        hitUvDepth = float3(bestUv, bestT);
                        hitThickConf = (1.0f - smoothstep(surfTightThick * 0.72f, surfTightThick, abs(bestDiff))) * normalConf;
                        hitIsSilhouetteEdge = isSilhouetteEdge;
                        hasHitNrm = (abs(hitGb.x) > 0.005h);
                        if (hasHitNrm) {
                            hitSurfNrm = float3(hitGb.yzw);
                        }
                        found = true;
                        break;
                    }
                }
            }
        }
        prevInFront = sampleInFront;
        prevCanHit = canHit;
        prevDiff = curDiff;
        prevSceneZ = curSceneZ;
        prevS = curS;
        prevT = curT;
        prevUv = pUv;
    }

    if (!found) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float2 hUv = hitUvDepth.xy;
    int2 cDim = max(metality_tex_size(colorTex), int2(1, 1));
    int2 cPx = snapDepthCoord(cDim, hUv);
    int2 ltDim = max(metality_tex_size(lightingTex), int2(1, 1));
    int2 ltPx = snapDepthCoord(ltDim, hUv);
    float3 hitSrgb = hitIsSilhouetteEdge
        ? colorTex.Load(int3(cPx, 0)).rgb
        : colorTex.SampleLevel(metality_linear_clamp, hUv, 0.0f).rgb;
    float3 hitAlb = srgbToLinear(hitSrgb);
    float4 hitLt = hitIsSilhouetteEdge
        ? lightingTex.Load(int3(ltPx, 0))
        : lightingTex.SampleLevel(metality_linear_clamp, hUv, 0.0f);
    float hitSunVis = clamp(hitLt.a, 0.0f, 1.0f);
    if (hitLt.a < -0.5f) {
        hitLt = float4(0.0f, 0.0f, 0.0f, 0.0f);
        hitSunVis = 0.0f;
    }
    MeteorEnvFactors env = analyzeMeteorEnv(f);
    float3 directCol = evalMeteorDirectLight(f, env);
    float3 sunDirH = normalize(f.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 keyDirH = sunDirH;
    if (sunDirH.y < -0.05f && f.dimensionId == 0) {
        keyDirH = normalize(f.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    } else if (f.dimensionId == 1) {
        keyDirH = getMeteorBlackHoleDir();
    }
    float hitNdotl = hasHitNrm ? max(dot(hitSurfNrm, keyDirH), 0.0f) : 0.65f;

    float3 hitRadiance = hitAlb * (directCol * hitSunVis * hitNdotl * 0.92f + hitLt.rgb * 1.05f + float3(0.006f, 0.009f, 0.014f));
    bool hitIsEmit = false;
    if ((f.voxelOrigin.w & 1) != 0) {
        float3 hitW = f.camWorldPos.xyz + startRel + reflDir * hitUvDepth.z;
        uint hitTag = 0u, hitSub = 0u;
        int3 hc0 = int3(floor(hitW - reflDir * 0.04f)) - vOrg;
        if (inVoxelBounds512Common(hc0)) {
            uint hIdx = voxelLinearIndex512Common(hc0);
            uint hb = metality_voxel_read_byte(vGrid, hIdx);
            hitTag = metality_voxel_tag(hb);
            hitSub = metality_voxel_sub(hb);
        }
        hitIsEmit = (hitTag == 4u || (hitTag >= 5u && hitTag <= 7u) || (hitTag >= 9u && hitTag <= 11u) || hitTag == 13u);
        if (hitIsEmit) {
            hitRadiance += evaluateSemanticEmission(hitTag, hitSub, hitSrgb, hitAlb, hitUvDepth.z, f) * 0.45f;
        }
    }
    float reflHazeStart = 20.0f;
    float reflFogW = clamp((1.0f - exp(-max(hitUvDepth.z - reflHazeStart, 0.0f) * (0.011f + env.rainFactor * 0.010f))) * 0.72f, 0.0f, 0.72f);
    if (f.dimensionId == 0 && reflFogW > 0.001f) {
        float3 hazeDir = normalize(float3(reflDir.x, max(reflDir.y, 0.02f), reflDir.z));
        float3 skyHaze = float3(sampleSkyLut(skyLutTex, hazeDir));
        hitRadiance = lerp(hitRadiance, skyHaze, reflFogW);
    }
    float hitLum = luminance(hitRadiance);
    float maxHitLum = hitIsEmit ? 2.4f : 1.6f;
    if (hitLum > 0.85f) {
        float targetLum = 0.85f + (hitLum - 0.85f) / (1.0f + (hitLum - 0.85f) / max(maxHitLum - 0.85f, 0.2f));
        hitRadiance *= targetLum / hitLum;
    }

    float2 edge = abs(hUv * 2.0f - 1.0f);
    float edgeFade = isWaterRay
        ? saturate(1.0f - smoothstep(0.84f, 0.99f, max(edge.x, edge.y)))
        : saturate(1.0f - smoothstep(0.95f, 0.998f, max(edge.x, edge.y)));
    float rangeFade = isWaterRay
        ? (1.0f - smoothstep(130.0f, 195.0f, hitUvDepth.z))
        : (1.0f - smoothstep(145.0f, 198.0f, hitUvDepth.z));
    float distFade = exp(-hitUvDepth.z * 0.0025f);
    float hitViewZ = -(startView.z + reflView.z * hitUvDepth.z);
    float nearFade = isWaterRay ? smoothstep(0.16f, 0.45f, hitViewZ) : smoothstep(0.24f, 0.55f, hitViewZ);
    float conf = clamp(edgeFade * distFade * rangeFade * hitThickConf * backFade * nearFade, 0.0f, 1.0f);
    return float4(max(hitRadiance, float3(0.0f)), conf);
}

float4 traceDuskVoxelEnvRefl(
    MetalityFrame f,
    MeteorEnvFactors env,
    StructuredBuffer<uint> vGrid,
    int3 vOrg,
    StructuredBuffer<float4> eLights,
    Texture2D<half4> skyLutTex,
    float3 worldPos,
    float3 reflDir,
    float3 reflNrm,
    float3 directCol,
    float3 keyDir,
    float3 centerGi,
    float roofOpenW
) {
    float3 startW = worldPos + reflNrm * 0.04f;
    float3 pos = startW - float3(vOrg);
    int3 cell = int3(floor(pos));
    int3 startCell = cell;
    float3 invDir = float3(
        abs(reflDir.x) > 1e-5f ? 1.0f / reflDir.x : 1e5f,
        abs(reflDir.y) > 1e-5f ? 1.0f / reflDir.y : 1e5f,
        abs(reflDir.z) > 1e-5f ? 1.0f / reflDir.z : 1e5f
    );
    int3 stepV = int3(reflDir.x >= 0.0f ? 1 : -1, reflDir.y >= 0.0f ? 1 : -1, reflDir.z >= 0.0f ? 1 : -1);
    float3 tMax = (float3(cell) + float3(stepV.x > 0 ? 1.0f : 0.0f, stepV.y > 0 ? 1.0f : 0.0f, stepV.z > 0 ? 1.0f : 0.0f) - pos) * invDir;
    float3 tDelta = abs(invDir);

    float dist = 0.0f;
    int hitAxis = -1;
    bool hitSolid = false;
    bool hitEmit = false;
    bool hitDirectDone = false;
    uint hitTag = 0u;
    uint hitSub = 0u;
    float hitT = 0.0f;
    float3 hitNrm = -reflDir;
    float3 glassTrans = float3(1.0f, 1.0f, 1.0f);
    float3 glassTintAccum = float3(0.0f, 0.0f, 0.0f);
    float3 rad = float3(0.0f, 0.0f, 0.0f);

    for (int st = 0; st < 60; ++st) {
        if (!inVoxelBounds512Common(cell) || dist > 68.0f) break;
        if (any(cell != startCell)) {
            uint idx = voxelLinearIndex512Common(cell);
            uint b = metality_voxel_read_byte(vGrid, idx);
            if (b != 0u) {
                uint tag = metality_voxel_tag(b);
                uint sub = metality_voxel_sub(b);
                if (!(tag == 14u && sub == 15u)) {
                    if (tag == 8u) {
                        float3 gCol = (sub >= 2u) ? decodeStainedGlassColor(sub) : float3(0.86f, 0.94f, 1.0f);
                        glassTintAccum += glassTrans * gCol * 0.14f;
                        glassTrans = max(glassTrans * lerp(float3(1.0f, 1.0f, 1.0f), gCol, 0.28f), float3(0.45f, 0.45f, 0.45f));
                    } else if (tag == 14u && sub == 0u) {
                        float3 latCol = float3(0.58f, 0.55f, 0.48f);
                        glassTintAccum += glassTrans * latCol * 0.12f;
                        glassTrans = max(glassTrans * 0.78f, float3(0.42f, 0.42f, 0.42f));
                    } else if (tag == 4u || (tag >= 5u && tag <= 7u) || (tag >= 9u && tag <= 11u) || tag == 13u) {
                        float3 emCol = float3(1.30f, 0.92f, 0.50f);
                        if (tag == 4u) emCol = float3(1.60f, 0.50f, 0.09f);
                        else if (tag == 6u) emCol = float3(0.82f, 0.98f, 1.08f);
                        else if (tag == 7u || tag == 10u) emCol = float3(0.30f, 0.94f, 1.18f);
                        else if (tag == 11u) emCol = float3(0.76f, 0.30f, 1.18f);
                        else if (tag == 13u) emCol = float3(0.95f, 0.82f, 1.15f);
                        float eGain = lerp(0.85f, 1.35f, roofOpenW);
                        float3 rawEmitRad = emCol * (eGain / (1.0f + dist * 0.045f));
                        rad = rawEmitRad;
                        hitEmit = true;
                        hitSolid = true;
                        break;
                    } else if (tag == 3u) {
                        float3 skyWater = float3(sampleSkyLut(skyLutTex, float3(reflDir.x, max(reflDir.y, 0.04f), reflDir.z)));
                        rad = lerp(float3(0.05f, 0.20f, 0.32f), skyWater, 0.45f);
                        hitSolid = true;
                        hitDirectDone = true;
                        break;
                    } else {
                        hitTag = tag;
                        hitSub = sub;
                        hitT = dist;
                        if (hitAxis == 0) hitNrm = float3(-float(stepV.x), 0.0f, 0.0f);
                        else if (hitAxis == 1) hitNrm = float3(0.0f, -float(stepV.y), 0.0f);
                        else if (hitAxis == 2) hitNrm = float3(0.0f, 0.0f, -float(stepV.z));
                        hitSolid = true;
                        break;
                    }
                }
            }
        }
        if (tMax.x < tMax.y) {
            if (tMax.x < tMax.z) { dist = tMax.x; tMax.x += tDelta.x; cell.x += stepV.x; hitAxis = 0; }
            else { dist = tMax.z; tMax.z += tDelta.z; cell.z += stepV.z; hitAxis = 2; }
        } else {
            if (tMax.y < tMax.z) { dist = tMax.y; tMax.y += tDelta.y; cell.y += stepV.y; hitAxis = 1; }
            else { dist = tMax.z; tMax.z += tDelta.z; cell.z += stepV.z; hitAxis = 2; }
        }
    }

    uint lightCnt = min(uint(eLights[0].x + 0.5f), 2048u);
    uint roomLightCap = min(lightCnt, 8u);

    float3 evalHallEnv = float3(0.0f, 0.0f, 0.0f);
    if (f.dimensionId == 0) {
        float3 dirSky = evalDirectionalSkyIrradiance(normalize(float3(reflDir.x, max(reflDir.y, 0.0f), reflDir.z)), f, env);
        float upGrad = lerp(0.28f, 0.85f, smoothstep(-0.35f, 0.45f, reflDir.y));
        float3 surfRel = worldPos - f.camWorldPos.xyz;
        float3 hallLight = float3(0.0f, 0.0f, 0.0f);
        uint hallCap = min(lightCnt, 16u);
        for (uint ri = 0u; ri < hallCap; ++ri) {
            float4 lp = eLights[1u + 2u * ri];
            float4 lc = eLights[2u + 2u * ri];
            float3 toL = lp.xyz - surfRel;
            float d2 = dot(toL, toL);
            float maxR = evalPointLightMaxRange(lp.w);
            if (d2 >= maxR * maxR || d2 < 0.04f) continue;
            int3 midC = int3(floor(startW + toL * 0.5f)) - vOrg;
            uint midTag = sampleVoxelTag(vGrid, midC);
            if (isOpaqueShadowVoxelCommon(midTag) && midTag != 2u && midTag != 14u) continue;
            float align = saturate(dot(toL * rsqrt(d2), reflDir));
            float lobe = pow(align, 4.0f);
            hallLight += lc.rgb * (lobe * lp.w / (d2 + 3.2f)) * 1.05f;
        }
        hallLight = hallLight / (float3(1.0f) + max(hallLight, float3(0.0f)) * 0.35f);
        evalHallEnv = max(
            dirSky * (0.20f * upGrad * lerp(0.35f, 1.0f, roofOpenW)) + hallLight + float3(0.012f, 0.015f, 0.022f) * upGrad,
            centerGi * 0.65f
        );
    }

    if (!hitSolid) {
        if (f.dimensionId != 0) {
            rad = evalDimensionSkyFast(reflDir, f, env, false);
        } else {
            float3 endW = startW + reflDir * max(dist, 14.0f);
            int gxEnd = int(floor(endW.x)) - vOrg.x;
            int gzEnd = int(floor(endW.z)) - vOrg.z;
            int endTopY = sampleTopSolidWorldY(vGrid, gxEnd, gzEnd);
            float openEnd = (endTopY <= -9000) ? 1.0f : smoothstep(-1.2f, 2.2f, endW.y - float(endTopY));
            if (openEnd < 0.98f && reflDir.y > 0.04f) {
                float3 farW = endW + reflDir * 10.0f;
                int farTopY = sampleTopSolidWorldY(vGrid, int(floor(farW.x)) - vOrg.x, int(floor(farW.z)) - vOrg.z);
                float farOpen = (farTopY <= -9000) ? 1.0f : smoothstep(-1.2f, 2.2f, farW.y - float(farTopY));
                openEnd = max(openEnd, farOpen * 0.85f);
            }
            float3 skyCol = float3(sampleSkyLut(skyLutTex, float3(reflDir.x, max(reflDir.y, 0.015f), reflDir.z)));
            float3 skyEnv = (reflDir.y >= -0.04f)
                ? skyCol
                : (skyCol * lerp(0.32f, 0.72f, smoothstep(-0.45f, -0.04f, reflDir.y)));
            float roofedSkyMix = smoothstep(0.60f, 0.95f, openEnd) * smoothstep(0.05f, 0.42f, reflDir.y) * 0.42f;
            float skyMix = lerp(roofedSkyMix, openEnd, roofOpenW);
            rad = lerp(evalHallEnv, skyEnv, skyMix);
        }
    } else if (hitEmit) {
        if (f.dimensionId == 0 && roofOpenW < 0.99f) {
            rad = lerp(lerp(evalHallEnv, rad, 0.58f), rad, roofOpenW);
        }
    } else if (!hitDirectDone) {
        float3 hitAlb = float3(0.42f, 0.44f, 0.47f);
        if (hitTag == 2u) {
            hitAlb = float3(0.17f, 0.34f, 0.14f);
        } else if (hitTag == 12u) {
            hitAlb = (hitSub == 1u)
                ? float3(0.76f, 0.58f, 0.14f)
                : ((hitSub == 2u || hitSub == 3u)
                    ? float3(0.60f, 0.65f, 0.70f)
                    : ((hitSub == 4u || hitSub == 5u) ? float3(0.38f, 0.48f, 0.44f) : float3(0.46f, 0.49f, 0.52f)));
        }
        float faceShade = 0.62f + 0.38f * saturate(hitNrm.y * 0.5f + 0.5f) + 0.12f * abs(hitNrm.x);
        float3 hitPosW = startW + reflDir * hitT + hitNrm * 0.08f;
        float hitSkyOpen = (f.dimensionId == -1) ? 0.0f : 1.0f;
        float hitSunVis = (f.dimensionId == -1) ? 0.0f : 1.0f;
        if (f.dimensionId == 0) {
            int topY = sampleTopSolidWorldY(vGrid, int(floor(hitPosW.x)) - vOrg.x, int(floor(hitPosW.z)) - vOrg.z);
            if (topY > -9000 && float(topY) > hitPosW.y + 0.6f) {
                hitSkyOpen = 0.0f;
                if (hitNrm.y < -0.5f) {
                    int hx0 = int(floor(hitPosW.x)) - vOrg.x;
                    int hz0 = int(floor(hitPosW.z)) - vOrg.z;
                    const int2 kSkyOff[4] = { int2(3, 0), int2(-3, 0), int2(0, 3), int2(0, -3) };
                    for (int si = 0; si < 4; ++si) {
                        int sTop = sampleTopSolidWorldY(vGrid, hx0 + kSkyOff[si].x, hz0 + kSkyOff[si].y);
                        if (sTop <= -9000 || float(sTop) <= hitPosW.y + 0.6f) {
                            hitSkyOpen = 0.42f;
                            break;
                        }
                    }
                    if (hitSkyOpen < 0.01f) {
                        const int2 kSkyFar[4] = { int2(7, 0), int2(-7, 0), int2(0, 7), int2(0, -7) };
                        for (int si = 0; si < 4; ++si) {
                            int sTop = sampleTopSolidWorldY(vGrid, hx0 + kSkyFar[si].x, hz0 + kSkyFar[si].y);
                            if (sTop <= -9000 || float(sTop) <= hitPosW.y + 0.6f) {
                                hitSkyOpen = 0.30f;
                                break;
                            }
                        }
                    }
                } else {
                    float3 adjW = hitPosW + hitNrm * 2.0f;
                    int adjTopY = sampleTopSolidWorldY(vGrid, int(floor(adjW.x)) - vOrg.x, int(floor(adjW.z)) - vOrg.z);
                    if (adjTopY <= -9000 || float(adjTopY) <= adjW.y + 0.6f) {
                        hitSkyOpen = 0.28f;
                    }
                }
            }
            if (hitNrm.y < -0.5f && roofOpenW > 0.15f) {
                hitSkyOpen = max(hitSkyOpen, roofOpenW * 0.46f);
            }
            if (hitSkyOpen > 0.5f && dot(hitNrm, keyDir) > 0.02f) {
                if (isSunRayBlockedByHeightmapRoof(vGrid, vOrg, hitPosW, keyDir)) {
                    hitSunVis = 0.0f;
                }
            } else {
                hitSunVis = 0.0f;
            }
        }
        float3 hitRel = hitPosW - f.camWorldPos.xyz;
        float3 hitPt = float3(0.0f, 0.0f, 0.0f);
        for (uint ri = 0u; ri < roomLightCap; ++ri) {
            float4 lp = eLights[1u + 2u * ri];
            float4 lc = eLights[2u + 2u * ri];
            float3 toL = lp.xyz - hitRel;
            float d2 = dot(toL, toL);
            float maxR = evalPointLightMaxRange(lp.w);
            if (d2 >= maxR * maxR || d2 < 0.02f) continue;
            float d = sqrt(d2);
            float3 lDir = toL / d;
            float win = evalPointLightWindow(d, maxR);
            float geom = lerp(0.25f, 1.0f, saturate(dot(hitNrm, lDir)));
            hitPt += lc.rgb * (lp.w / (d2 + 2.4f)) * win * geom;
        }
        hitPt = hitPt / (float3(1.0f) + max(hitPt, float3(0.0f)) * 0.25f);
        float3 hitIrr = directCol * hitSunVis * max(dot(hitNrm, keyDir), 0.0f) * 0.80f
                      + evalDirectionalSkyIrradiance(hitNrm, f, env) * hitSkyOpen * 0.75f
                      + hitPt * 0.85f
                      + float3(0.009f, 0.012f, 0.017f);
        if (roofOpenW < 0.99f) {
            hitIrr = max(hitIrr, centerGi * (0.42f * (1.0f - roofOpenW)));
        }
        float3 rawHit = hitAlb * faceShade * hitIrr;
        if (f.dimensionId == 0) {
            float3 softHit = clamp(rawHit, evalHallEnv * 0.58f, evalHallEnv * 1.65f + float3(0.22f));
            float3 roofedHit = lerp(evalHallEnv, softHit, 0.35f);
            float3 openHit = lerp(rawHit, evalHallEnv, smoothstep(11.0f, 17.5f, hitT));
            rad = lerp(roofedHit, openHit, roofOpenW);
        } else {
            rad = rawHit;
        }
    }

    rad = rad * glassTrans + glassTintAccum;
    float lum = luminance(rad);
    float maxLum = hitEmit ? 2.1f : 1.55f;
    if (lum > 0.85f) {
        float targetLum = 0.85f + (lum - 0.85f) / (1.0f + (lum - 0.85f) / max(maxLum - 0.85f, 0.2f));
        rad *= targetLum / lum;
    }
    return float4(max(rad, float3(0.0f, 0.0f, 0.0f)), hitSolid ? 1.0f : 0.0f);
}

[shader("fragment")]
float4 fsDuskSsr(float4 pixelPos : SV_Position) : SV_Target0 {
    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    MeteorDepthSample ds = loadDepthAtUv(sceneDepthTex, uv);
    float depth = ds.depth;
    float3 rawSrgb = sceneColorTex.Load(int3(ds.px, 0)).rgb;
    float3 rawLin = srgbToLinear(rawSrgb);
    bool isSky = isSkyDepth(depth);

    MeteorEnvFactors env = analyzeMeteorEnv(uFrame);
    float3 rayDir = reconstructSkyWorldDir(uFrame, ds.centerUv);
    float3 camPos = uFrame.camWorldPos.xyz;
    int3 vOrg = uFrame.voxelOrigin.xyz;
    float3 relPos = isSky ? (rayDir * 280.0f) : reconstructRelWorldPos(uFrame, ds.centerUv, depth);
    float3 worldPos = camPos + relPos;
    float terrainT = isSky ? 1e6f : length(relPos);

    float3 surfNormal = isSky ? float3(0.0f, 1.0f, 0.0f) : reconstructFastNormal(uFrame, ds.centerUv, relPos, sceneDepthTex);
    bool canSampleVoxels = ((uFrame.voxelOrigin.w & 1) != 0);
    bool has3dWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & 2) != 0);
    bool hasWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & (2 | 8)) != 0);
    bool checkWater = meteorFeatureWater(uFrame) && hasWaterVoxels && uFrame.submergedMode == 0;
    if (checkWater) {
        int2 gbDim = max(metality_tex_size(duskHalfGbuf), int2(1, 1));
        int2 gbMax = gbDim - int2(1, 1);
        int2 gPx = clamp(int2(pixelPos.xy), int2(0, 0), gbMax);
        bool nearWater = (duskHalfGbuf.Load(int3(gPx, 0)).x < 0.0h);
        if (!nearWater) {
            nearWater = (duskHalfGbuf.Load(int3(clamp(gPx + int2(-1,  0), int2(0, 0), gbMax), 0)).x < 0.0h)
                     || (duskHalfGbuf.Load(int3(clamp(gPx + int2( 1,  0), int2(0, 0), gbMax), 0)).x < 0.0h)
                     || (duskHalfGbuf.Load(int3(clamp(gPx + int2( 0, -1), int2(0, 0), gbMax), 0)).x < 0.0h)
                     || (duskHalfGbuf.Load(int3(clamp(gPx + int2( 0,  1), int2(0, 0), gbMax), 0)).x < 0.0h);
        }
        checkWater = nearWater;
    }

    uint solidTag = 0u;
    uint spriteTag = 0u;
    uint activeTag = 0u;
    uint activeSub = 0u;
    bool isWater = false;
    bool isWaterfallFace = false;
    bool waterDdaBlocked = false;
    float tWater = 1e6f;
    float3 waterGeoNrm = float3(0.0f, 1.0f, 0.0f);
    float2 waterFlowVec = float2(0.0f, 0.0f);
    float seaSurfaceY = uFrame.seaLevel - 0.111111f;
    int seaBlockY = int(floor(uFrame.seaLevel)) - 1;
    bool isGlassSurface = false;

    if (checkWater) {
        if (!isSky && uFrame.voxelOrigin.w != 0) {
            MeteorSurfaceVoxel sv = sampleMeteorSurfaceVoxel(voxelGrid, vOrg, worldPos, rayDir, surfNormal);
            solidTag = sv.solidTag;
            spriteTag = sv.spriteTag;
            activeTag = sv.activeTag;
            activeSub = sv.activeSub;
        }
        isGlassSurface = (!isSky && ((solidTag == 8u) || (solidTag == 0u && activeTag == 8u && activeSub <= 1u)));
        if (uFrame.dimensionId == 0 && !isGlassSurface && camPos.y > seaSurfaceY + 0.01f && rayDir.y < -0.0005f) {
            float tSea = (seaSurfaceY - camPos.y) / rayDir.y;
            if (tSea > 0.04f && tSea < terrainT - 0.015f) {
                float3 probe = camPos + rayDir * tSea - float3(0.0f, 0.08f, 0.0f);
                int3 vc = int3(floor(probe)) - vOrg;
                if (has3dWaterVoxels && inVoxelBounds512Common(vc)) {
                    uint idx = voxelLinearIndex512Common(vc);
                    uint b = metality_voxel_read_byte(voxelGrid, idx);
                    uint tag = metality_voxel_tag(b);
                    uint sub = metality_voxel_sub(b);
                    if (tag == 3u && (sub == 8u || sub == 0u || sub >= 9u)) {
                        int3 vcAbove = vc + int3(0, 1, 0);
                        uint tagAbove = 0u;
                        if (inVoxelBounds512Common(vcAbove)) {
                            uint idxA = voxelLinearIndex512Common(vcAbove);
                            tagAbove = metality_voxel_tag(metality_voxel_read_byte(voxelGrid, idxA));
                        }
                        if (tagAbove != 3u) {
                            isWater = true;
                            tWater = tSea;
                        }
                    }
                } else if (isFarOrHighSeaWaterAt(voxelGrid, vOrg, probe, seaBlockY)) {
                    isWater = true;
                    tWater = tSea;
                }
            }
        }
        if (!isWater && has3dWaterVoxels && rayOverlapsWaterYBounds(uFrame, camPos.y, worldPos.y, rayDir, isSky)) {
            WaterDdaHit wh = traceWaterMacroDda(voxelGrid, vOrg, camPos, rayDir, 0.04f, isSky ? 224.0f : terrainT, uFrame.voxelOrigin.w);
            waterDdaBlocked = wh.blocked;
            if (wh.hit) {
                isWater = true;
                isWaterfallFace = wh.isVertical;
                tWater = wh.t;
                waterGeoNrm = wh.nrm;
                waterFlowVec = wh.flowVec;
            }
        }
        if (!isWater && !waterDdaBlocked && !isGlassSurface && !isSky && rayDir.y < -0.0005f) {
            int twY = sampleTopWaterWorldY(voxelGrid, vOrg, int2(floor(worldPos.xz)));
            if (twY > -9000 && float(twY) + 0.888f > worldPos.y + 0.05f && camPos.y > float(twY) + 0.90f) {
                float lakeSurfY = float(twY) + 0.888f;
                float tLake = (lakeSurfY - camPos.y) / rayDir.y;
                if (tLake > 0.04f && tLake < terrainT - 0.015f) {
                    float3 lakeHit = camPos + rayDir * tLake;
                    if (!inVoxelBounds512Common(int3(floor(lakeHit)) - vOrg)) {
                        int2 lakeXZ = int2(floor(lakeHit.xz));
                        int twHit = sampleTopWaterWorldY(voxelGrid, vOrg, lakeXZ);
                        int topOpHit = sampleTopOpaqueWorldY(voxelGrid, lakeXZ.x - vOrg.x, lakeXZ.y - vOrg.z);
                        if (twHit > -9000 && abs(twHit - twY) <= 1 && topOpHit <= twHit + 1) {
                            isWater = true;
                            tWater = tLake;
                        }
                    }
                }
            }
        }
    }

    uint tier = meteorShadowTier(uFrame);
    int waterSsrSteps = 36;
    int pbrSsrSteps = 44;
    float ign = interleavedGradientNoise(pixelPos.xy, 0.0f);
    float waveHeightScale = clamp(uFrame.surfaceParams.x, 0.0f, 2.5f);
    float rippleStrength = clamp(uFrame.surfaceParams.y, 0.0f, 2.5f);

    if (isWater) {
        float3 surfRel = rayDir * tWater;
        float3 surfWorld = camPos + surfRel;
        float ndotvGeo = clamp(abs(dot(-rayDir, waterGeoNrm)), 0.05f, 1.0f);
        float4 waveData = isWaterfallFace
            ? evalMeteorWaterfallWaves((abs(waterGeoNrm.x) > 0.5f) ? surfWorld.zy : surfWorld.xy, uFrame.timeSeconds, tWater, waveHeightScale)
            : ((length(waterFlowVec) > 0.08f)
                ? evalMeteorFlowingWaves(surfWorld.xz, waterFlowVec, uFrame.timeSeconds, tWater, ndotvGeo, waveHeightScale)
                : evalMeteorWaterWaves(surfWorld.xz, uFrame.timeSeconds, tWater, ndotvGeo, waveHeightScale));

        float2 rGrad = float2(0.0f);
        if (!isWaterfallFace && rippleStrength > 0.01f) {
            uint rcCnt = min(uint(waterRipples[0].x + 0.5f), 64u);
            for (uint ri = 0u; ri < rcCnt; ++ri) {
                float4 rp = waterRipples[1u + ri * 2u];
                if (abs(surfRel.y - rp.y) < 1.6f) {
                    rGrad += evalRippleContribution(surfRel.xz, rp, waterRipples[2u + ri * 2u]).xy * rippleStrength;
                }
            }
        }
        float3 waveNrm = isWaterfallFace
            ? normalize(waterGeoNrm + (abs(waterGeoNrm.x) > 0.5f ? float3(0,0,1) : float3(1,0,0)) * waveData.x + float3(0, waveData.y, 0))
            : normalize(waterGeoNrm + float3(waveData.x - rGrad.x, 0.0f, waveData.z - rGrad.y));

        float3 ssrWaveNrm = isWaterfallFace ? waveNrm : normalize(lerp(waterGeoNrm, waveNrm, exp(-tWater * 0.028f)));
        float3 reflDir = reflect(rayDir, ssrWaveNrm);
        if (!isWaterfallFace && reflDir.y < 0.01f) {
            reflDir = normalize(float3(reflDir.x, 0.01f, reflDir.z));
        }
        float minHitRelY = isWaterfallFace ? -1e6f : (surfRel.y - 0.10f);
        float farSsrFade = isWaterfallFace ? 1.0f : (1.0f - smoothstep(140.0f, 210.0f, tWater));
        float4 ssrHit = (farSsrFade <= 0.01f)
            ? float4(0.0f, 0.0f, 0.0f, 0.0f)
            : traceBinaryRefinedSsr(uFrame, voxelGrid, vOrg, sceneColorTex, sceneDepthTex, duskLightingFiltered, duskHalfGbuf, skyReflLut, surfRel + waterGeoNrm * 0.04f, reflDir, waterGeoNrm, -0.04f, ign, waterSsrSteps, 3, minHitRelY);
        ssrHit.a *= farSsrFade;
        if (ssrHit.a < 0.98f) {
            float surfSkyVis = (uFrame.dimensionId == 0 && canSampleVoxels) ? evalWaterSurfaceSkyVisFast(voxelGrid, vOrg, surfWorld, tWater) : 1.0f;
            float skyReflW = clamp(surfSkyVis * lerp(0.55f, 1.0f, surfSkyVis), 0.0f, 1.0f);
            float3 skyRefl = float3(sampleSkyLut(skyReflLut, reflDir));
            float3 gatedSky = lerp(float3(0.004f, 0.007f, 0.012f), skyRefl, skyReflW);
            float3 compRgb = lerp(gatedSky, ssrHit.rgb, clamp(ssrHit.a, 0.0f, 1.0f));
            return float4(max(compRgb, float3(0.0f)), max(ssrHit.a, skyReflW));
        }
        return ssrHit;
    }

    if (isSky) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if (!checkWater && uFrame.voxelOrigin.w != 0) {
        MeteorSurfaceVoxel sv = sampleMeteorSurfaceVoxel(voxelGrid, vOrg, worldPos, rayDir, surfNormal);
        solidTag = sv.solidTag;
        spriteTag = sv.spriteTag;
        activeTag = sv.activeTag;
        activeSub = sv.activeSub;
    }
    bool isOpaqueGlass = (solidTag == 8u) || (solidTag == 0u && activeTag == 8u && activeSub <= 1u);

    bool enablePbrRain = meteorFeaturePbrRain(uFrame);
    MeteorPbrMaterial pbr = enablePbrRain ? decodePbrMaterial(activeTag, activeSub, rawSrgb, rawLin) : decodePbrMaterial(0u, 0u, rawSrgb, rawLin);

    bool isRainGround = (enablePbrRain && uFrame.dimensionId == 0 && env.rainFactor > 0.05f && surfNormal.y > 0.78f && !pbr.active && !isOpaqueGlass);
    float2 rainPw = isRainGround ? evalRainPuddleMask(worldPos.xz, env.rainFactor) : float2(0.0f);
    if (rainPw.y > 0.01f && canSampleVoxels) {
        float rainExpose = evalSoftRainExposure(voxelGrid, vOrg, worldPos);
        rainPw = float2(rainPw.x * smoothstep(0.22f, 0.92f, rainExpose), rainPw.y * rainExpose);
    }
    bool isRainWet = (rainPw.y > 0.01f);

    bool pbrGlossy = pbr.active && (pbr.roughness <= 0.36f) && (pbr.reflectivity >= 0.14f);
    if (!pbrGlossy && !isOpaqueGlass && !isRainWet && !(uFrame.dimensionId == 1 && surfNormal.y > 0.72f)) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float3 absN = abs(surfNormal);
    float3 cardN = (absN.y >= absN.x && absN.y >= absN.z)
        ? float3(0.0f, (surfNormal.y >= 0.0f) ? 1.0f : -1.0f, 0.0f)
        : ((absN.x >= absN.z)
            ? float3((surfNormal.x >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f)
            : float3(0.0f, 0.0f, (surfNormal.z >= 0.0f) ? 1.0f : -1.0f));
    if (dot(cardN, -rayDir) < 0.0f) cardN = -cardN;
    float flatSnap = smoothstep(0.68f, 0.86f, saturate(dot(surfNormal, cardN)));
    float3 reflNrm = normalize(lerp(surfNormal, cardN, flatSnap));
    if (isRainWet) {
        float2 rip = evalRaindropRippleNormal(worldPos.xz, uFrame.timeSeconds, rainPw.x);
        reflNrm = normalize(reflNrm + float3(-rip.x, 0.0f, -rip.y));
    }
    float3 reflDir = reflect(rayDir, reflNrm);
    int steps = isOpaqueGlass ? 64 : pbrSsrSteps;
    float ndotvSsr = saturate(dot(-rayDir, reflNrm));
    float startOff = lerp(0.12f, 0.09f, smoothstep(0.12f, 0.45f, ndotvSsr));
    float planeBias = lerp(0.085f, 0.075f, smoothstep(0.12f, 0.45f, ndotvSsr));
    float4 ssrHit = traceBinaryRefinedSsr(uFrame, voxelGrid, vOrg, sceneColorTex, sceneDepthTex, duskLightingFiltered, duskHalfGbuf, skyReflLut, relPos + reflNrm * startOff, reflDir, reflNrm, planeBias, ign, steps, 5, -1e6f);
    float voxelDistW = 1.0f - smoothstep(80.0f, 130.0f, terrainT);
    if ((pbrGlossy || isOpaqueGlass) && !isRainWet && ssrHit.a < 0.96f && canSampleVoxels && voxelDistW > 0.01f) {
        float roofOpenW = (uFrame.dimensionId == 0) ? evalSoftSolidSkyExposureFast(voxelGrid, vOrg, worldPos + reflNrm * 0.06f) : 1.0f;
        float indoorVoxW = (uFrame.dimensionId == 0)
            ? ((1.0f - smoothstep(0.35f, 0.85f, roofOpenW)) * voxelDistW)
            : voxelDistW;
        float3 sunDirW = normalize(uFrame.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
        float3 keyDirW = sunDirW;
        if (sunDirW.y < -0.05f && uFrame.dimensionId == 0) {
            keyDirW = normalize(uFrame.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
        } else if (uFrame.dimensionId == 1) {
            keyDirW = getMeteorBlackHoleDir();
        }
        float3 directColW = evalMeteorDirectLight(uFrame, env);
        int2 ltMax = max(metality_tex_size(duskLightingFiltered), int2(1, 1)) - int2(1, 1);
        float4 centerLt = duskLightingFiltered.Load(int3(clamp(int2(pixelPos.xy), int2(0, 0), ltMax), 0));
        float3 centerGi = (centerLt.a >= -0.5f) ? max(centerLt.rgb, float3(0.0f)) : float3(0.0f);
        float4 worldReflHit = traceDuskVoxelEnvRefl(uFrame, env, voxelGrid, vOrg, emissiveLights, skyReflLut, worldPos, reflDir, reflNrm, directColW, keyDirW, centerGi, roofOpenW);
        float hitVoxW = (worldReflHit.w > 0.5f) ? (0.88f * voxelDistW) : 0.0f;
        float envAlpha = max(lerp(0.78f, 0.92f, roofOpenW) * indoorVoxW, hitVoxW);
        if (envAlpha > 0.01f) {
            float outAlpha = max(ssrHit.a, envAlpha);
            float wSsr = ssrHit.a;
            float wEnv = max(envAlpha - ssrHit.a, 0.0f);
            float3 merged = (outAlpha > 1e-4f) ? ((ssrHit.rgb * wSsr + worldReflHit.rgb * wEnv) / (wSsr + wEnv)) : ssrHit.rgb;
            return float4(max(merged, float3(0.0f, 0.0f, 0.0f)), outAlpha);
        }
    }
    return ssrHit;
}
