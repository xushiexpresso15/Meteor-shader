// Meteor Shader Pass 3 — Quarter-Res 3D World-Space Forest Volumetric Shafts + Crepuscular Cloud Rays
module meteor_volumetric_godrays;
import metality;

#include "lib/meteor_common.slang"

ConstantBuffer<MetalityFrame> uFrame;
StructuredBuffer<uint> voxelGrid;
Texture2D<float4> sceneDepthTex;
Texture2D<half4> cloudsQres;

float evalGodrayPointSunVis(StructuredBuffer<uint> vGrid, int3 vOrg, float3 posW, float3 sunDir) {
    int gx0 = int(floor(posW.x)) - vOrg.x;
    int gz0 = int(floor(posW.z)) - vOrg.z;
    if (gx0 < 0 || gx0 >= 512 || gz0 < 0 || gz0 >= 512) {
        return 1.0f;
    }
    float vis = 1.0f;
    int top0 = sampleTopOpaqueWorldY(vGrid, gx0, gz0);
    if (top0 > -9000) {
        vis *= 1.0f - smoothstep(posW.y - 0.3f, posW.y + 1.2f, float(top0));
    }
    float slopeScale = clamp(1.0f / max(sunDir.y, 0.16f), 1.0f, 3.0f);
    float t1 = min(4.5f * slopeScale, 15.0f);
    float3 q1 = posW + sunDir * t1;
    int gx1 = int(floor(q1.x)) - vOrg.x;
    int gz1 = int(floor(q1.z)) - vOrg.z;
    if (gx1 >= 0 && gx1 < 512 && gz1 >= 0 && gz1 < 512) {
        int top1 = sampleTopOpaqueWorldY(vGrid, gx1, gz1);
        if (top1 > -9000) {
            vis *= 1.0f - smoothstep(q1.y - 0.3f, q1.y + 1.2f, float(top1));
        }
    }
    float t2 = min(14.0f * slopeScale, 36.0f);
    float3 q2 = posW + sunDir * t2;
    int gx2 = int(floor(q2.x)) - vOrg.x;
    int gz2 = int(floor(q2.z)) - vOrg.z;
    if (gx2 >= 0 && gx2 < 512 && gz2 >= 0 && gz2 < 512) {
        int top2 = sampleTopOpaqueWorldY(vGrid, gx2, gz2);
        if (top2 > -9000) {
            vis *= 1.0f - smoothstep(q2.y - 0.3f, q2.y + 1.2f, float(top2));
        }
    }
    return vis;
}

[shader("fragment")]
float4 fsVolumetricGodrays(float4 pixelPos : SV_Position) : SV_Target0 {
    float godrayStrength = clamp(uFrame.userParams.y, 0.0f, 2.0f);
    if (!meteorFeatureGodrays(uFrame) || godrayStrength < 0.01f || uFrame.submergedMode == 2) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    MeteorEnvFactors env = analyzeMeteorEnv(uFrame);
    float3 viewDir = reconstructSkyWorldDir(uFrame, uv);

    float3 lightDir = normalize(uFrame.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 shaftTint = lerp(float3(1.12f, 1.00f, 0.80f), float3(2.15f, 1.26f, 0.50f), env.goldenFactor);
    shaftTint = lerp(shaftTint, float3(2.75f, 1.10f, 0.32f), saturate(env.sunsetFactor * 0.92f));
    float activeIntensity = (1.0f - env.rainFactor * 0.78f) * (1.0f - env.thunderFactor * 0.25f);
    bool isLunarMode = false;

    if (uFrame.dimensionId == 0) {
        if (lightDir.y < -0.08f) {
            isLunarMode = true;
            lightDir = normalize(uFrame.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
            shaftTint = float3(0.32f, 0.46f, 0.78f);
            activeIntensity *= 0.12f * smoothstep(-0.04f, 0.18f, lightDir.y) * (0.65f + 0.35f * env.moonFullness);
        } else {
            float elevGain = lerp(0.95f, 1.24f, env.goldenFactor);
            elevGain = lerp(elevGain, 1.48f, env.sunsetFactor);
            activeIntensity *= smoothstep(-0.08f, 0.06f, lightDir.y) * elevGain;
        }
        if (uFrame.submergedMode == 1) {
            shaftTint *= float3(0.45f, 0.92f, 1.05f);
            activeIntensity *= 1.45f;
        }
    } else if (uFrame.dimensionId == 1) {
        lightDir = getMeteorBlackHoleDir();
        shaftTint = float3(0.95f, 0.56f, 1.45f);
        activeIntensity = 0.95f;
    } else {
        lightDir = normalize(float3(0.20f, 0.62f, -0.76f));
        float3 crimsonShaft = float3(1.15f, 0.34f, 0.08f);
        float3 warpedShaft = float3(0.18f, 0.74f, 0.68f);
        float3 soulShaft = float3(0.26f, 0.86f, 0.86f);
        shaftTint = lerp(lerp(crimsonShaft, warpedShaft, env.netherWarpedFactor), soulShaft, env.netherSoulFactor);
        activeIntensity = 0.45f;
    }

    if (activeIntensity <= 0.01f) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    // Early-out BEFORE depth/voxel/cloud fetches when looking away from light source
    float facing = dot(viewDir, lightDir);
    if (facing <= 0.08f) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    // 4-tap 2x2 depth footprint removes 0.25x nearest-depth aliasing on thin leaves, glass panes, and silhouettes
    float2 qTexel = float2(1.0f / max(float(uFrame.width), 1.0f), 1.0f / max(float(uFrame.height), 1.0f));
    float2 dOff = qTexel * 0.35f;
    float d0 = sceneDepthTex.SampleLevel(metality_nearest_clamp, clamp(uv + float2(-dOff.x, -dOff.y), 0.001f, 0.999f), 0.0f).r;
    float d1 = sceneDepthTex.SampleLevel(metality_nearest_clamp, clamp(uv + float2( dOff.x, -dOff.y), 0.001f, 0.999f), 0.0f).r;
    float d2 = sceneDepthTex.SampleLevel(metality_nearest_clamp, clamp(uv + float2(-dOff.x,  dOff.y), 0.001f, 0.999f), 0.0f).r;
    float d3 = sceneDepthTex.SampleLevel(metality_nearest_clamp, clamp(uv + float2( dOff.x,  dOff.y), 0.001f, 0.999f), 0.0f).r;
    float4 clipRay = float4(uv.x * 2.0f - 1.0f, uv.y * 2.0f - 1.0f, 0.5f, 1.0f);
    float4 vRayH = mul(uFrame.invProj, clipRay);
    float vRayScale = length(vRayH.xyz) / max(abs(vRayH.z), 1e-6f);

    float skyCount = 0.0f;
    float geomDistSum = 0.0f;
    float geomCount = 0.0f;
    if (isSkyDepth(d0)) { skyCount += 1.0f; } else { geomDistSum += fastLinearViewZ(uFrame, d0); geomCount += 1.0f; }
    if (isSkyDepth(d1)) { skyCount += 1.0f; } else { geomDistSum += fastLinearViewZ(uFrame, d1); geomCount += 1.0f; }
    if (isSkyDepth(d2)) { skyCount += 1.0f; } else { geomDistSum += fastLinearViewZ(uFrame, d2); geomCount += 1.0f; }
    if (isSkyDepth(d3)) { skyCount += 1.0f; } else { geomDistSum += fastLinearViewZ(uFrame, d3); geomCount += 1.0f; }
    float skyFrac = skyCount * 0.25f;
    float geomDist = (geomCount > 0.5f) ? min((geomDistSum / geomCount) * vRayScale, 280.0f) : 280.0f;

    // Static 2x2 ordered Bayer dither + spatial tent blur in final_tonemap.slang eliminates shimmer & grain completely
    uint2 pPx = uint2(pixelPos.xy);
    float bayer = float(((pPx.x & 1u) * 2u + (pPx.y & 1u) * 3u) & 3u) * 0.25f + 0.125f;
    float dither = 0.20f + bayer * 0.60f;
    bool canSampleVoxels = ((uFrame.voxelOrigin.w & 1) != 0);
    int3 vOrg = uFrame.voxelOrigin.xyz;
    float3 camPos = uFrame.camWorldPos.xyz;

    // Component A: Silky 3D World-Space Heightmap-Shadowed Forest Volumetric Shafts
    float3 vol3DShaft = float3(0.0f, 0.0f, 0.0f);
    bool rayHasOpenSky = !isColumnSkyBlockedFast(voxelGrid, vOrg, camPos + viewDir * min(geomDist * 0.25f, 4.0f))
                      || !isColumnSkyBlockedFast(voxelGrid, vOrg, camPos + viewDir * min(geomDist * 0.50f, 16.0f))
                      || !isColumnSkyBlockedFast(voxelGrid, vOrg, camPos + viewDir * min(geomDist * 0.85f, 32.0f));
    if (uFrame.dimensionId == 0 && canSampleVoxels && !rayHasOpenSky && skyFrac <= 0.01f) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    if (uFrame.dimensionId == 0 && !isLunarMode && canSampleVoxels && uFrame.submergedMode == 0 &&
        lightDir.y > 0.01f && geomDist > 4.0f && rayHasOpenSky) {
        int volSteps = 6;
        float maxT = min(geomDist, 96.0f);
        float startT = 3.5f;
        float span = max(maxT - startT, 0.5f);
        float invSteps = 1.0f / float(volSteps);
        float volAcc = 0.0f;
        float prevT = startT;
        for (int vi = 0; vi < 6; ++vi) {
            float s = (float(vi) + bayer) * invSteps;
            float t = startT + span * (0.28f * s + 0.72f * s * s);
            float sNext = (float(vi) + 1.0f) * invSteps;
            float tNext = startT + span * (0.28f * sNext + 0.72f * sNext * sNext);
            float stepLen = max(tNext - prevT, 0.5f);
            prevT = tNext;

            float3 pW = camPos + viewDir * t;
            float stepLit = evalGodrayPointSunVis(voxelGrid, vOrg, pW, lightDir);
            if (stepLit > 0.01f) {
                float nearRamp = smoothstep(3.5f, 14.0f, t);
                float pathAtten = exp(-t * 0.016f);
                float heightWeight = exp(-max(pW.y - (uFrame.seaLevel + 12.0f), 0.0f) * 0.065f);
                volAcc += stepLit * stepLen * nearRamp * heightWeight * pathAtten;
            }
        }
        float cosF = saturate(facing);
        float facingFade = smoothstep(0.08f, 0.52f, facing);
        facingFade *= facingFade;
        float hgG = 0.80f;
        float hgG2 = hgG * hgG;
        float hgPhase = (1.0f - hgG2) / (4.0f * METEOR_PI * pow(max(1.0f + hgG2 - 2.0f * hgG * cosF, 0.05f), 1.5f));
        float volPhase = (2.15f * hgPhase + 0.55f * pow(cosF, 8.0f)) * facingFade;
        float lowSunVolBoost = lerp(0.025f, 1.12f, saturate(env.goldenFactor * 0.72f + env.sunsetFactor));
        float3 volTint = lerp(float3(1.05f, 0.94f, 0.76f), float3(1.95f, 1.06f, 0.38f), env.goldenFactor);
        volTint = lerp(volTint, float3(2.25f, 1.02f, 0.24f), saturate(env.sunsetFactor * 0.92f));
        float distVis = smoothstep(3.5f, 14.0f, geomDist);
        float skyDamp = lerp(1.0f, 0.32f, skyFrac);
        vol3DShaft = volTint * ((volAcc * 0.0021f) * volPhase * lowSunVolBoost * distVis * skyDamp * (1.0f - env.rainFactor * 0.82f) * godrayStrength);
    }

    // Component B: 12-step radial screen-space crepuscular rays (sky/clouds/End/Nether/underwater)
    float3 screenShaft = float3(0.0f, 0.0f, 0.0f);
    float2 lightUv = worldToScreenUv(uFrame, lightDir * 300.0f);
    float2 delta = uv - lightUv;
    float deltaLen = length(delta);
    float offScreenFade = 1.0f - smoothstep(0.80f, 1.85f, deltaLen);
    bool useCloudOcc = (uFrame.dimensionId == 0) && meteorFeatureClouds(uFrame);

    if (offScreenFade > 0.01f && facing > 0.12f) {
        int NUM_STEPS = 8;
        float marchFrac = min(0.78f, 0.78f / max(deltaLen, 1.0f));
        float2 stepUv = delta * (marchFrac / float(NUM_STEPS));
        float2 curUv = uv - stepUv * dither;

        float accumShaft = 0.0f;
        float weightSum = 0.0f;
        float decay = 1.0f;
        for (int i = 0; i < 8; ++i) {
            curUv -= stepUv;
            float2 clamped = clamp(curUv, float2(0.002f, 0.002f), float2(0.998f, 0.998f));
            float d = sceneDepthTex.SampleLevel(metality_nearest_clamp, clamped, 0.0f).r;
            float vis = 0.0f;
            if (isSkyDepth(d)) {
                vis = 1.0f;
                if (useCloudOcc) {
                    float cAlpha = float(cloudsQres.SampleLevel(metality_linear_clamp, clamped, 0.0f).a);
                    vis = 1.0f - cAlpha * 0.72f;
                }
            }
            accumShaft += vis * decay;
            weightSum += decay;
            decay *= 0.91f;
        }

        float shaftVis = accumShaft / max(weightSum, 1e-4f);
        if (shaftVis > 0.005f) {
            shaftVis = pow(saturate(shaftVis), 0.96f);
            float cosPos = saturate(facing);
            float wideLobeW = (uFrame.dimensionId == 0 && !isLunarMode) ? lerp(0.38f, 0.14f, env.dayFactor) : 0.38f;
            float angularPhase = (pow(cosPos, 5.5f) * wideLobeW + pow(cosPos, 14.0f) * 0.44f + pow(cosPos, 32.0f) * 0.18f)
                               * smoothstep(0.28f, 0.65f, facing);
            if (uFrame.dimensionId == 1) {
                float angToBh = acos(clamp(facing, -1.0f, 1.0f));
                angularPhase *= smoothstep(0.165f, 0.235f, angToBh);
            }
            float centerCloudAlpha = (skyFrac > 0.01f && useCloudOcc)
                ? float(cloudsQres.SampleLevel(metality_linear_clamp, uv, 0.0f).a)
                : 0.0f;
            float middaySkyDamp = (uFrame.dimensionId == 0 && !isLunarMode) ? lerp(1.0f, 0.08f, env.dayFactor) : 1.0f;
            float middayGeomDamp = (uFrame.dimensionId == 0 && !isLunarMode) ? lerp(1.0f, 0.09f, env.dayFactor) : 1.0f;
            float skyWeight = lerp(0.08f, 0.72f, saturate(centerCloudAlpha * 1.35f)) * middaySkyDamp;
            float geomOnlyWeight = smoothstep(18.0f, 52.0f, geomDist) * 0.68f * (isLunarMode ? 0.14f : 1.0f) * middayGeomDamp;
            float geomWeight = lerp(geomOnlyWeight, skyWeight, skyFrac);

            float rayEnergy = shaftVis * angularPhase * offScreenFade * activeIntensity * godrayStrength * geomWeight;
            screenShaft = max(shaftTint * rayEnergy * 0.78f, float3(0.0f, 0.0f, 0.0f));
        }
    }

    float3 totalShaft = vol3DShaft + screenShaft;
    float3 softShaft = totalShaft / (float3(1.0f, 1.0f, 1.0f) + totalShaft * 0.55f);
    return float4(max(softShaft, float3(0.0f, 0.0f, 0.0f)), 1.0f);
}
