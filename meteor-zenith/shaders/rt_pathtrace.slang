// Meteor Shader Pass 1 — Half-Res Hardware BVH Ray Tracing (3D Liquid Wave + Ripple Reflections, PBR Metal/Glass Reflections, Stained-Glass Tinted NEE, 1-Bounce GI & 512x128x512 Voxel DDA Fallback)
module meteor_rt_pathtrace;
import metality;

#include "lib/meteor_common.slang"
#include "lib/meteor_sky_end_nether.slang"
#include "lib/meteor_water.slang"

ConstantBuffer<MetalityFrame> uFrame;
RaytracingAccelerationStructure sceneTlas;
StructuredBuffer<uint> quadMeta;
StructuredBuffer<uint> instanceMetaOffsets;
StructuredBuffer<uint> voxelGrid;
StructuredBuffer<float4> emissiveLights;
StructuredBuffer<float4> waterRipples;
StructuredBuffer<float4> entityShadowCasters;
StructuredBuffer<uint> tileLightGrid;
Texture2D<float4> sceneColorTex;
Texture2D<float4> sceneDepthTex;
Texture2D<half4> skyViewLut;
Texture2D<half4> skyReflLut;
RWTexture2D<float4> outGiShadow;
RWTexture2D<float4> outReflection;
RWTexture2D<float4> outSunVis;
RWTexture2D<half4> outGbuf;

float3 evalSmoothGlassGain(float3 tint) {
    float minC = min(tint.r, min(tint.g, tint.b));
    float maxC = max(tint.r, max(tint.g, tint.b));
    float sat = saturate((1.0f - minC) * 2.2f + (maxC - minC) * 1.6f);
    float3 rich = pow(max(tint, float3(0.02f, 0.02f, 0.02f)), float3(1.22f, 1.22f, 1.22f)) * 1.28f;
    return lerp(tint, rich, smoothstep(0.03f, 0.24f, sat));
}

float3 decodeRtFaceNormal(uint fdir) {
    if (fdir == 0u) return float3(-1.0f, 0.0f, 0.0f);
    if (fdir == 1u) return float3( 1.0f, 0.0f, 0.0f);
    if (fdir == 2u) return float3( 0.0f,-1.0f, 0.0f);
    if (fdir == 3u) return float3( 0.0f, 1.0f, 0.0f);
    if (fdir == 4u) return float3( 0.0f, 0.0f,-1.0f);
    return float3(0.0f, 0.0f, 1.0f);
}

[shader("compute")]
void csMeteorRayTrace(uint3 tid : SV_DispatchThreadID) {
    uint2 outDim = uint2(max(uFrame.width, 1u), max(uFrame.height, 1u));
    if (tid.x >= outDim.x || tid.y >= outDim.y) {
        return;
    }

    float2 uv = safeScreenUv(float2(tid.xy) + 0.5f, uFrame, 1.0f);
    MeteorDepthSample ds = loadDepthAtUv(sceneDepthTex, uv);
    float depth = ds.depth;
    bool isSky = isSkyDepth(depth);
    float3 skyRayDir = isSky ? reconstructSkyWorldDir(uFrame, ds.centerUv) : float3(0.0f);

    float3 rawSrgb = isSky ? float3(0.0f) : sceneColorTex.Load(int3(ds.px, 0)).rgb;
    float3 relPos = isSky ? (skyRayDir * 240.0f) : reconstructRelWorldPos(uFrame, ds.centerUv, depth);
    float3 worldPos = uFrame.camWorldPos.xyz + relPos;
    float camDist = length(relPos);
    float3 viewDir = normalize(-relPos);
    float3 rayDir = -viewDir;

    int3 vOrg = uFrame.voxelOrigin.xyz;

    // Fast Forward + Analytical Sea/Macro-DDA Water Detection (since Vanilla water mesh is suppressed)
    bool isWater = false;
    bool isWaterfallSurface = false;
    float2 waterFlowVec = float2(0.0f, 0.0f);
    float3 waterSurfWorld = worldPos;
    float3 waterSurfNrm = float3(0.0f, 1.0f, 0.0f);
    float3 nrm = float3(0.0f, 1.0f, 0.0f);
    uint voxelTag = 0u;
    uint voxelSub = 0u;
    uint frontTag = 0u;
    uint upTag = 0u;

    if (!isSky) {
        nrm = reconstructFastNormal(uFrame, ds.centerUv, relPos, sceneDepthTex);

        bool canSampleVoxelsHere = ((uFrame.voxelOrigin.w & 1) != 0);
        if (canSampleVoxelsHere) {
            MeteorSurfaceVoxel sv = sampleMeteorSurfaceVoxel(voxelGrid, vOrg, worldPos, rayDir, nrm);
            voxelTag = sv.activeTag;
            voxelSub = sv.activeSub;
            frontTag = sv.frontTag;
            upTag = sv.upTag;
        }
    }

    bool enableShadows = meteorFeatureShadows(uFrame);
    bool enableRefl = meteorFeatureReflections(uFrame);
    bool enableWater = meteorFeatureWater(uFrame);
    bool enableClouds = meteorFeatureClouds(uFrame);
    bool enableGiAo = meteorFeatureGiAo(uFrame);
    bool enablePbrRain = meteorFeaturePbrRain(uFrame);
    uint tier = meteorShadowTier(uFrame);

    bool canSampleVoxels = ((uFrame.voxelOrigin.w & 1) != 0);
    bool has3dWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & 2) != 0);
    bool hasWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & (2 | 8)) != 0);
    bool hasStainedGlass = canSampleVoxels && ((uFrame.voxelOrigin.w & 4) != 0);

    if (enableWater && hasWaterVoxels && uFrame.submergedMode == 0) {
        // Stained glass / ice windows as the primary raster surface must never be overridden by analytical water fallbacks
        bool primaryIsGlass = (!isSky && voxelTag == 8u);
        bool waterRayBlocked = false;

        // 1. Analytical O(1) intersection with Sea-Level Plane (y = seaLevel - 0.112)
        float seaSurfY = uFrame.seaLevel - 0.112f;
        int seaBlockY = int(floor(uFrame.seaLevel)) - 1;
        if (!primaryIsGlass && uFrame.camWorldPos.y > seaSurfY + 0.02f && rayDir.y < -0.0005f) {
            float tSea = (seaSurfY - uFrame.camWorldPos.y) / rayDir.y;
            if (tSea > 0.05f && (isSky || tSea < camDist - 0.02f)) {
                float3 seaHitPos = uFrame.camWorldPos.xyz + rayDir * tSea;
                float3 pBelow = seaHitPos - float3(0.0f, 0.08f, 0.0f);
                int3 cBelow = int3(floor(pBelow)) - vOrg;
                bool hitSea = false;
                if (has3dWaterVoxels && inVoxelBounds512Common(cBelow)) {
                    uint idx = voxelLinearIndex512Common(cBelow);
                    uint tBelow = metality_voxel_tag(metality_voxel_read_byte(voxelGrid, idx));
                    hitSea = (tBelow == 3u);
                } else {
                    hitSea = isFarOrHighSeaWaterAt(voxelGrid, vOrg, seaHitPos, seaBlockY);
                }
                if (hitSea) {
                    isWater = true;
                    waterSurfWorld = seaHitPos;
                    waterSurfNrm = float3(0.0f, 1.0f, 0.0f);
                }
            }
        }

        // 2. Unified Macro-DDA + Bilinear Sloped Flowing / Waterfall / Deep Pool Detection
        if (!isWater && has3dWaterVoxels && rayOverlapsWaterYBounds(uFrame, uFrame.camWorldPos.y, worldPos.y, rayDir, isSky)) {
            WaterDdaHit wh = traceWaterMacroDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz, rayDir, 0.05f, isSky ? 224.0f : min(camDist, 224.0f), uFrame.voxelOrigin.w);
            waterRayBlocked = wh.blocked;
            if (wh.hit) {
                isWater = true;
                isWaterfallSurface = wh.isVertical;
                waterFlowVec = wh.flowVec;
                waterSurfWorld = uFrame.camWorldPos.xyz + rayDir * wh.t;
                waterSurfNrm = wh.nrm;
            }
        }

        // 3. High-altitude elevated pool/river surface fallback via top_water_hmap strictly outside the 3D Y slice
        if (!isWater && !waterRayBlocked && !primaryIsGlass && !isSky && rayDir.y < -0.0005f) {
            int2 hitXZ = int2(floor(worldPos.xz));
            int topWaterY = sampleTopWaterWorldY(voxelGrid, vOrg, hitXZ);
            if (topWaterY > -9000 && float(topWaterY) + 0.888f > worldPos.y + 0.12f) {
                float elevSurfY = float(topWaterY) + 0.888f;
                if (uFrame.camWorldPos.y > elevSurfY + 0.02f) {
                    float tElev = (elevSurfY - uFrame.camWorldPos.y) / rayDir.y;
                    if (tElev > 0.05f && tElev < camDist - 0.02f) {
                        float3 elevHit = uFrame.camWorldPos.xyz + rayDir * tElev;
                        if (!inVoxelBounds512Common(int3(floor(elevHit)) - vOrg)) {
                            int2 eXZ = int2(floor(elevHit.xz));
                            int eWaterY = sampleTopWaterWorldY(voxelGrid, vOrg, eXZ);
                            int eOpaqueY = sampleTopOpaqueWorldY(voxelGrid, eXZ.x - vOrg.x, eXZ.y - vOrg.z);
                            if (abs(eWaterY - topWaterY) <= 1 && eOpaqueY <= eWaterY + 1) {
                                isWater = true;
                                waterSurfWorld = elevHit;
                                waterSurfNrm = float3(0.0f, 1.0f, 0.0f);
                            }
                        }
                    }
                }
            }
        }
    }

    if (isSky && !isWater) {
        outGiShadow.write(float4(0.0f, 0.0f, 0.0f, -2.0f), tid.xy);
        outReflection.write(float4(0.0f, 0.0f, 0.0f, 0.0f), tid.xy);
        outSunVis.write(float4(0.0f, 0.0f, 0.0f, 0.0f), tid.xy);
        outGbuf.write(half4(0.0h, 0.0h, 1.0h, 0.0h), tid.xy);
        return;
    }

    MeteorEnvFactors env = analyzeMeteorEnv(uFrame);
    float3 sunDir = normalize(uFrame.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 keyDir = sunDir;
    if (sunDir.y < -0.05f && uFrame.dimensionId == 0) {
        keyDir = normalize(uFrame.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    }
    if (uFrame.dimensionId == 1) {
        keyDir = getMeteorBlackHoleDir();
    }
    float3 directCol = evalMeteorDirectLight(uFrame, env);

    bool isPassThroughVeg = (!isSky && voxelTag == 14u && voxelSub == 15u);
    float3 traceNrm = isPassThroughVeg
        ? normalize(nrm * 0.35f + float3(0.0f, 0.94f, 0.0f))
        : nrm;
    float3 skyAmb = evalDirectionalSkyIrradiance(traceNrm, uFrame, env);
    float3 domAxis = snapCardinalAxis(traceNrm);
    float3 safeOriginOff = canSampleVoxels
        ? safeShadowOriginOffset(voxelGrid, vOrg, worldPos, traceNrm, domAxis, viewDir, camDist)
        : (traceNrm * 0.020f);
    float distBias = clamp(0.016f + camDist * 0.0010f, 0.016f, 0.042f);
    float3 traceOrigin = relPos + (canSampleVoxels ? safeOriginOff : (traceNrm * distBias));
    MeteorPbrMaterial pbr = enablePbrRain ? decodePbrMaterial(voxelTag, voxelSub, rawSrgb, srgbToLinear(rawSrgb)) : decodePbrMaterial(0u, 0u, rawSrgb, srgbToLinear(rawSrgb));

    // Spatially blue-noise-like Interleaved Gradient Noise + golden-ratio temporal offset
    float frameMod = uFrame.camWorldPos.w;
    float2 ign = ignPair(float2(tid.xy), frameMod);
    float2 ignStatic = ignPair(float2(tid.xy), 0.0f);
    float r0 = ign.x;
    float r1 = ign.y;

    float shadowDepth = clamp(uFrame.lightingParams.y, 0.5f, 2.0f);
    float shadowVis = (uFrame.dimensionId == -1) ? 0.0f : 1.0f;
    float3 sunVisRgb = (uFrame.dimensionId == -1) ? float3(0.0f, 0.0f, 0.0f) : float3(1.0f, 1.0f, 1.0f);
    float skyOpenFrac = 0.0f;
    float3 giAccum = float3(0.0f, 0.0f, 0.0f);
    float3 neeAccum = float3(0.0f, 0.0f, 0.0f);
    float4 reflOut = float4(0.0f, 0.0f, 0.0f, 0.0f);

    // 4D-Clustered Emissive Point Light Setup (32x32 screen tiles x 4 depth slices, Top-63 per slice)
    float viewZ = isSky ? 0.0f : max(-mul(uFrame.viewRot, float4(relPos, 0.0f)).z, 0.01f);
    uint lightCount = metality_light_total_count(emissiveLights);
    MetalityLightCluster tileCluster = metality_light_cluster_query(tileLightGrid, isSky ? 0u : lightCount, uv, viewZ, 32u);
    uint tileCnt = tileCluster.count;
    bool lowPerfMode = (!enableShadows && !enableGiAo && !enableRefl);
    uint maxTracedLights = lowPerfMode ? 2u : 3u;
    uint maxTracedDark = lowPerfMode ? 4u : ((tier >= 2u) ? 7u : 6u);
    uint maxLitLights = lowPerfMode ? 2u : 3u;

    // Open-ocean deep-water seabed skip (>9m below water surface Beer-Lambert extinguishes terrain bounce/NEE)
    bool deepOceanFloor = isWater && !isWaterfallSurface && !isSky && ((waterSurfWorld.y - worldPos.y) > 9.0f);

    if (metality_has_capability(uFrame, METALITY_CAP_HWRT) && uFrame.rtInstanceCount > 0u) {
        intersector<triangle_data, instancing> shadowInter;
        shadowInter.assume_geometry_type(geometry_type::triangle);
        shadowInter.force_opacity(forced_opacity::opaque);
        shadowInter.accept_any_intersection(true);

        intersector<triangle_data, instancing> closestInter;
        closestInter.assume_geometry_type(geometry_type::triangle);
        closestInter.force_opacity(forced_opacity::opaque);

        if (!isSky && deepOceanFloor) {
            shadowVis = (uFrame.dimensionId == -1) ? 0.0f : (smoothstep(0.0f, 0.25f, keyDir.y) * 0.65f);
            sunVisRgb = float3(shadowVis);
            giAccum = skyAmb * 0.28f;
        } else if (!isSky) {
            // 1. Stratified Soft Penumbra Hardware BVH + Articulated Entity Shadows + Jittered Stained-Glass Sun Tint
            if (uFrame.dimensionId != -1) {
                bool isBacklitFoliage = (voxelTag == 2u && dot(nrm, keyDir) <= 0.0f && keyDir.y > 0.02f);
                if (!enableShadows) {
                    shadowVis = smoothstep(0.0f, 0.25f, keyDir.y) * smoothstep(-0.10f, 0.35f, traceNrm.y) * 0.85f;
                    if (uFrame.dimensionId == 0 && canSampleVoxels && isColumnSkyBlockedFast(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin)) {
                        shadowVis = 0.0f;
                    }
                    sunVisRgb = float3(shadowVis);
                    if (hasStainedGlass && canSampleVoxels && shadowVis > 0.005f && keyDir.y > 0.02f) {
                        float3 sTint = traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin, keyDir, 36.0f, 36, true);
                        sunVisRgb = evalSmoothGlassGain(sTint) * shadowVis;
                    }
                } else if (dot(nrm, keyDir) <= 0.0f && !isBacklitFoliage && !isPassThroughVeg) {
                    shadowVis = 0.0f;
                    sunVisRgb = float3(0.0f);
                } else {
                    float3 sUp = abs(keyDir.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
                    float3 sT = normalize(cross(sUp, keyDir));
                    float3 sB = cross(keyDir, sT);
                    float coneRad = lerp(0.0080f, 0.14f, env.rainFactor * env.rainFactor);
                    float3 sunRayOrigin = isPassThroughVeg
                        ? (traceOrigin + keyDir * 0.18f + float3(0.0f, 0.08f, 0.0f))
                        : (isBacklitFoliage ? (relPos + keyDir * 1.05f) : traceOrigin);
                    // Entity sun shadows are evaluated crisply at full 1.0x resolution in rt_world_composite.slang
                    // (zero 0.5x À-Trous blur halo and zero temporal ghosting on moving players/mobs)
                    int sunRays = (env.rainFactor > 0.15f && camDist < 36.0f && tier >= 2u) ? 2 : 1;
                    float invSunRays = 1.0f / float(sunRays);
                    float visAcc = 0.0f;
                    for (int si = 0; si < 4; ++si) {
                        if (si >= sunRays) break;
                        float phi = ignStatic.x * METEOR_TAU + float(si) * (METEOR_TAU * invSunRays);
                        float uStrata = clamp((float(si) + ignStatic.y) * invSunRays, 0.0f, 0.9999f);
                        float rad = coneRad * sqrt(clamp(0.10f + 0.90f * uStrata, 0.0f, 1.0f));
                        float3 sDir = normalize(keyDir + (sT * cos(phi) + sB * sin(phi)) * rad);
                        ray sray;
                        sray.origin = sunRayOrigin;
                        sray.direction = sDir;
                        sray.min_distance = 0.006f;
                        sray.max_distance = (camDist > 96.0f) ? 180.0f : 260.0f;
                        if (shadowInter.intersect(sray, sceneTlas).type == intersection_type::none) {
                            visAcc += 1.0f;
                        }
                    }
                    float visSum = visAcc * invSunRays;
                    if (visSum > 0.005f && uFrame.dimensionId == 0 && canSampleVoxels && keyDir.y > 0.01f &&
                        isSunRayBlockedByHeightmapRoof(voxelGrid, vOrg, uFrame.camWorldPos.xyz + sunRayOrigin, keyDir)) {
                        visSum = 0.0f;
                    }
                    float3 sunRgbSum = float3(0.0f);
                    if (visSum > 0.005f) {
                        if (hasStainedGlass && canSampleVoxels && keyDir.y > 0.02f) {
                            float3 sTint = traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + sunRayOrigin, keyDir, 36.0f, 36, true);
                            sunRgbSum = evalSmoothGlassGain(sTint) * visSum;
                        } else {
                            sunRgbSum = float3(visSum, visSum, visSum);
                        }
                    }
                    float backlitAtten = isBacklitFoliage ? 0.55f : 1.0f;
                    shadowVis = visSum * backlitAtten;
                    sunVisRgb = sunRgbSum * backlitAtten;
                }
            } else {
                shadowVis = 0.0f;
                sunVisRgb = float3(0.0f);
            }

            // 2. Clustered NEE Point Light Shadowing (Stage-1 ALU Top-10 per-pixel -> Stage-2 BVH/DDA trace)
            uint entTestedLights = 0u;
            uint tracedLights = 0u;
            uint litLights = 0u;
            uint bestDirectLi = 0xFFFFFFFFu;
            float bestDirectW = 0.0f;

            uint hi0 = 0u, hi1 = 0u, hi2 = 0u, hi3 = 0u, hi4 = 0u, hi5 = 0u, hi6 = 0u, hi7 = 0u, hi8 = 0u, hi9 = 0u;
            float hw0 = 0.0f, hw1 = 0.0f, hw2 = 0.0f, hw3 = 0.0f, hw4 = 0.0f, hw5 = 0.0f, hw6 = 0.0f, hw7 = 0.0f, hw8 = 0.0f, hw9 = 0.0f;
            uint hwTopCnt = 0u;
            for (uint ti = 0u; ti < tileCnt; ++ti) {
                uint lIdx = metality_light_cluster_index(tileLightGrid, tileCluster, ti);
                if (lIdx >= lightCount) continue;
                float4 lp = metality_light_pos_power(emissiveLights, lIdx);
                float3 lDiff = lp.xyz - relPos;
                float dist2 = dot(lDiff, lDiff);
                float maxRange = evalPointLightMaxRange(lp.w);
                if (dist2 >= maxRange * maxRange || dist2 < 0.005f) continue;

                float dist = sqrt(dist2);
                float rangeFade = evalPointLightWindow(dist, maxRange);
                float3 lDir = lDiff / dist;
                float geomTerm = evalPointLightGeomTerm(nrm, lDir, dist, voxelTag, voxelSub, isWater);
                if (geomTerm <= 0.0001f) continue;
                float baseW = (lp.w / (dist2 + 1.15f)) * rangeFade * geomTerm;
                if (baseW < 0.0012f || baseW <= hw9) continue;
                uint ci = lIdx; float cw = baseW;
                if (cw > hw0) { float tW = hw0; hw0 = cw; cw = tW; uint tI = hi0; hi0 = ci; ci = tI; }
                if (cw > hw1) { float tW = hw1; hw1 = cw; cw = tW; uint tI = hi1; hi1 = ci; ci = tI; }
                if (cw > hw2) { float tW = hw2; hw2 = cw; cw = tW; uint tI = hi2; hi2 = ci; ci = tI; }
                if (cw > hw3) { float tW = hw3; hw3 = cw; cw = tW; uint tI = hi3; hi3 = ci; ci = tI; }
                if (cw > hw4) { float tW = hw4; hw4 = cw; cw = tW; uint tI = hi4; hi4 = ci; ci = tI; }
                if (cw > hw5) { float tW = hw5; hw5 = cw; cw = tW; uint tI = hi5; hi5 = ci; ci = tI; }
                if (cw > hw6) { float tW = hw6; hw6 = cw; cw = tW; uint tI = hi6; hi6 = ci; ci = tI; }
                if (cw > hw7) { float tW = hw7; hw7 = cw; cw = tW; uint tI = hi7; hi7 = ci; ci = tI; }
                if (cw > hw8) { float tW = hw8; hw8 = cw; cw = tW; uint tI = hi8; hi8 = ci; ci = tI; }
                if (cw > hw9) { hw9 = cw; hi9 = ci; }
                if (hwTopCnt < 10u) ++hwTopCnt;
            }

            for (uint ki = 0u; ki < hwTopCnt && litLights < maxLitLights; ++ki) {
                uint effMaxTraced = (litLights == 0u) ? 10u : ((luminance(neeAccum) < 0.14f) ? maxTracedDark : maxTracedLights);
                if (tracedLights >= effMaxTraced) break;
                uint lIdx = hi0;
                if (ki == 1u) lIdx = hi1;
                else if (ki == 2u) lIdx = hi2;
                else if (ki == 3u) lIdx = hi3;
                else if (ki == 4u) lIdx = hi4;
                else if (ki == 5u) lIdx = hi5;
                else if (ki == 6u) lIdx = hi6;
                else if (ki == 7u) lIdx = hi7;
                else if (ki == 8u) lIdx = hi8;
                else if (ki == 9u) lIdx = hi9;
                float4 lp = metality_light_pos_power(emissiveLights, lIdx);
                float3 lDiff = lp.xyz - relPos;
                float dist2 = dot(lDiff, lDiff);
                float maxRange = evalPointLightMaxRange(lp.w);
                float dist = sqrt(max(dist2, 0.005f));
                float rangeFade = evalPointLightWindow(dist, maxRange);
                float3 lDir = lDiff / dist;
                float geomTerm = evalPointLightGeomTerm(nrm, lDir, dist, voxelTag, voxelSub, isWater);
                float ndL = dot(nrm, lDir);
                float baseW = (ki == 0u) ? hw0 : ((ki == 1u) ? hw1 : ((ki == 2u) ? hw2 : ((ki == 3u) ? hw3 : ((ki == 4u) ? hw4 : ((ki == 5u) ? hw5 : ((ki == 6u) ? hw6 : ((ki == 7u) ? hw7 : ((ki == 8u) ? hw8 : hw9))))))));

                if (geomTerm <= 0.0001f) continue;
                ++tracedLights;
                float4 lc = metality_light_color_radius(emissiveLights, lIdx);
                bool glassBackLit = (voxelTag == 8u && ndL < -0.05f);
                float3 lShadowOrigin = glassBackLit ? (relPos - domAxis * 0.04f) : (relPos + safeOriginOff);
                float3 toLStart = lp.xyz - lShadowOrigin;
                float dStart = length(toLStart);
                float3 lightCol = lc.rgb;

                if (dStart > 0.08f) {
                    float3 lDirStart = toLStart / dStart;
                    float3 lUp = abs(lDirStart.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
                    float3 lT = normalize(cross(lUp, lDirStart));
                    float3 lB = cross(lDirStart, lT);
                    float lSeed = hash13(floor(uFrame.camWorldPos.xyz + lp.xyz + 0.5f));
                    float jPhi = frac(ignStatic.x + lSeed) * METEOR_TAU;
                    float jU = frac(ignStatic.y + lSeed * 1.618034f);
                    float3 effLp = lp.xyz;
                    float lightRad = clamp(lc.w, 0.18f, 1.60f);
                    bool isSolidBlockEmitter = (lc.w >= 0.36f);
                    if (isSolidBlockEmitter && dStart < 4.5f && nrm.y > 0.5f && lp.y < relPos.y + 0.15f) {
                        float liftY = 0.30f * smoothstep(4.5f, 0.8f, dStart);
                        float3 liftedCand = effLp + float3(0.0f, liftY, 0.0f);
                        if (!canSampleVoxels || !isPointBlockedInVoxel(voxelGrid, vOrg, uFrame.camWorldPos.xyz + effLp + float3(0.0f, 0.65f, 0.0f))) {
                            effLp = liftedCand;
                        }
                    }
                    float diskR = isSolidBlockEmitter
                        ? min(clamp(lightRad * 0.14f, 0.03f, 0.16f) * sqrt(max(jU, 0.04f)), dStart * 0.10f)
                        : min(clamp(lightRad * 0.12f, 0.02f, 0.07f) * sqrt(max(jU, 0.04f)), dStart * 0.06f);
                    float3 jitOff = (lT * cos(jPhi) + lB * sin(jPhi)) * diskR;
                    float3 jitTargetRel = effLp + jitOff;
                    if (diskR > 0.015f) {
                        bool jitBlocked = canSampleVoxels && isPointBlockedInVoxel(voxelGrid, vOrg, uFrame.camWorldPos.xyz + jitTargetRel);
                        if (!jitBlocked && enableShadows && !isSolidBlockEmitter) {
                            ray jRay;
                            jRay.origin = effLp;
                            jRay.direction = jitOff / diskR;
                            jRay.min_distance = 0.004f;
                            jRay.max_distance = diskR;
                            jitBlocked = (shadowInter.intersect(jRay, sceneTlas).type != intersection_type::none);
                        }
                        if (jitBlocked) {
                            jitTargetRel = effLp;
                        }
                    }
                    float3 toLJit = jitTargetRel - lShadowOrigin;
                    float dJit = max(length(toLJit), 0.10f);
                    float3 jitDir = toLJit / dJit;

                    float entTraceLen = max(dJit - ((lc.w > 0.8f) ? 0.65f : 0.20f), 0.0f);
                    float entVis = 1.0f;
                    if (enableShadows && dStart < 10.0f && entTestedLights < 2u && entTraceLen > 0.05f) {
                        ++entTestedLights;
                        entVis = evalEntityShadowSoftVis(entityShadowCasters, relPos, lShadowOrigin, jitDir, lp.xyz, entTraceLen, lc.w);
                        if (entVis <= 0.01f) continue;
                    }
                    lightCol *= entVis;

                    bool useHwBvh = enableShadows;
                    if (useHwBvh) {
                        float traceLen = max(dJit - 0.03f, 0.0f);
                        float selfMargin = isSolidBlockEmitter ? clamp(lc.w * 2.10f + 0.15f, 1.05f, 2.55f) : 0.03f;
                        float lVis = 1.0f;
                        if (traceLen > 0.03f) {
                            float anyHitMax = max(dJit - selfMargin, 0.0f);
                            if (anyHitMax > 0.02f) {
                                ray lAnyRay;
                                lAnyRay.origin = lShadowOrigin;
                                lAnyRay.direction = jitDir;
                                lAnyRay.min_distance = 0.006f;
                                lAnyRay.max_distance = anyHitMax;
                                if (shadowInter.intersect(lAnyRay, sceneTlas).type != intersection_type::none) {
                                    lVis = 0.0f;
                                }
                            }
                            float nearStart = max(anyHitMax, 0.006f);
                            if (lVis > 0.5f && isSolidBlockEmitter && traceLen > nearStart + 0.02f) {
                                ray lray;
                                lray.origin = lShadowOrigin;
                                lray.direction = jitDir;
                                lray.min_distance = nearStart;
                                lray.max_distance = traceLen;
                                auto lhit = closestInter.intersect(lray, sceneTlas);
                                if (lhit.type != intersection_type::none) {
                                    uint lqIdx = instanceMetaOffsets[lhit.instance_id] + (lhit.primitive_id >> 1u);
                                    uint lHitEmit = (quadMeta[lqIdx] >> 3u) & 0xFu;
                                    if (lHitEmit == 0u) {
                                        lVis = 0.0f;
                                    }
                                }
                            }
                        }
                        if (lVis <= 0.01f) continue;
                        if (hasStainedGlass && canSampleVoxels) {
                            int gSteps = clamp(int(ceil(dJit * 1.85f)) + 3, 4, 28);
                            lightCol *= traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + lShadowOrigin, jitDir, dJit + 0.08f, gSteps);
                        }
                    } else {
                        int maxSteps = clamp(int(ceil(dJit * 1.65f)) + 3, 4, 22);
                        lightCol *= tracePointLightVoxelVisibilityAndGlassDda(
                            voxelGrid, vOrg, uFrame.camWorldPos.xyz + lShadowOrigin, jitDir, dJit, hasStainedGlass, maxSteps);
                        if (dot(lightCol, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
                    }
                }
                neeAccum += lightCol * baseW;
                ++litLights;
                if (baseW > bestDirectW) {
                    bestDirectW = baseW;
                    bestDirectLi = lIdx;
                }
            }
            if (enableShadows && litLights == 0u && hwTopCnt == 10u && tileCnt > 10u) {
                float cutW = hw9;
                uint ri0 = 0u, ri1 = 0u, ri2 = 0u, ri3 = 0u, ri4 = 0u, ri5 = 0u, ri6 = 0u, ri7 = 0u;
                float rw0 = 0.0f, rw1 = 0.0f, rw2 = 0.0f, rw3 = 0.0f, rw4 = 0.0f, rw5 = 0.0f, rw6 = 0.0f, rw7 = 0.0f;
                uint rCnt = 0u;
                for (uint ti = 0u; ti < tileCnt; ++ti) {
                    uint lIdx = metality_light_cluster_index(tileLightGrid, tileCluster, ti);
                    if (lIdx >= lightCount) continue;
                    float4 lp = metality_light_pos_power(emissiveLights, lIdx);
                    float3 lDiff = lp.xyz - relPos;
                    float dist2 = dot(lDiff, lDiff);
                    float maxRange = evalPointLightMaxRange(lp.w);
                    if (dist2 >= maxRange * maxRange || dist2 < 0.005f) continue;
                    float dist = sqrt(dist2);
                    float rangeFade = evalPointLightWindow(dist, maxRange);
                    float3 lDir = lDiff / dist;
                    float geomTerm = evalPointLightGeomTerm(nrm, lDir, dist, voxelTag, voxelSub, isWater);
                    if (geomTerm <= 0.0001f) continue;
                    float baseW = (lp.w / (dist2 + 1.15f)) * rangeFade * geomTerm;
                    if (baseW >= cutW || baseW < 0.0012f || baseW <= rw7) continue;
                    uint ci = lIdx; float cw = baseW;
                    if (cw > rw0) { float tW = rw0; rw0 = cw; cw = tW; uint tI = ri0; ri0 = ci; ci = tI; }
                    if (cw > rw1) { float tW = rw1; rw1 = cw; cw = tW; uint tI = ri1; ri1 = ci; ci = tI; }
                    if (cw > rw2) { float tW = rw2; rw2 = cw; cw = tW; uint tI = ri2; ri2 = ci; ci = tI; }
                    if (cw > rw3) { float tW = rw3; rw3 = cw; cw = tW; uint tI = ri3; ri3 = ci; ci = tI; }
                    if (cw > rw4) { float tW = rw4; rw4 = cw; cw = tW; uint tI = ri4; ri4 = ci; ci = tI; }
                    if (cw > rw5) { float tW = rw5; rw5 = cw; cw = tW; uint tI = ri5; ri5 = ci; ci = tI; }
                    if (cw > rw6) { float tW = rw6; rw6 = cw; cw = tW; uint tI = ri6; ri6 = ci; ci = tI; }
                    if (cw > rw7) { rw7 = cw; ri7 = ci; }
                    if (rCnt < 8u) ++rCnt;
                }
                for (uint rk = 0u; rk < rCnt && litLights < 2u; ++rk) {
                    uint lIdx = (rk == 0u) ? ri0 : ((rk == 1u) ? ri1 : ((rk == 2u) ? ri2 : ((rk == 3u) ? ri3 : ((rk == 4u) ? ri4 : ((rk == 5u) ? ri5 : ((rk == 6u) ? ri6 : ri7))))));
                    float baseW = (rk == 0u) ? rw0 : ((rk == 1u) ? rw1 : ((rk == 2u) ? rw2 : ((rk == 3u) ? rw3 : ((rk == 4u) ? rw4 : ((rk == 5u) ? rw5 : ((rk == 6u) ? rw6 : rw7))))));
                    float4 lp = metality_light_pos_power(emissiveLights, lIdx);
                    float4 lc = metality_light_color_radius(emissiveLights, lIdx);
                    float ndL = dot(nrm, normalize(lp.xyz - relPos));
                    bool glassBackLit = (voxelTag == 8u && ndL < -0.05f);
                    float3 lShadowOrigin = glassBackLit ? (relPos - domAxis * 0.04f) : (relPos + safeOriginOff);
                    float3 toLStart = lp.xyz - lShadowOrigin;
                    float dStart = length(toLStart);
                    float3 lightCol = lc.rgb;
                    if (dStart > 0.08f) {
                        float3 lDirStart = toLStart / dStart;
                        bool isSolidR = (lc.w >= 0.36f);
                        float selfMargin = isSolidR ? clamp(lc.w * 2.10f + 0.15f, 1.05f, 2.55f) : 0.03f;
                        float traceLen = max(dStart - 0.03f, 0.0f);
                        float anyHitMax = max(dStart - selfMargin, 0.0f);
                        if (anyHitMax > 0.02f) {
                            ray rAny; rAny.origin = lShadowOrigin; rAny.direction = lDirStart;
                            rAny.min_distance = 0.006f; rAny.max_distance = anyHitMax;
                            if (shadowInter.intersect(rAny, sceneTlas).type != intersection_type::none) lightCol = float3(0.0f);
                        }
                        float nearStartR = max(anyHitMax, 0.006f);
                        if (dot(lightCol, float3(1.0f)) > 0.001f && isSolidR && traceLen > nearStartR + 0.02f) {
                            ray rClose; rClose.origin = lShadowOrigin; rClose.direction = lDirStart;
                            rClose.min_distance = nearStartR; rClose.max_distance = traceLen;
                            auto rHitC = closestInter.intersect(rClose, sceneTlas);
                            if (rHitC.type != intersection_type::none) {
                                uint rqIdxC = instanceMetaOffsets[rHitC.instance_id] + (rHitC.primitive_id >> 1u);
                                uint rHitEmitC = (quadMeta[rqIdxC] >> 3u) & 0xFu;
                                if (rHitEmitC == 0u) lightCol = float3(0.0f);
                            }
                        }
                        if (hasStainedGlass && canSampleVoxels && dot(lightCol, float3(1.0f)) > 0.001f) {
                            int gStepsR = clamp(int(ceil(dStart * 1.65f)) + 3, 4, 28);
                            lightCol *= traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + lShadowOrigin, lDirStart, dStart + 0.08f, gStepsR);
                        }
                    }
                    if (dot(lightCol, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
                    neeAccum += lightCol * baseW;
                    ++litLights;
                    if (baseW > bestDirectW) { bestDirectW = baseW; bestDirectLi = lIdx; }
                }
            }
            float rtMaxC = max(neeAccum.r, max(neeAccum.g, neeAccum.b));
            float rtMinC = min(neeAccum.r, min(neeAccum.g, neeAccum.b));
            float rtNeutral = clamp(rtMinC / max(rtMaxC, 1e-4f), 0.0f, 1.0f);
            float rtShoulder = lerp(0.14f, 0.24f, smoothstep(0.28f, 0.72f, rtNeutral));
            float3 neeScaled = neeAccum * lerp(1.00f, 0.90f, smoothstep(0.28f, 0.68f, rtNeutral));
            neeAccum = neeScaled / (1.0f + luminance(max(neeScaled, float3(0.0f))) * rtShoulder);
            neeAccum *= lerp(float3(1.0f, 1.0f, 1.0f), float3(1.07f, 0.92f, 0.74f), smoothstep(0.50f, 0.85f, rtNeutral));
            float ceilFactorRt = smoothstep(-0.15f, -0.75f, nrm.y);
            if (ceilFactorRt > 0.001f) {
                float rtLumaCeil = luminance(neeAccum);
                float ceilBrightRt = ceilFactorRt * smoothstep(0.42f, 0.78f, rtNeutral) * smoothstep(0.28f, 0.95f, rtLumaCeil);
                neeAccum *= lerp(1.0f, 0.36f, ceilBrightRt);
            }

            // 3. Physically Accurate 1-Bounce Colored Global Illumination (Gated by ENABLE_GI_AO)
            if (!enableGiAo) {
                if (!enableShadows) {
                    giAccum = skyAmb * ((uFrame.dimensionId == -1) ? 0.25f : 0.14f) + neeAccum;
                } else {
                    float skyOpenNoGi = (uFrame.dimensionId == 0 && canSampleVoxels)
                        ? evalSmoothSkyOpennessFast(voxelGrid, vOrg, worldPos + safeOriginOff, traceNrm, ign)
                        : ((uFrame.dimensionId == -1) ? 0.0f : 1.0f);
                    float hemiSkyNoGi = clamp(traceNrm.y * 0.26f + 0.74f, 0.44f, 1.0f);
                    if (voxelTag == 2u || isPassThroughVeg) {
                        hemiSkyNoGi = max(hemiSkyNoGi, 0.62f);
                    }
                    float3 ambNoGi = (uFrame.dimensionId == 0)
                        ? (skyAmb * (hemiSkyNoGi * skyOpenNoGi * 0.88f) + float3(0.004f, 0.006f, 0.009f))
                        : (skyAmb * ((uFrame.dimensionId == -1) ? 0.25f : 0.18f));
                    giAccum = ambNoGi + neeAccum;
                }
            } else {
                float3 nUp = abs(traceNrm.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
                float3 nT = normalize(cross(nUp, traceNrm));
                float3 nB = cross(traceNrm, nT);

                float3 giSum = float3(0.0f, 0.0f, 0.0f);
                float skyHits = 0.0f;
                int giRays = 1;

                for (int gi = 0; gi < 2; ++gi) {
                    if (gi >= giRays) break;
                    float phi = r0 * METEOR_TAU + float(gi) * METEOR_PI;
                    float uRad = (giRays == 2) ? clamp(float(gi) * 0.5f + r1 * 0.5f, 0.0f, 0.9999f) : r1;
                    float cosTheta = sqrt(max(1.0f - uRad, 0.01f));
                    float sinTheta = sqrt(max(uRad, 0.0f));
                    float3 giDir = normalize(traceNrm * cosTheta + nT * (cos(phi) * sinTheta) + nB * (sin(phi) * sinTheta));
                    float3 rayContrib = float3(0.0f, 0.0f, 0.0f);

                    ray bray;
                    bray.origin = traceOrigin;
                    bray.direction = giDir;
                    bray.min_distance = 0.006f;
                    bray.max_distance = (camDist > 48.0f) ? 10.0f : 14.0f;
                    auto bhit = closestInter.intersect(bray, sceneTlas);
                    if (bhit.type != intersection_type::none && bhit.distance < 0.06f) {
                        uint qIdxPre = instanceMetaOffsets[bhit.instance_id] + (bhit.primitive_id >> 1u);
                        uint metaPre = quadMeta[qIdxPre];
                        if ((metaPre & 0x80u) == 0u && dot(giDir, decodeRtFaceNormal(metaPre & 7u)) > 0.15f) {
                            bray.origin = traceOrigin + giDir * (bhit.distance + 0.025f);
                            bhit = closestInter.intersect(bray, sceneTlas);
                        }
                    }

                    if (bhit.type != intersection_type::none) {
                        uint qIdx = instanceMetaOffsets[bhit.instance_id] + (bhit.primitive_id >> 1u);
                        uint meta = quadMeta[qIdx];
                        uint fdir = meta & 7u;
                        bool hitIsFoliage = ((meta & 0x80u) != 0u);
                        float hitEmissive = float((meta >> 3u) & 0xFu) / 15.0f;
                        float3 hitAlbedo = float3(float((meta >> 8u) & 0xFFu),
                                                  float((meta >> 16u) & 0xFFu),
                                                  float((meta >> 24u) & 0xFFu)) / 255.0f * 0.85f + 0.06f;
                        float3 hitNrm = decodeRtFaceNormal(fdir);
                        if (dot(giDir, hitNrm) > 0.0f && !hitIsFoliage) {
                            rayContrib = float3(0.004f, 0.005f, 0.007f);
                        } else {
                            if (dot(giDir, hitNrm) > 0.0f && hitIsFoliage) {
                                hitNrm = -hitNrm;
                            }
                            float3 hitPos = bray.origin + giDir * bhit.distance + hitNrm * 0.025f;

                            float hitSunVis = (uFrame.dimensionId == -1) ? 0.35f : 0.0f;
                            if (uFrame.dimensionId != -1 && keyDir.y > 0.02f && dot(directCol, float3(1.0f)) > 0.01f && dot(hitNrm, keyDir) > 0.05f) {
                                ray bShadow;
                                bShadow.origin = hitPos;
                                bShadow.direction = keyDir;
                                bShadow.min_distance = 0.006f;
                                bShadow.max_distance = (camDist > 64.0f) ? 96.0f : 140.0f;
                                if (shadowInter.intersect(bShadow, sceneTlas).type == intersection_type::none &&
                                    (uFrame.dimensionId != 0 || !canSampleVoxels ||
                                     !isSunRayBlockedByHeightmapRoof(voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, keyDir))) {
                                    hitSunVis = 1.0f;
                                }
                            }

                            // O(1) heightmap sky check on shaded bounce surfaces (sealed caves stay dark, outdoor canopies get skylight)
                            float3 hitAmbCol = (uFrame.dimensionId == -1) ? (skyAmb * 0.28f) : float3(0.008f, 0.011f, 0.016f);
                            bool hitUnderSolidRoof = false;
                            if (uFrame.dimensionId == 0) {
                                if (hitSunVis > 0.5f) {
                                    hitAmbCol = skyAmb * 0.36f;
                                } else if (canSampleVoxels) {
                                    hitUnderSolidRoof = isColumnSkyBlockedFast(voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos);
                                    if (!hitUnderSolidRoof) {
                                        float bWarm = 1.0f + env.goldenFactor * 0.40f + env.sunsetFactor * 0.65f;
                                        hitAmbCol = skyAmb * 0.32f
                                                  + directCol * float3(0.085f, 0.068f, 0.042f) * (bWarm * (1.0f - env.nightFactor * 0.88f) * (1.0f - env.rainFactor * 0.65f));
                                    }
                                } else if (bhit.distance < 16.0f) {
                                    float3 skyProbeDir = normalize(hitNrm * 0.35f + float3(0.0f, 0.94f, 0.0f));
                                    ray skyProbe;
                                    skyProbe.origin = hitPos;
                                    skyProbe.direction = skyProbeDir;
                                    skyProbe.min_distance = 0.015f;
                                    skyProbe.max_distance = 44.0f;
                                    if (shadowInter.intersect(skyProbe, sceneTlas).type == intersection_type::none) {
                                        hitAmbCol = skyAmb * 0.32f;
                                    }
                                }
                            } else if (uFrame.dimensionId == 1) {
                                hitAmbCol = skyAmb * 0.26f;
                            }

                            // Shadow-tested local point-light bounce onto nearby indoor/night walls (top-20 tile + primary visible light, 1 shadow ray)
                            float3 localNeeBounce = float3(0.0f);
                            float bounceProx = 1.0f - smoothstep(5.0f, 10.0f, bhit.distance);
                            if (luminance(neeAccum) < 0.45f && bounceProx > 0.20f && tileCnt > 0u && (hitUnderSolidRoof || uFrame.dimensionId == -1 || env.nightFactor > 0.25f)) {
                                uint bScan = min(tileCnt, 4u);
                                uint bestLi0 = 0xFFFFFFFFu;
                                uint bestLi1 = 0xFFFFFFFFu;
                                float bestW0 = 0.0f;
                                float bestW1 = 0.0f;
                                bool seenDirect = false;
                                for (uint bti = 0u; bti <= bScan; ++bti) {
                                    uint candLi;
                                    if (bti < bScan) {
                                        candLi = metality_light_cluster_index(tileLightGrid, tileCluster, bti);
                                        if (candLi == bestDirectLi) seenDirect = true;
                                    } else {
                                        if (seenDirect || bestDirectLi == 0xFFFFFFFFu) break;
                                        candLi = bestDirectLi;
                                    }
                                    if (candLi >= lightCount) continue;
                                    float4 clp = metality_light_pos_power(emissiveLights, candLi);
                                    float3 cToL = clp.xyz - hitPos;
                                    float cd2 = dot(cToL, cToL);
                                    float cMaxR = evalPointLightMaxRange(clp.w);
                                    if (cd2 >= cMaxR * cMaxR || cd2 < 0.005f) continue;
                                    float cd = sqrt(cd2);
                                    float cnd = dot(hitNrm, cToL / cd);
                                    if (cnd <= 0.001f) continue;
                                    float cw = (clp.w / (cd2 + 1.5f)) * cnd * evalPointLightWindow(cd, cMaxR);
                                    if (cw > bestW0) {
                                        bestW1 = bestW0;
                                        bestLi1 = bestLi0;
                                        bestW0 = cw;
                                        bestLi0 = candLi;
                                    } else if (cw > bestW1) {
                                        bestW1 = cw;
                                        bestLi1 = candLi;
                                    }
                                }
                                uint bLi = bestLi0;
                                float stratGain = 1.0f;
                                if (bestLi1 != 0xFFFFFFFFu && bestW1 > 0.0015f) {
                                    float sumW = bestW0 + bestW1;
                                    float pickProb0 = clamp(bestW0 / max(sumW, 1e-5f), 0.15f, 0.85f);
                                    float rPick = frac(r0 * 1.618034f + r1 * 0.754878f + float(gi) * 0.5f);
                                    if (rPick > pickProb0) {
                                        bLi = bestLi1;
                                        stratGain = min(1.0f / max(1.0f - pickProb0, 0.15f), 1.80f);
                                    } else {
                                        stratGain = min(1.0f / max(pickProb0, 0.15f), 1.80f);
                                    }
                                }
                                if (bLi != 0xFFFFFFFFu) {
                                    float4 lp0 = metality_light_pos_power(emissiveLights, bLi);
                                    float3 toL0 = lp0.xyz - hitPos;
                                    float d20 = dot(toL0, toL0);
                                    float maxR0 = evalPointLightMaxRange(lp0.w);
                                    float d0 = sqrt(max(d20, 0.005f));
                                    float3 lDir0 = toL0 / d0;
                                    float nd0 = max(dot(hitNrm, lDir0), 0.0f);
                                    float rFade0 = evalPointLightWindow(d0, maxR0);
                                    float bAtten = (lp0.w / (d20 + 1.5f)) * nd0 * rFade0 * bounceProx * 0.54f * stratGain;
                                    if (bAtten > 0.0008f) {
                                        float4 lc0 = metality_light_color_radius(emissiveLights, bLi);
                                        float3 bVisCol = float3(1.0f, 1.0f, 1.0f);
                                        if (canSampleVoxels && isPointBlockedInVoxel(voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos)) {
                                            bVisCol = float3(0.0f, 0.0f, 0.0f);
                                        } else if (d0 > 0.08f) {
                                            if (enableShadows || !canSampleVoxels) {
                                                bool bSolidEmitter = (lc0.w >= 0.36f);
                                                float bSelfMargin = bSolidEmitter ? clamp(lc0.w * 2.10f + 0.15f, 1.05f, 2.55f) : 0.03f;
                                                float bAnyMax = max(d0 - bSelfMargin, 0.0f);
                                                if (bAnyMax > 0.02f) {
                                                    ray bLightRay;
                                                    bLightRay.origin = hitPos;
                                                    bLightRay.direction = lDir0;
                                                    bLightRay.min_distance = 0.015f;
                                                    bLightRay.max_distance = bAnyMax;
                                                    if (shadowInter.intersect(bLightRay, sceneTlas).type != intersection_type::none) {
                                                        bVisCol = float3(0.0f, 0.0f, 0.0f);
                                                    }
                                                }
                                                float bTraceLen = max(d0 - 0.03f, 0.0f);
                                                float bNearStart = max(bAnyMax, 0.015f);
                                                if (dot(bVisCol, float3(1.0f)) > 0.5f && bSolidEmitter && bTraceLen > bNearStart + 0.02f) {
                                                    ray bCloseRay;
                                                    bCloseRay.origin = hitPos;
                                                    bCloseRay.direction = lDir0;
                                                    bCloseRay.min_distance = bNearStart;
                                                    bCloseRay.max_distance = bTraceLen;
                                                    auto bLHit = closestInter.intersect(bCloseRay, sceneTlas);
                                                    if (bLHit.type != intersection_type::none) {
                                                        uint bqIdx = instanceMetaOffsets[bLHit.instance_id] + (bLHit.primitive_id >> 1u);
                                                        uint bHitEmit = (quadMeta[bqIdx] >> 3u) & 0xFu;
                                                        if (bHitEmit == 0u || (d0 - bLHit.distance) > bSelfMargin) {
                                                            bVisCol = float3(0.0f);
                                                        }
                                                    }
                                                }
                                                if (hasStainedGlass && canSampleVoxels && dot(bVisCol, float3(1.0f)) > 0.5f) {
                                                    int maxGSteps = clamp(int(ceil(d0 * 1.65f)) + 3, 4, 24);
                                                    bVisCol *= traceStainedGlassFilterDda(
                                                        voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, lDir0, d0 + 0.08f, maxGSteps);
                                                }
                                            } else {
                                                int maxSteps = clamp(int(ceil(d0 * 1.65f)) + 3, 4, 24);
                                                bVisCol = tracePointLightVoxelVisibilityAndGlassDda(
                                                    voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, lDir0, d0, hasStainedGlass, maxSteps);
                                            }
                                        }
                                        if (dot(bVisCol, float3(1.0f, 1.0f, 1.0f)) > 0.001f) {
                                            float3 rawBounce = lc0.rgb * bVisCol * bAtten;
                                            localNeeBounce = rawBounce / (float3(1.0f) + max(rawBounce, float3(0.0f)) * 0.35f);
                                        }
                                    }
                                }
                            }

                            float ndotk = max(dot(hitNrm, keyDir), 0.0f);
                            float3 bSunTint = float3(1.0f, 1.0f, 1.0f);
                            if (hitSunVis > 0.5f && hasStainedGlass && canSampleVoxels && keyDir.y > 0.02f) {
                                bSunTint = evalSmoothGlassGain(traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, keyDir, 32.0f, 32, true));
                            }
                            float3 bounceDirect = hitAlbedo * directCol * bSunTint * ndotk * hitSunVis;
                            float3 bounceAmb = hitAlbedo * (hitAmbCol + localNeeBounce);
                            float distFade = 1.0f / (1.0f + bhit.distance * bhit.distance * 0.045f);
                            float3 emitTint = (hitEmissive > 0.85f) ? float3(1.25f, 0.68f, 0.32f) : float3(1.0f);
                            float emitGain = (lightCount > 0u) ? 4.2f : 14.0f;
                            float3 bounceEmit = min(hitAlbedo * emitTint * (hitEmissive * emitGain) * distFade, float3(3.5f, 3.5f, 3.5f));
                            float3 bounceTotal = bounceDirect + bounceAmb + bounceEmit;
                            if (uFrame.dimensionId == 0 && hitIsFoliage && (!hitUnderSolidRoof || bhit.distance < 4.5f)) {
                                float leafSkyW = smoothstep(-0.08f, 0.22f, giDir.y);
                                float3 leafSkyTrans = lerp(skyAmb * 0.24f, float3(sampleSkyLut(skyViewLut, giDir)) * (0.48f / max(shadowDepth, 0.7f)), leafSkyW);
                                bounceTotal = lerp(bounceTotal, max(bounceTotal, leafSkyTrans), 0.45f);
                            }
                            rayContrib = bounceTotal;
                        }
                    } else {
                        float3 missEndWorld = uFrame.camWorldPos.xyz + bray.origin + giDir * bray.max_distance;
                        bool originUnderSolidRoof = (uFrame.dimensionId == 0 && canSampleVoxels)
                            && isColumnSkyBlockedFast(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin);
                        bool missUnderSolidRoof = originUnderSolidRoof
                            && (giDir.y <= -0.02f || isColumnSkyBlockedFast(voxelGrid, vOrg, missEndWorld));
                        if (originUnderSolidRoof && !missUnderSolidRoof) {
                            ray giCont;
                            giCont.origin = bray.origin + giDir * bray.max_distance;
                            giCont.direction = giDir;
                            giCont.min_distance = 0.01f;
                            giCont.max_distance = 96.0f;
                            bool blockedHorizonOrRoof = (giDir.y > 0.02f)
                                ? isSunRayBlockedByHeightmapRoof(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin, giDir)
                                : isColumnSkyBlockedFast(voxelGrid, vOrg, uFrame.camWorldPos.xyz + bray.origin + giDir * 40.0f);
                            if (shadowInter.intersect(giCont, sceneTlas).type != intersection_type::none || blockedHorizonOrRoof) {
                                missUnderSolidRoof = true;
                            }
                        }
                        if (missUnderSolidRoof) {
                            rayContrib = float3(0.008f, 0.011f, 0.016f);
                        } else {
                            skyHits += 1.0f;
                            float3 skyGlassTint = (hasStainedGlass && canSampleVoxels)
                                ? traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin, giDir, 24.0f, 24)
                                : float3(1.0f, 1.0f, 1.0f);
                            float skyGain = (uFrame.dimensionId == 0) ? (lerp(0.44f, 0.24f, env.nightFactor) * (1.0f + env.rainFactor * 0.62f * (1.0f - env.nightFactor * 0.85f))) : 0.48f;
                            float giSunDot = saturate(dot(giDir, sunDir));
                            float giWarm = saturate(env.sunsetFactor + env.goldenFactor * 0.55f);
                            float3 giSolarScatter = lerp(float3(0.08f, 0.07f, 0.05f), float3(0.95f, 0.34f, 0.08f), giWarm)
                                                  * (0.20f + 0.80f * pow(giSunDot, 2.2f))
                                                  * smoothstep(-0.08f, 0.08f, sunDir.y) * (1.0f - env.nightFactor) * (1.0f - env.rainFactor * 0.84f);
                            float3 skySample = (float3(sampleSkyLut(skyViewLut, giDir)) + giSolarScatter * 0.55f) * (skyGain / max(shadowDepth, 0.8f));
                            if (uFrame.dimensionId == 0) {
                                float skyW = smoothstep(-0.04f, 0.14f, giDir.y);
                                rayContrib = lerp(skyAmb * 0.24f, skySample, skyW) * skyGlassTint;
                            } else {
                                rayContrib = skySample * skyGlassTint;
                            }
                        }
                    }
                    float sLum = luminance(rayContrib);
                    if (sLum > 2.2f) {
                        rayContrib *= (2.2f + (sLum - 2.2f) * 0.25f) / sLum;
                    }
                    giSum += rayContrib;
                }
                float invGiRays = 1.0f / float(giRays);
                giSum *= invGiRays;
                skyOpenFrac = skyHits * invGiRays;
                giAccum = giSum + neeAccum;
                if (uFrame.dimensionId == 0 && (voxelTag == 2u || isPassThroughVeg) && skyOpenFrac < 0.5f && canSampleVoxels) {
                    float leafOpen = evalSmoothSkyOpennessFast(voxelGrid, vOrg, worldPos + safeOriginOff, traceNrm, ign);
                    giAccum = max(giAccum, skyAmb * (0.28f * leafOpen) + neeAccum);
                }
            }
        }

        // 4. Reflections (Gated by ENABLE_REFLECTIONS)
        if (enableRefl && isWater) {
            float3 waterSurfRel = waterSurfWorld - uFrame.camWorldPos.xyz;
            float surfDist = length(waterSurfRel);
            float ndv = saturate(dot(viewDir, waterSurfNrm));
            float4 waveEval = isWaterfallSurface
                ? evalMeteorWaterfallWaves((abs(waterSurfNrm.x) > 0.5f) ? waterSurfWorld.zy : waterSurfWorld.xy, uFrame.timeSeconds, surfDist, uFrame.surfaceParams.x)
                : ((length(waterFlowVec) > 0.08f)
                    ? evalMeteorFlowingWaves(waterSurfWorld.xz, waterFlowVec, uFrame.timeSeconds, surfDist, ndv, uFrame.surfaceParams.x)
                    : evalMeteorWaterWaves(waterSurfWorld.xz, uFrame.timeSeconds, surfDist, ndv, uFrame.surfaceParams.x));
            float3 waveNrm = isWaterfallSurface
                ? normalize(waterSurfNrm + (abs(waterSurfNrm.x) > 0.5f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f)) * waveEval.x + float3(0.0f, waveEval.y, 0.0f))
                : normalize(waterSurfNrm + float3(waveEval.x, 0.0f, waveEval.z));

            uint rippleCount = min(uint(waterRipples[0].x + 0.5f), 64u);
            if (!isWaterfallSurface && rippleCount > 0u && uFrame.surfaceParams.y > 0.01f) {
                float gradX = 0.0f;
                float gradZ = 0.0f;
                for (uint ri = 0u; ri < rippleCount; ++ri) {
                    float4 rp = waterRipples[1u + 2u * ri];
                    if (abs(waterSurfRel.y - rp.y) > 1.6f) continue;
                    float4 rd = waterRipples[2u + 2u * ri];
                    float4 rc = evalRippleContribution(waterSurfRel.xz, rp, rd);
                    gradX += rc.x;
                    gradZ += rc.y;
                }
                float rScale = clamp(uFrame.surfaceParams.y, 0.0f, 2.5f);
                waveNrm = normalize(waveNrm + float3(-gradX * rScale, 0.0f, -gradZ * rScale));
            }

            float3 reflDir = reflect(-viewDir, waveNrm);
            if (!isWaterfallSurface && reflDir.y < 0.012f) {
                reflDir = normalize(float3(reflDir.x, max(reflDir.y, 0.015f), reflDir.z));
            }

            bool skipFarOceanRt = (!isWaterfallSurface && surfDist > 160.0f && reflDir.y > 0.25f && canSampleVoxels && !isColumnSkyBlockedFast(voxelGrid, vOrg, waterSurfWorld));
            if (skipFarOceanRt) {
                reflOut = float4(float3(sampleSkyLut(skyReflLut, reflDir)), 1.0f);
            } else {
            ray rray;
            rray.origin = waterSurfRel + waterSurfNrm * 0.08f;
            rray.direction = reflDir;
            rray.min_distance = 0.06f;
            rray.max_distance = 160.0f;
            auto rhit = closestInter.intersect(rray, sceneTlas);

            if (rhit.type != intersection_type::none) {
                uint rqIdx = instanceMetaOffsets[rhit.instance_id] + (rhit.primitive_id >> 1u);
                uint rmeta = quadMeta[rqIdx];
                uint rfdir = rmeta & 7u;
                bool rHitFoliage = ((rmeta & 0x80u) != 0u);
                float rEmit = float((rmeta >> 3u) & 0xFu) / 15.0f;
                float3 rAlbedo = float3(float((rmeta >> 8u) & 0xFFu),
                                        float((rmeta >> 16u) & 0xFFu),
                                        float((rmeta >> 24u) & 0xFFu)) / 255.0f * 0.85f + 0.06f;
                float3 rNrm = decodeRtFaceNormal(rfdir);
                float rBackScale = 1.0f;
                if (dot(reflDir, rNrm) > 0.0f) {
                    rNrm = -rNrm;
                    rBackScale = rHitFoliage ? 1.0f : 0.78f;
                }
                {
                float3 rPos = rray.origin + reflDir * rhit.distance + rNrm * 0.05f;
                float rSunVis = 0.0f;
                if (dot(rNrm, keyDir) > 0.05f) {
                    ray rSh;
                    rSh.origin = rPos;
                    rSh.direction = keyDir;
                    rSh.min_distance = 0.05f;
                    rSh.max_distance = 96.0f;
                    if (shadowInter.intersect(rSh, sceneTlas).type == intersection_type::none &&
                        (uFrame.dimensionId != 0 || !canSampleVoxels || keyDir.y <= 0.01f ||
                         !isSunRayBlockedByHeightmapRoof(voxelGrid, vOrg, uFrame.camWorldPos.xyz + rPos, keyDir))) {
                        rSunVis = 1.0f;
                    }
                }
                bool rSealed = false;
                if (uFrame.dimensionId == 0 && rSunVis < 0.5f) {
                    if (canSampleVoxels) {
                        rSealed = isColumnSkyBlockedFast(voxelGrid, vOrg, uFrame.camWorldPos.xyz + rPos);
                    } else {
                        ray rSkyProbe;
                        rSkyProbe.origin = rPos;
                        rSkyProbe.direction = float3(0.0f, 1.0f, 0.0f);
                        rSkyProbe.min_distance = 0.05f;
                        rSkyProbe.max_distance = 64.0f;
                        rSealed = (shadowInter.intersect(rSkyProbe, sceneTlas).type != intersection_type::none);
                    }
                }
                float3 rAmb = rSealed ? float3(0.012f, 0.016f, 0.024f) : (skyAmb * 0.56f);
                float3 rNeeWater = float3(0.0f);
                uint wLoopLim = (rSealed || env.nightFactor > 0.2f || uFrame.dimensionId == -1) ? min(lightCount, 3u) : 0u;
                for (uint wli = 0u; wli < wLoopLim; ++wli) {
                    float4 lpW = metality_light_pos_power(emissiveLights, wli);
                    float3 toLW = lpW.xyz - rPos;
                    float d2W = dot(toLW, toLW);
                    float maxRW = evalPointLightMaxRange(lpW.w);
                    if (d2W >= maxRW * maxRW || d2W < 0.005f) continue;
                    float dW = sqrt(d2W);
                    float3 lDirW = toLW / dW;
                    float ndW = max(dot(rNrm, lDirW), 0.0f);
                    if (ndW <= 0.001f) continue;
                    float rFadeW = evalPointLightWindow(dW, maxRW);
                    float wAtten = (lpW.w / (d2W + 1.25f)) * ndW * rFadeW * 0.75f;
                    if (wAtten <= 0.0008f) continue;
                    float4 lcW = metality_light_color_radius(emissiveLights, wli);
                    float3 wVisCol = float3(1.0f, 1.0f, 1.0f);
                    if (dW > 0.08f) {
                        if (enableShadows || !canSampleVoxels) {
                            bool wSolid = (lcW.w >= 0.36f);
                            float wSelfMargin = wSolid ? clamp(lcW.w * 2.10f + 0.15f, 1.05f, 2.55f) : 0.03f;
                            float wAnyMax = max(dW - wSelfMargin, 0.0f);
                            if (wAnyMax > 0.02f) {
                                ray wAnyRay; wAnyRay.origin = rPos; wAnyRay.direction = lDirW;
                                wAnyRay.min_distance = 0.015f; wAnyRay.max_distance = wAnyMax;
                                if (shadowInter.intersect(wAnyRay, sceneTlas).type != intersection_type::none) {
                                    wVisCol = float3(0.0f);
                                }
                            }
                            float wTraceLen = max(dW - 0.03f, 0.0f);
                            float wNearStart = max(wAnyMax, 0.015f);
                            if (dot(wVisCol, float3(1.0f)) > 0.5f && wSolid && wTraceLen > wNearStart + 0.02f) {
                                ray wCloseRay; wCloseRay.origin = rPos; wCloseRay.direction = lDirW;
                                wCloseRay.min_distance = wNearStart; wCloseRay.max_distance = wTraceLen;
                                auto wLHit = closestInter.intersect(wCloseRay, sceneTlas);
                                if (wLHit.type != intersection_type::none) {
                                    uint wqIdx = instanceMetaOffsets[wLHit.instance_id] + (wLHit.primitive_id >> 1u);
                                    uint wHitEmit = (quadMeta[wqIdx] >> 3u) & 0xFu;
                                    if (wHitEmit == 0u) wVisCol = float3(0.0f);
                                }
                            }
                            if (hasStainedGlass && canSampleVoxels && dot(wVisCol, float3(1.0f)) > 0.5f) {
                                int maxGStepsW = clamp(int(ceil(dW * 1.65f)) + 3, 4, 24);
                                wVisCol *= traceStainedGlassFilterDda(
                                    voxelGrid, vOrg, uFrame.camWorldPos.xyz + rPos, lDirW, dW + 0.08f, maxGStepsW);
                            }
                        } else {
                            int maxSteps = clamp(int(ceil(dW * 1.65f)) + 3, 4, 24);
                            wVisCol = tracePointLightVoxelVisibilityAndGlassDda(
                                voxelGrid, vOrg, uFrame.camWorldPos.xyz + rPos, lDirW, dW, hasStainedGlass, maxSteps);
                        }
                    }
                    if (dot(wVisCol, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
                    rNeeWater += lcW.rgb * wVisCol * wAtten;
                }
                float3 wSunTint = float3(1.0f, 1.0f, 1.0f);
                if (rSunVis > 0.5f && hasStainedGlass && canSampleVoxels && keyDir.y > 0.02f) {
                    wSunTint = evalSmoothGlassGain(traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + rPos, keyDir, 32.0f, 32));
                }
                float3 litHit = rAlbedo * rBackScale * (directCol * wSunTint * max(dot(rNrm, keyDir), 0.0f) * rSunVis + rAmb + rNeeWater)
                              + rAlbedo * (rEmit * 10.5f);
                if (hasStainedGlass && canSampleVoxels) {
                    litHit *= traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + rray.origin, reflDir, min(rhit.distance, 24.0f), 24);
                }
                float fogBlend = 1.0f - exp(-rhit.distance * 0.0042f);
                float3 missBg = rSealed
                    ? float3(0.008f, 0.012f, 0.018f)
                    : float3(sampleSkyLut(skyViewLut, reflDir));
                float3 reflRadiance = lerp(litHit, missBg, clamp(fogBlend, 0.0f, 0.85f));
                reflOut = float4(reflRadiance, 1.0f);
                }
            } else {
                float waterSkyMissW = 1.0f;
                if (uFrame.dimensionId == 0) {
                    if (canSampleVoxels) {
                        float originSky = evalSoftSolidSkyExposureFast(voxelGrid, vOrg, waterSurfWorld + float3(0.0f, 0.05f, 0.0f));
                        waterSkyMissW = smoothstep(0.02f, 0.28f, originSky) * smoothstep(-0.08f, 0.04f, reflDir.y);
                    } else {
                        ray wSkyProbe;
                        wSkyProbe.origin = rray.origin + float3(0.0f, 0.05f, 0.0f);
                        wSkyProbe.direction = float3(0.0f, 1.0f, 0.0f);
                        wSkyProbe.min_distance = 0.05f;
                        wSkyProbe.max_distance = 64.0f;
                        waterSkyMissW = (shadowInter.intersect(wSkyProbe, sceneTlas).type != intersection_type::none)
                            ? 0.0f
                            : smoothstep(-0.08f, 0.04f, reflDir.y);
                    }
                }
                float3 wMissGlass = (hasStainedGlass && canSampleVoxels)
                    ? traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + rray.origin, reflDir, 24.0f, 24)
                    : float3(1.0f, 1.0f, 1.0f);
                float3 wSkyCol = float3(sampleSkyLut(skyReflLut, float3(reflDir.x, max(reflDir.y, 0.01f), reflDir.z))) * wMissGlass;
                reflOut = float4(lerp(float3(0.008f, 0.012f, 0.018f), wSkyCol, waterSkyMissW), 1.0f);
            }
            }
        } else if (enableRefl && !isSky) {
            bool isOutdoorRainGround = (enablePbrRain && uFrame.dimensionId == 0 && env.rainFactor > 0.05f && nrm.y > 0.78f && !pbr.active && voxelTag != 8u);
            float2 rainPW = isOutdoorRainGround ? evalRainPuddleMask(worldPos.xz, env.rainFactor) : float2(0.0f, 0.0f);
            if (rainPW.y > 0.01f) {
                if (canSampleVoxels) {
                    float rainExpose = evalSoftRainExposure(voxelGrid, vOrg, worldPos);
                    rainPW = float2(rainPW.x * smoothstep(0.22f, 0.92f, rainExpose), rainPW.y * rainExpose);
                } else {
                    ray rRainSky;
                    rRainSky.origin = traceOrigin;
                    rRainSky.direction = float3(0.0f, 1.0f, 0.0f);
                    rRainSky.min_distance = 0.02f;
                    rRainSky.max_distance = 64.0f;
                    if (shadowInter.intersect(rRainSky, sceneTlas).type != intersection_type::none) {
                        rainPW = float2(0.0f, 0.0f);
                    }
                }
            }
            bool isRainWet = (rainPW.y > 0.01f);
            float rough = pbr.active ? pbr.roughness : (isRainWet ? lerp(0.18f, 0.03f, rainPW.x) : ((voxelTag == 8u) ? 0.02f : 0.08f));
            bool traceSurfRefl = (enablePbrRain && pbr.active && rough <= 0.42f) || isRainWet || (voxelTag == 8u) || (uFrame.dimensionId == 1 && nrm.y > 0.72f);
            if (traceSurfRefl) {
                float3 surfReflNrm = nrm;
                if (isRainWet) {
                    float2 rip = evalRaindropRippleNormal(worldPos.xz, uFrame.timeSeconds, rainPW.x);
                    surfReflNrm = normalize(nrm + float3(-rip.x, 0.0f, -rip.y));
                }
                float3 reflDir = reflect(-viewDir, surfReflNrm);
                if (rough > 0.06f) {
                    float3 rUp = abs(reflDir.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
                    float3 rT = normalize(cross(rUp, reflDir));
                    float3 rB = cross(reflDir, rT);
                    float jAng = r0 * METEOR_TAU;
                    float jSpread = rough * rough * 0.65f * sqrt(max(r1, 0.01f));
                    reflDir = normalize(reflDir + (rT * cos(jAng) + rB * sin(jAng)) * jSpread);
                }
                ray rray;
                rray.origin = traceOrigin;
                rray.direction = reflDir;
                rray.min_distance = 0.004f;
                rray.max_distance = 160.0f;
                auto rhit = closestInter.intersect(rray, sceneTlas);
                if (rhit.type != intersection_type::none && rhit.distance < 0.12f) {
                    uint qIdxPre = instanceMetaOffsets[rhit.instance_id] + (rhit.primitive_id >> 1u);
                    uint fdirPre = quadMeta[qIdxPre] & 7u;
                    if (dot(decodeRtFaceNormal(fdirPre), reflDir) > 0.15f) {
                        rray.origin = traceOrigin + reflDir * (rhit.distance + 0.04f);
                        rhit = closestInter.intersect(rray, sceneTlas);
                    }
                }
                if (rhit.type != intersection_type::none) {
                    uint qIdx = instanceMetaOffsets[rhit.instance_id] + (rhit.primitive_id >> 1u);
                    uint meta = quadMeta[qIdx];
                    uint fdir = meta & 7u;
                    bool hitIsFoliageR = ((meta & 0x80u) != 0u);
                    float hitEmissive = float((meta >> 3u) & 0xFu) / 15.0f;
                    float3 hitAlbedo = float3(float((meta >> 8u) & 0xFFu),
                                              float((meta >> 16u) & 0xFFu),
                                              float((meta >> 24u) & 0xFFu)) / 255.0f * 0.85f + 0.06f;
                    float3 hitNrm = decodeRtFaceNormal(fdir);
                    float surfBackScale = 1.0f;
                    if (dot(reflDir, hitNrm) > 0.0f) {
                        hitNrm = -hitNrm;
                        surfBackScale = hitIsFoliageR ? 1.0f : 0.78f;
                    }
                    {
                    float3 hitPos = rray.origin + reflDir * rhit.distance + hitNrm * 0.03f;
                    float hitSunVis = (uFrame.dimensionId == -1) ? 0.35f : 0.0f;
                    if (uFrame.dimensionId != -1 && dot(hitNrm, keyDir) > 0.05f) {
                        ray rShadow;
                        rShadow.origin = hitPos;
                        rShadow.direction = keyDir;
                        rShadow.min_distance = 0.015f;
                        rShadow.max_distance = 80.0f;
                        if (shadowInter.intersect(rShadow, sceneTlas).type == intersection_type::none &&
                            (uFrame.dimensionId != 0 || !canSampleVoxels || keyDir.y <= 0.01f ||
                             !isSunRayBlockedByHeightmapRoof(voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, keyDir))) {
                            hitSunVis = 1.0f;
                        }
                    }

                    // Gate reflected wall ambient by actual sky visibility so sealed dark rooms stay dark in mirrors/gems
                    float3 rAmbCol = (uFrame.dimensionId == -1) ? (skyAmb * 0.28f) : float3(0.008f, 0.011f, 0.016f);
                    if (uFrame.dimensionId == 0) {
                        if (hitSunVis > 0.5f) {
                            rAmbCol = skyAmb * 0.42f;
                        } else if (canSampleVoxels) {
                            if (!isColumnSkyBlockedFast(voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos)) {
                                rAmbCol = skyAmb * 0.32f;
                            }
                        } else {
                            ray rSkyProbe;
                            rSkyProbe.origin = hitPos;
                            rSkyProbe.direction = normalize(hitNrm * 0.35f + float3(0.0f, 0.94f, 0.0f));
                            rSkyProbe.min_distance = 0.015f;
                            rSkyProbe.max_distance = 48.0f;
                            if (shadowInter.intersect(rSkyProbe, sceneTlas).type == intersection_type::none) {
                                rAmbCol = skyAmb * 0.32f;
                            }
                        }
                    }

                    // Include nearby wall-occluded point lights on reflected walls
                    float3 rNeeCol = float3(0.0f);
                    uint rLoopLim = min(lightCount, 3u);
                    uint rRtCnt = 0u;
                    for (uint ri = 0u; ri < rLoopLim; ++ri) {
                        float4 lpR = metality_light_pos_power(emissiveLights, ri);
                        float3 toLR = lpR.xyz - hitPos;
                        float d2R = dot(toLR, toLR);
                        float maxRR = evalPointLightMaxRange(lpR.w);
                        if (d2R >= maxRR * maxRR || d2R < 0.005f) continue;
                        float dRDist = sqrt(d2R);
                        float3 lDirR = toLR / dRDist;
                        float ndR = max(dot(hitNrm, lDirR), 0.0f);
                        if (ndR <= 0.001f) continue;
                        float rFadeR = evalPointLightWindow(dRDist, maxRR);
                        float rAtten = (lpR.w / (d2R + 1.25f)) * ndR * rFadeR;
                        if (rAtten <= 0.0008f) continue;

                        float4 lcR = metality_light_color_radius(emissiveLights, ri);
                        float3 rVisCol = float3(1.0f, 1.0f, 1.0f);
                        if (dRDist > 0.08f) {
                            if (enableShadows || !canSampleVoxels) {
                                if (rRtCnt >= 3u) continue;
                                ++rRtCnt;
                                bool rSolid = (lcR.w >= 0.36f);
                                float rSelfMargin = rSolid ? clamp(lcR.w * 2.10f + 0.15f, 1.05f, 2.55f) : 0.03f;
                                float rAnyMax = max(dRDist - rSelfMargin, 0.0f);
                                if (rAnyMax > 0.02f) {
                                    ray rAnyRay; rAnyRay.origin = hitPos; rAnyRay.direction = lDirR;
                                    rAnyRay.min_distance = 0.015f; rAnyRay.max_distance = rAnyMax;
                                    if (shadowInter.intersect(rAnyRay, sceneTlas).type != intersection_type::none) {
                                        rVisCol = float3(0.0f);
                                    }
                                }
                                float rTraceLen = max(dRDist - 0.03f, 0.0f);
                                float rNearStart = max(rAnyMax, 0.015f);
                                if (dot(rVisCol, float3(1.0f)) > 0.5f && rSolid && rTraceLen > rNearStart + 0.02f) {
                                    ray rLightRay;
                                    rLightRay.origin = hitPos;
                                    rLightRay.direction = lDirR;
                                    rLightRay.min_distance = rNearStart;
                                    rLightRay.max_distance = rTraceLen;
                                    auto rLHit = closestInter.intersect(rLightRay, sceneTlas);
                                    if (rLHit.type != intersection_type::none) {
                                        uint rqIdx = instanceMetaOffsets[rLHit.instance_id] + (rLHit.primitive_id >> 1u);
                                        uint rHitEmit = (quadMeta[rqIdx] >> 3u) & 0xFu;
                                        if (rHitEmit == 0u || (dRDist - rLHit.distance) > rSelfMargin) {
                                            rVisCol = float3(0.0f);
                                        }
                                    }
                                }
                                if (hasStainedGlass && canSampleVoxels && dot(rVisCol, float3(1.0f)) > 0.5f) {
                                    int maxGStepsR = clamp(int(ceil(dRDist * 1.65f)) + 3, 4, 24);
                                    rVisCol *= traceStainedGlassFilterDda(
                                        voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, lDirR, dRDist + 0.08f, maxGStepsR);
                                }
                            } else {
                                int maxSteps = clamp(int(ceil(dRDist * 1.65f)) + 3, 4, 24);
                                rVisCol = tracePointLightVoxelVisibilityAndGlassDda(
                                    voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, lDirR, dRDist, hasStainedGlass, maxSteps);
                            }
                        }
                        if (dot(rVisCol, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
                        rNeeCol += lcR.rgb * rVisCol * rAtten;
                    }

                    float3 rSunTint = float3(1.0f, 1.0f, 1.0f);
                    if (hitSunVis > 0.5f && hasStainedGlass && canSampleVoxels && keyDir.y > 0.02f) {
                        rSunTint = evalSmoothGlassGain(traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + hitPos, keyDir, 32.0f, 32));
                    }
                    float3 litHit = hitAlbedo * surfBackScale * (directCol * rSunTint * max(dot(hitNrm, keyDir), 0.0f) * hitSunVis + rAmbCol + rNeeCol)
                                  + hitAlbedo * (hitEmissive * 14.5f);
                    if (hasStainedGlass && canSampleVoxels) {
                        litHit *= traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin, reflDir, min(rhit.distance, 24.0f), 24);
                    }
                    float fogBlend = 1.0f - exp(-max(rhit.distance - 38.0f, 0.0f) * 0.0055f);
                    float3 missBg = (uFrame.dimensionId == 0 && (reflDir.y < -0.02f || (hitSunVis < 0.5f && rAmbCol.b < 0.02f)))
                        ? float3(0.008f, 0.011f, 0.016f)
                        : float3(sampleSkyLut(skyViewLut, reflDir));
                    litHit = lerp(litHit, missBg, clamp(fogBlend, 0.0f, 0.85f));
                    reflOut = float4(litHit, 1.0f);
                    }
                } else {
                    float surfSkyMissW = 1.0f;
                    if (uFrame.dimensionId == 0) {
                        if (canSampleVoxels) {
                            float originSky = evalSoftSolidSkyExposureFast(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin);
                            surfSkyMissW = smoothstep(0.02f, 0.28f, originSky) * smoothstep(-0.08f, 0.04f, reflDir.y);
                        } else {
                            ray mSkyProbe;
                            mSkyProbe.origin = traceOrigin;
                            mSkyProbe.direction = float3(0.0f, 1.0f, 0.0f);
                            mSkyProbe.min_distance = 0.05f;
                            mSkyProbe.max_distance = 64.0f;
                            surfSkyMissW = (shadowInter.intersect(mSkyProbe, sceneTlas).type != intersection_type::none)
                                ? 0.0f
                                : smoothstep(-0.08f, 0.04f, reflDir.y);
                        }
                    }
                    float3 rMissGlass = (hasStainedGlass && canSampleVoxels)
                        ? traceStainedGlassFilterDda(voxelGrid, vOrg, uFrame.camWorldPos.xyz + traceOrigin, reflDir, 24.0f, 24)
                        : float3(1.0f, 1.0f, 1.0f);
                    float3 rSkyCol = float3(sampleSkyLut(skyReflLut, float3(reflDir.x, max(reflDir.y, 0.01f), reflDir.z))) * rMissGlass;
                    reflOut = float4(lerp(float3(0.008f, 0.011f, 0.016f), rSkyCol, surfSkyMissW), 1.0f);
                }
            }
        }
    } else if (canSampleVoxels && !isSky) {
        // M1 / M2 512x128x512 Voxel DDA + World-Y Heightmap Fallback (Soft Sun Shadow, Entity Shadows, Voxel-Shadowed NEE Lights & Sky AO)
        bool ddaBacklitLeaf = (voxelTag == 2u && dot(nrm, keyDir) <= 0.0f && keyDir.y > 0.02f);
        if (!enableShadows && uFrame.dimensionId != -1) {
            shadowVis = smoothstep(0.0f, 0.25f, keyDir.y) * smoothstep(-0.10f, 0.35f, traceNrm.y) * 0.85f;
            if (uFrame.dimensionId == 0 && isColumnSkyBlockedFast(voxelGrid, vOrg, worldPos + safeOriginOff)) {
                shadowVis = 0.0f;
            }
            sunVisRgb = float3(shadowVis);
            if (hasStainedGlass && shadowVis > 0.005f && keyDir.y > 0.02f) {
                sunVisRgb = evalSmoothGlassGain(traceStainedGlassFilterDda(voxelGrid, vOrg, worldPos + safeOriginOff, keyDir, 36.0f, 36, true)) * shadowVis;
            }
        } else if (uFrame.dimensionId != -1 && (dot(nrm, keyDir) > 0.0f || ddaBacklitLeaf || isPassThroughVeg)) {
            float3 sUp = abs(keyDir.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
            float3 sT = normalize(cross(sUp, keyDir));
            float3 sB = cross(keyDir, sT);
            float coneRad = lerp(0.009f, 0.034f, env.rainFactor);
            float phi = ignStatic.x * METEOR_TAU;
            float rad = coneRad * sqrt(clamp(0.18f + 0.82f * ignStatic.y, 0.0f, 1.0f));
            float3 sDir = normalize(keyDir + (sT * cos(phi) + sB * sin(phi)) * rad);

            float3 startW = isPassThroughVeg
                ? (worldPos + safeOriginOff + keyDir * 0.25f + float3(0.0f, 0.08f, 0.0f))
                : (ddaBacklitLeaf ? (worldPos + keyDir * 1.05f) : (worldPos + safeOriginOff));
            // Entity sun shadows are evaluated crisply at full 1.0x resolution in rt_world_composite.slang
            float occluded = 0.0f;
            float tStep = 0.0f;
            for (int st = 1; st <= 32 && occluded < 0.5f; ++st) {
                tStep += 0.80f + float(st) * 0.035f;
                float3 p = startW + sDir * tStep;
                int cx = int(floor(p.x)) - vOrg.x;
                int cy = int(floor(p.y)) - vOrg.y;
                int cz = int(floor(p.z)) - vOrg.z;
                if (cx >= 0 && cx < 512 && cy >= 0 && cy < 128 && cz >= 0 && cz < 512) {
                    uint idx = uint((cy * 512 + cz) * 512 + cx);
                    uint v = metality_voxel_read_byte(voxelGrid, idx);
                    uint vTag = metality_voxel_tag(v);
                    if (v != 0u && ((vTag != 3u && (vTag < 8u || vTag == 12u)) ||
                                    (vTag >= 14u && pointInSubBlockVoxel(vTag, metality_voxel_sub(v), p - floor(p))))) {
                        occluded = 1.0f;
                        break;
                    }
                }
            }
            float hmVis = (uFrame.dimensionId == 0)
                ? evalHeightmapFarShadow(voxelGrid, vOrg, startW, sDir)
                : 1.0f;
            shadowVis = min(1.0f - occluded, hmVis) * (ddaBacklitLeaf ? 0.55f : 1.0f);
            if (shadowVis > 0.005f && hasStainedGlass && keyDir.y > 0.02f) {
                sunVisRgb = evalSmoothGlassGain(traceStainedGlassFilterDda(voxelGrid, vOrg, startW, sDir, 36.0f, 36, true)) * shadowVis;
            } else {
                sunVisRgb = float3(shadowVis);
            }
        } else {
            shadowVis = 0.0f;
            sunVisRgb = float3(0.0f);
        }
        float hemiOcc = 0.0f;
        for (int vi = 1; vi <= 4; ++vi) {
            float3 p = worldPos + traceNrm * (0.4f + float(vi) * 0.75f);
            int cx = int(floor(p.x)) - vOrg.x;
            int cy = int(floor(p.y)) - vOrg.y;
            int cz = int(floor(p.z)) - vOrg.z;
            if (cx >= 0 && cx < 512 && cy >= 0 && cy < 128 && cz >= 0 && cz < 512) {
                uint idx = uint((cy * 512 + cz) * 512 + cx);
                uint v = metality_voxel_read_byte(voxelGrid, idx);
                uint vTag = metality_voxel_tag(v);
                if (v != 0u && ((vTag != 3u && (vTag < 8u || vTag == 12u)) ||
                                (vTag >= 14u && pointInSubBlockVoxel(vTag, metality_voxel_sub(v), p - floor(p))))) {
                    hemiOcc += 0.22f;
                }
            }
        }
        if (uFrame.dimensionId == 0) {
            float hmOpen = evalSmoothSkyOpennessFast(voxelGrid, vOrg, worldPos + safeOriginOff, traceNrm, ign);
            hemiOcc = max(hemiOcc, (1.0f - hmOpen) * 0.42f);
        }
        uint ddaEntTestedLights = 0u;
        uint ddaTracedLights = 0u;
        uint ddaWrapTraced = 0u;
        uint ddaLitLights = 0u;
        uint rbLi0 = 0xFFFFFFFFu;
        uint rbLi1 = 0xFFFFFFFFu;
        float rbScore0 = 0.0f;
        float rbScore1 = 0.0f;
        uint di0 = 0u, di1 = 0u, di2 = 0u, di3 = 0u, di4 = 0u, di5 = 0u, di6 = 0u, di7 = 0u, di8 = 0u, di9 = 0u;
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f, dw4 = 0.0f, dw5 = 0.0f, dw6 = 0.0f, dw7 = 0.0f, dw8 = 0.0f, dw9 = 0.0f;
        uint ddaTopCnt = 0u;
        for (uint ti = 0u; ti < tileCnt; ++ti) {
            uint lIdx = metality_light_cluster_index(tileLightGrid, tileCluster, ti);
            if (lIdx >= lightCount) continue;
            float4 lp = metality_light_pos_power(emissiveLights, lIdx);
            float3 lDiff = lp.xyz - relPos;
            float dist2 = dot(lDiff, lDiff);
            float maxRange = evalPointLightMaxRange(lp.w);
            if (dist2 >= maxRange * maxRange || dist2 < 0.005f) continue;
            float dist = sqrt(dist2);
            float rangeFade = evalPointLightWindow(dist, maxRange);
            float3 lDir = lDiff / dist;
            float ndL = dot(nrm, lDir);
            if (ndL <= 0.08f) {
                float rbW = (lp.w / (dist2 + 2.5f)) * rangeFade;
                if (rbW > rbScore0) {
                    rbScore1 = rbScore0;
                    rbLi1 = rbLi0;
                    rbScore0 = rbW;
                    rbLi0 = lIdx;
                } else if (rbW > rbScore1) {
                    rbScore1 = rbW;
                    rbLi1 = lIdx;
                }
            }
            float geomTerm = evalPointLightGeomTerm(nrm, lDir, dist, voxelTag, voxelSub, isWater);
            float wrapBounce = (dist > 0.65f && ndL > -0.45f)
                ? (0.16f * smoothstep(-0.45f, 0.15f, ndL) * (1.0f - geomTerm))
                : 0.0f;
            float effGeom = geomTerm + wrapBounce;
            if (effGeom <= 0.0001f) continue;
            float baseW = (lp.w / (dist2 + 1.15f)) * rangeFade * effGeom;
            if (baseW < 0.0012f || baseW <= dw9) continue;
            uint ci = lIdx; float cw = baseW;
            if (cw > dw0) { float tW = dw0; dw0 = cw; cw = tW; uint tI = di0; di0 = ci; ci = tI; }
            if (cw > dw1) { float tW = dw1; dw1 = cw; cw = tW; uint tI = di1; di1 = ci; ci = tI; }
            if (cw > dw2) { float tW = dw2; dw2 = cw; cw = tW; uint tI = di2; di2 = ci; ci = tI; }
            if (cw > dw3) { float tW = dw3; dw3 = cw; cw = tW; uint tI = di3; di3 = ci; ci = tI; }
            if (cw > dw4) { float tW = dw4; dw4 = cw; cw = tW; uint tI = di4; di4 = ci; ci = tI; }
            if (cw > dw5) { float tW = dw5; dw5 = cw; cw = tW; uint tI = di5; di5 = ci; ci = tI; }
            if (cw > dw6) { float tW = dw6; dw6 = cw; cw = tW; uint tI = di6; di6 = ci; ci = tI; }
            if (cw > dw7) { float tW = dw7; dw7 = cw; cw = tW; uint tI = di7; di7 = ci; ci = tI; }
            if (cw > dw8) { float tW = dw8; dw8 = cw; cw = tW; uint tI = di8; di8 = ci; ci = tI; }
            if (cw > dw9) { dw9 = cw; di9 = ci; }
            if (ddaTopCnt < 10u) ++ddaTopCnt;
        }
        for (uint ki = 0u; ki < ddaTopCnt && ddaLitLights < maxLitLights; ++ki) {
            uint effDdaMaxTraced = (ddaLitLights < 2u || luminance(neeAccum) < 0.22f) ? maxTracedDark : maxTracedLights;
            if (ddaTracedLights >= effDdaMaxTraced) break;
            uint lIdx = di0;
            if (ki == 1u) lIdx = di1;
            else if (ki == 2u) lIdx = di2;
            else if (ki == 3u) lIdx = di3;
            else if (ki == 4u) lIdx = di4;
            else if (ki == 5u) lIdx = di5;
            else if (ki == 6u) lIdx = di6;
            else if (ki == 7u) lIdx = di7;
            else if (ki == 8u) lIdx = di8;
            else if (ki == 9u) lIdx = di9;
            float4 lp = metality_light_pos_power(emissiveLights, lIdx);
            float3 lDiff = lp.xyz - relPos;
            float dist2 = dot(lDiff, lDiff);
            float dist = sqrt(max(dist2, 0.005f));
            float3 lDir = lDiff / dist;
            float ndL = dot(nrm, lDir);
            float geomTerm = evalPointLightGeomTerm(nrm, lDir, dist, voxelTag, voxelSub, isWater);
            float baseW = (ki == 0u) ? dw0 : ((ki == 1u) ? dw1 : ((ki == 2u) ? dw2 : ((ki == 3u) ? dw3 : ((ki == 4u) ? dw4 : ((ki == 5u) ? dw5 : ((ki == 6u) ? dw6 : ((ki == 7u) ? dw7 : ((ki == 8u) ? dw8 : dw9))))))));

            bool isDdaWrapOnly = (geomTerm <= 0.0001f);
            if (isDdaWrapOnly) {
                if (ddaLitLights > 0u || ddaWrapTraced >= 2u) continue;
                ++ddaWrapTraced;
            } else {
                ++ddaTracedLights;
            }
            float4 lc = metality_light_color_radius(emissiveLights, lIdx);
            bool ddaGlassBackLit = (voxelTag == 8u && ndL < -0.05f);
            float3 ddaRayRelOrigin = ddaGlassBackLit ? (relPos - domAxis * 0.04f) : (relPos + safeOriginOff);
            float3 toLStartD = lp.xyz - ddaRayRelOrigin;
            float dStartD = length(toLStartD);
            float3 lightCol = lc.rgb;
            if (dStartD > 0.35f) {
                float3 lDirStartD = toLStartD / dStartD;
                float traceLen = max(dStartD - ((lc.w > 0.8f) ? 0.65f : 0.20f), 0.0f);
                if (dStartD < 14.0f && ddaEntTestedLights < 3u && traceLen > 0.05f) {
                    ++ddaEntTestedLights;
                    lightCol *= evalEntityShadowSoftVis(entityShadowCasters, relPos, ddaRayRelOrigin, lDirStartD, lp.xyz, traceLen, lc.w);
                    if (dot(lightCol, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) {
                        continue;
                    }
                }
                int maxSteps = clamp(int(ceil(dStartD * 1.65f)) + 3, 4, 44);
                lightCol *= tracePointLightVoxelVisibilityAndGlassDda(
                    voxelGrid, vOrg, uFrame.camWorldPos.xyz + ddaRayRelOrigin, lDirStartD, dStartD, hasStainedGlass, maxSteps);
            }
            if (dot(lightCol, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
            neeAccum += lightCol * baseW;
            if (!isDdaWrapOnly) {
                ++ddaLitLights;
            }
        }
        if (ddaLitLights == 0u && ddaTopCnt == 10u && tileCnt > 10u) {
            float cutW = dw9;
            uint ri0 = 0u, ri1 = 0u, ri2 = 0u, ri3 = 0u, ri4 = 0u, ri5 = 0u, ri6 = 0u, ri7 = 0u;
            float rw0 = 0.0f, rw1 = 0.0f, rw2 = 0.0f, rw3 = 0.0f, rw4 = 0.0f, rw5 = 0.0f, rw6 = 0.0f, rw7 = 0.0f;
            uint rCnt = 0u;
            for (uint ti = 0u; ti < tileCnt; ++ti) {
                uint lIdx = metality_light_cluster_index(tileLightGrid, tileCluster, ti);
                if (lIdx >= lightCount) continue;
                float4 lp = metality_light_pos_power(emissiveLights, lIdx);
                float3 lDiff = lp.xyz - relPos;
                float dist2 = dot(lDiff, lDiff);
                float maxRange = evalPointLightMaxRange(lp.w);
                if (dist2 >= maxRange * maxRange || dist2 < 0.005f) continue;
                float dist = sqrt(dist2);
                float rangeFade = evalPointLightWindow(dist, maxRange);
                float3 lDir = lDiff / dist;
                float geomTerm = evalPointLightGeomTerm(nrm, lDir, dist, voxelTag, voxelSub, isWater);
                float ndL = dot(nrm, lDir);
                float wrapBounce = (dist > 0.65f && ndL > -0.45f)
                    ? (0.16f * smoothstep(-0.45f, 0.15f, ndL) * (1.0f - geomTerm))
                    : 0.0f;
                float effGeom = geomTerm + wrapBounce;
                if (effGeom <= 0.0001f) continue;
                float baseW = (lp.w / (dist2 + 1.15f)) * rangeFade * effGeom;
                if (baseW >= cutW || baseW < 0.0012f || baseW <= rw7) continue;
                uint ci = lIdx; float cw = baseW;
                if (cw > rw0) { float tW = rw0; rw0 = cw; cw = tW; uint tI = ri0; ri0 = ci; ci = tI; }
                if (cw > rw1) { float tW = rw1; rw1 = cw; cw = tW; uint tI = ri1; ri1 = ci; ci = tI; }
                if (cw > rw2) { float tW = rw2; rw2 = cw; cw = tW; uint tI = ri2; ri2 = ci; ci = tI; }
                if (cw > rw3) { float tW = rw3; rw3 = cw; cw = tW; uint tI = ri3; ri3 = ci; ci = tI; }
                if (cw > rw4) { float tW = rw4; rw4 = cw; cw = tW; uint tI = ri4; ri4 = ci; ci = tI; }
                if (cw > rw5) { float tW = rw5; rw5 = cw; cw = tW; uint tI = ri5; ri5 = ci; ci = tI; }
                if (cw > rw6) { float tW = rw6; rw6 = cw; cw = tW; uint tI = ri6; ri6 = ci; ci = tI; }
                if (cw > rw7) { rw7 = cw; ri7 = ci; }
                if (rCnt < 8u) ++rCnt;
            }
            for (uint rk = 0u; rk < rCnt && ddaLitLights < 2u; ++rk) {
                uint lIdx = (rk == 0u) ? ri0 : ((rk == 1u) ? ri1 : ((rk == 2u) ? ri2 : ((rk == 3u) ? ri3 : ((rk == 4u) ? ri4 : ((rk == 5u) ? ri5 : ((rk == 6u) ? ri6 : ri7))))));
                float baseW = (rk == 0u) ? rw0 : ((rk == 1u) ? rw1 : ((rk == 2u) ? rw2 : ((rk == 3u) ? rw3 : ((rk == 4u) ? rw4 : ((rk == 5u) ? rw5 : ((rk == 6u) ? rw6 : rw7))))));
                float4 lp = metality_light_pos_power(emissiveLights, lIdx);
                float4 lc = metality_light_color_radius(emissiveLights, lIdx);
                float ndL = dot(nrm, normalize(lp.xyz - relPos));
                bool ddaGlassBackLit = (voxelTag == 8u && ndL < -0.05f);
                float3 ddaRayRelOrigin = ddaGlassBackLit ? (relPos - domAxis * 0.04f) : (relPos + safeOriginOff);
                float3 toLStartD = lp.xyz - ddaRayRelOrigin;
                float dStartD = length(toLStartD);
                float3 lightCol = lc.rgb;
                if (dStartD > 0.35f) {
                    lightCol *= tracePointLightVoxelVisibilityAndGlassDda(
                        voxelGrid, vOrg, uFrame.camWorldPos.xyz + ddaRayRelOrigin, toLStartD / dStartD, dStartD,
                        hasStainedGlass, clamp(int(ceil(dStartD * 1.35f)) + 2, 4, 28));
                }
                if (dot(lightCol, float3(1.0f, 1.0f, 1.0f)) <= 0.001f) continue;
                neeAccum += lightCol * baseW;
                ++ddaLitLights;
            }
        }
        // Leak-proof indoor room-bounce probe for beam undersides / back-facing surfaces (M1/M2 DDA parity with Dusk)
        if (rbLi0 != 0xFFFFFFFFu && !isWater) {
            float3 pMidW = worldPos + nrm * 0.55f;
            float3 pBounceW = worldPos + nrm * 1.15f;
            if (!isPointBlockedInVoxel(voxelGrid, vOrg, pMidW) && !isPointBlockedInVoxel(voxelGrid, vOrg, pBounceW)) {
                for (int rbi = 0; rbi < 2; ++rbi) {
                    uint rLi = (rbi == 0) ? rbLi0 : rbLi1;
                    if (rLi == 0xFFFFFFFFu) break;
                    float4 rlp = metality_light_pos_power(emissiveLights, rLi);
                    float3 rToL = (uFrame.camWorldPos.xyz + rlp.xyz) - pBounceW;
                    float rDist2 = dot(rToL, rToL);
                    float rMaxR = evalPointLightMaxRange(rlp.w);
                    if (rDist2 >= rMaxR * rMaxR || rDist2 < 0.05f) continue;
                    float rDist = sqrt(rDist2);
                    float rWin = evalPointLightWindow(rDist, rMaxR);
                    float rAtten = (rlp.w / (rDist2 + 2.5f)) * 0.16f * rWin;
                    if (rAtten <= 0.0008f) continue;
                    int rSteps = clamp(int(ceil(rDist * 1.50f)) + 2, 4, 24);
                    float3 rVis = tracePointLightVoxelVisibilityAndGlassDda(
                        voxelGrid, vOrg, pBounceW, rToL / rDist, rDist, hasStainedGlass, rSteps);
                    if (dot(rVis, float3(1.0f, 1.0f, 1.0f)) > 0.001f) {
                        float4 rlc = metality_light_color_radius(emissiveLights, rLi);
                        neeAccum += rlc.rgb * rVis * rAtten;
                    }
                }
            }
        }
        float rtMaxCFb = max(neeAccum.r, max(neeAccum.g, neeAccum.b));
        float rtMinCFb = min(neeAccum.r, min(neeAccum.g, neeAccum.b));
        float rtNeutralFb = clamp(rtMinCFb / max(rtMaxCFb, 1e-4f), 0.0f, 1.0f);
        float rtShoulderFb = lerp(0.16f, 0.28f, smoothstep(0.28f, 0.72f, rtNeutralFb));
        float3 neeScaledFb = neeAccum * lerp(1.00f, 0.84f, smoothstep(0.28f, 0.68f, rtNeutralFb));
        neeAccum = neeScaledFb / (1.0f + luminance(max(neeScaledFb, float3(0.0f))) * rtShoulderFb);
        neeAccum *= lerp(float3(1.0f, 1.0f, 1.0f), float3(1.07f, 0.92f, 0.74f), smoothstep(0.50f, 0.85f, rtNeutralFb));
        float ceilFactorRtFb = smoothstep(-0.15f, -0.75f, nrm.y);
        if (ceilFactorRtFb > 0.001f) {
            float rtLumaCeilFb = luminance(neeAccum);
            float ceilBrightRtFb = ceilFactorRtFb * smoothstep(0.42f, 0.78f, rtNeutralFb) * smoothstep(0.28f, 0.95f, rtLumaCeilFb);
            neeAccum *= lerp(1.0f, 0.36f, ceilBrightRtFb);
        }
        giAccum = skyAmb * clamp(0.62f - (enableGiAo ? hemiOcc : 0.15f), 0.03f, 0.62f) + neeAccum;
    }

    outGiShadow.write(float4(max(giAccum, float3(0.0f)), clamp(shadowVis, 0.0f, 1.0f)), tid.xy);
    outReflection.write(max(reflOut, float4(0.0f)), tid.xy);
    outSunVis.write(float4(max(sunVisRgb, float3(0.0f)), isWater ? 1.0f : 0.0f), tid.xy);
    outGbuf.write(isSky ? half4(0.0h, 0.0h, 1.0h, 0.0h) : half4(half(viewZ), half3(nrm)), tid.xy);
}
