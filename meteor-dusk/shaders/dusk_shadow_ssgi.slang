// Meteor Dusk Pass 1 — Stylized Ultra-Fast Raster Lighting (Hardware CSM + L2 Heightmap Sky + 5-Tap Guarded Radial Lights + 2-Tap Depth AO, Zero Software Raytracing)
module meteor_dusk_shadow_ssgi;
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
DepthTexture2D<float> shadowMapTex;

float duskCascadeHalfM(StructuredBuffer<float4> sMats, int ci) {
    return (ci == 0)
        ? max(metality_shadow_cascade_half_extent(sMats, 0), 12.0f)
        : max(metality_shadow_cascade_half_extent(sMats, 1), 48.0f);
}

float3 evalCascadeSamplePos(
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
    float3 p;
    float halfM = duskCascadeHalfM(sMats, ci);
    float texelWorld = (2.0f * halfM) * max(metality_shadow_inv_resolution(sMats), 1.0f / 2048.0f);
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

float evalCascadeCoverageWeight(StructuredBuffer<float4> sMats, int ci, float3 sampleRelPos, float innerNdc, float outerNdc) {
    float4 proj = metality_shadow_project_cascade(sMats, ci, sampleRelPos);
    float maxNdc = max(abs(proj.x), abs(proj.y));
    float zRef = proj.z;
    return (1.0f - smoothstep(innerNdc, outerNdc, maxNdc))
         * smoothstep(0.006f, 0.040f, zRef) * (1.0f - smoothstep(0.960f, 0.994f, zRef));
}

float sampleCascadePcssFast(
    MetalityFrame f,
    DepthTexture2D<float> shadowAtlas,
    StructuredBuffer<float4> sMats,
    int ci,
    float3 sampleRelPos,
    float3 surfNormal,
    float ndotl,
    int tapCount,
    bool useReceiverPlane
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

    int effTaps = clamp(tapCount, 1, 9);
    if (effTaps == 1) {
        return metality_shadow_cmp_sample(shadowAtlas, float2(uBase + uLoc * uScale, vLoc), saturate(zRef - zEps));
    }

    float rainF = saturate(f.rainStrength);
    float rainF2 = rainF * rainF;
    float halfM = duskCascadeHalfM(sMats, ci);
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
    if (effTaps <= 5) {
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

float evalDuskWallBlkY(StructuredBuffer<uint> vGrid, int gx, int gz, int eyeGy0, int eyeGy1, float yBlend) {
    if (gx < 0 || gx >= 512 || gz < 0 || gz >= 512) return 0.0f;
    float blk0 = 0.0f;
    if (eyeGy0 >= 0 && eyeGy0 < 128) {
        uint mIdx0 = voxelLinearIndex512Common(int3(gx, eyeGy0, gz));
        uint mTag0 = metality_voxel_tag(metality_voxel_read_byte(vGrid, mIdx0));
        if (isOpaqueShadowVoxelCommon(mTag0) && mTag0 != 2u) blk0 = 1.0f;
        else if (mTag0 == 8u) blk0 = 0.55f;
    }
    float blk1 = 0.0f;
    if (eyeGy1 >= 0 && eyeGy1 < 128) {
        uint mIdx1 = voxelLinearIndex512Common(int3(gx, eyeGy1, gz));
        uint mTag1 = metality_voxel_tag(metality_voxel_read_byte(vGrid, mIdx1));
        if (isOpaqueShadowVoxelCommon(mTag1) && mTag1 != 2u) blk1 = 1.0f;
        else if (mTag1 == 8u) blk1 = 0.55f;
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

// Smooth L2-Cached Heightmap Sky Openness:
// Outdoors = O(1) fast path; Under roof = Y-blended 8-direction multi-radius probe blended by softRoof.
float evalDuskFastSkyOpen(StructuredBuffer<uint> vGrid, int3 vOrg, float3 worldPos, float3 surfNormal) {
    int gx0 = int(floor(worldPos.x)) - vOrg.x;
    int gz0 = int(floor(worldPos.z)) - vOrg.z;
    if (gx0 < 0 || gx0 >= 512 || gz0 < 0 || gz0 >= 512) {
        return 1.0f;
    }
    float softRoof = evalDuskSoftRoofGuarded(vGrid, vOrg, worldPos);
    int2 cTop = sampleTopSolidAndOpaqueWorldY(vGrid, gx0, gz0);
    float solidRoofThresh = (surfNormal.y < -0.5f) ? (worldPos.y - 0.15f) : (worldPos.y + 0.65f);
    if (softRoof >= 0.995f) {
        bool underCanopy = (cTop.y > -9000) && (float(cTop.y) > solidRoofThresh);
        return underCanopy ? 0.72f : 1.0f;
    }

    float yProbeF = (surfNormal.y < -0.5f) ? (worldPos.y - 0.35f) : (worldPos.y + 0.35f);
    float colOpenThresh = (surfNormal.y < -0.5f) ? (worldPos.y + 0.25f) : (worldPos.y + 1.35f);
    int eyeGy0 = int(floor(yProbeF)) - vOrg.y;
    int eyeGy1 = eyeGy0 + 1;
    float yBlend = yProbeF - floor(yProbeF);
    float2 fCell = worldPos.xz - floor(worldPos.xz);
    float openScore = 0.0f;
    const int2 kDirs8[8] = {
        int2( 1,  0), int2(-1,  0), int2( 0,  1), int2( 0, -1),
        int2( 1,  1), int2(-1,  1), int2( 1, -1), int2(-1, -1)
    };
    float cardBlk1[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
    for (int i = 0; i < 8; ++i) {
        int dx = kDirs8[i].x;
        int dz = kDirs8[i].y;
        uint openMask = 0u;
        for (int st = 1; st <= 5; ++st) {
            int gxs = gx0 + dx * st;
            int gzs = gz0 + dz * st;
            if (gxs < 0 || gxs >= 512 || gzs < 0 || gzs >= 512) break;
            int fTop = sampleTopSolidWorldY(vGrid, gxs, gzs);
            if (fTop <= -9000 || float(fTop) <= colOpenThresh) {
                openMask |= (1u << uint(st - 1));
            }
        }
        if (openMask == 0u) {
            continue;
        }
        float dirOpen = 0.0f;
        float ux = (dx > 0) ? fCell.x : ((dx < 0) ? (1.0f - fCell.x) : 0.0f);
        float uz = (dz > 0) ? fCell.y : ((dz < 0) ? (1.0f - fCell.y) : 0.0f);
        float uDir = (dx != 0 && dz != 0) ? (0.5f * (ux + uz)) : (ux + uz);
        for (int st = 1; st <= 5; ++st) {
            if ((openMask >> uint(st - 1)) == 0u) break;
            int gxs = gx0 + dx * st;
            int gzs = gz0 + dz * st;
            if (gxs < 0 || gxs >= 512 || gzs < 0 || gzs >= 512) break;
            float blk = evalDuskWallBlkY(vGrid, gxs, gzs, eyeGy0, eyeGy1, yBlend);
            if (i < 4 && st == 1) {
                cardBlk1[i] = blk;
            }
            if (dx != 0 && dz != 0) {
                float blkFX = (st == 1 && cardBlk1[(dx > 0) ? 0 : 1] >= 0.0f)
                    ? cardBlk1[(dx > 0) ? 0 : 1]
                    : evalDuskWallBlkY(vGrid, gxs, gzs - dz, eyeGy0, eyeGy1, yBlend);
                float blkFZ = (st == 1 && cardBlk1[(dz > 0) ? 2 : 3] >= 0.0f)
                    ? cardBlk1[(dz > 0) ? 2 : 3]
                    : evalDuskWallBlkY(vGrid, gxs - dx, gzs, eyeGy0, eyeGy1, yBlend);
                blk = max(blk, min(blkFX, blkFZ));
            }
            if (blk >= 0.75f) {
                break;
            }
            if ((openMask & (1u << uint(st - 1))) != 0u) {
                float stepW = (st == 5) ? (0.20f * uDir) : 0.20f;
                dirOpen += stepW * (1.0f - blk);
            }
        }
        openScore += dirOpen * 0.125f;
    }
    float frontSky = 0.0f;
    if (abs(surfNormal.y) < 0.45f) {
        int ndx = (abs(surfNormal.x) >= abs(surfNormal.z)) ? ((surfNormal.x >= 0.0f) ? 1 : -1) : 0;
        int ndz = (abs(surfNormal.z) >  abs(surfNormal.x)) ? ((surfNormal.z >= 0.0f) ? 1 : -1) : 0;
        for (int fst = 1; fst <= 6; ++fst) {
            int fgx = gx0 + ndx * fst;
            int fgz = gz0 + ndz * fst;
            if (fgx < 0 || fgx >= 512 || fgz < 0 || fgz >= 512) break;
            float fBlk = evalDuskWallBlkY(vGrid, fgx, fgz, eyeGy0, eyeGy1, yBlend);
            if (fBlk >= 0.45f) break;
            int fTop = sampleTopSolidWorldY(vGrid, fgx, fgz);
            if (fTop <= -9000 || float(fTop) <= colOpenThresh) {
                frontSky = saturate(1.0f - float(fst - 1) * 0.12f);
                break;
            }
        }
    }
    if (openScore <= 0.01f && softRoof <= 0.005f && frontSky <= 0.01f) {
        return 0.0f;
    }
    float porchOpen = max(clamp(openScore * 0.80f, 0.0f, 0.80f), frontSky * 0.62f);
    return lerp(porchOpen, 1.0f, softRoof);
}

// 4-tap lightweight heightmap shadow beyond CSM (0 voxel DDA loops)
float evalDuskFarHorizonShadow(StructuredBuffer<uint> vGrid, int3 vOrg, float3 worldPos, float3 sunDir) {
    if (sunDir.y <= 0.005f) return 0.0f;
    const float kDists[4] = { 14.0f, 34.0f, 68.0f, 115.0f };
    float occ = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float t = kDists[i];
        float3 p = worldPos + sunDir * t;
        int gx = int(floor(p.x)) - vOrg.x;
        int gz = int(floor(p.z)) - vOrg.z;
        if (gx < 0 || gx >= 512 || gz < 0 || gz >= 512) break;
        int topY = sampleTopOpaqueWorldY(vGrid, gx, gz);
        if (topY > -9000) {
            occ = max(occ, smoothstep(0.25f, 0.90f + t * 0.045f, float(topY) - p.y));
        }
    }
    return 1.0f - saturate(occ);
}

// 3D voxel cavity & ceiling-coffer AO (8 L1-cached byte reads, zero loops)
bool isDuskCavitySolidCell(StructuredBuffer<uint> vGrid, int3 vc) {
    if (!inVoxelBounds512Common(vc)) return false;
    uint idx = voxelLinearIndex512Common(vc);
    uint tag = metality_voxel_tag(metality_voxel_read_byte(vGrid, idx));
    return isOpaqueShadowVoxelCommon(tag) && (tag != 2u) && (tag != 14u);
}

float isDuskCavitySolid(StructuredBuffer<uint> vGrid, int3 vOrg, float3 pW) {
    return isDuskCavitySolidCell(vGrid, int3(floor(pW)) - vOrg) ? 1.0f : 0.0f;
}

float2 evalDuskVoxelCavityAo(StructuredBuffer<uint> vGrid, int3 vOrg, float3 worldPos, float3 surfNormal) {
    float3 domN = snapCardinalAxis(surfNormal);
    float3 t1 = (abs(domN.y) > 0.5f) ? float3(1.0f, 0.0f, 0.0f) : ((abs(domN.x) > 0.5f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f));
    float3 t2 = (abs(domN.y) > 0.5f) ? float3(0.0f, 0.0f, 1.0f) : ((abs(domN.x) > 0.5f) ? float3(0.0f, 0.0f, 1.0f) : float3(0.0f, 1.0f, 0.0f));

    float3 pNear = worldPos + domN * 0.45f;
    float u1 = frac(dot(worldPos, t1));
    float u2 = frac(dot(worldPos, t2));

    float w1Pos = smoothstep(0.04f, 0.96f, u1);
    float w1Neg = smoothstep(0.04f, 0.96f, 1.0f - u1);
    float w2Pos = smoothstep(0.04f, 0.96f, u2);
    float w2Neg = smoothstep(0.04f, 0.96f, 1.0f - u2);

    float nP1 = isDuskCavitySolid(vGrid, vOrg, pNear + t1 * 0.95f);
    float nM1 = isDuskCavitySolid(vGrid, vOrg, pNear - t1 * 0.95f);
    float nP2 = isDuskCavitySolid(vGrid, vOrg, pNear + t2 * 0.95f);
    float nM2 = isDuskCavitySolid(vGrid, vOrg, pNear - t2 * 0.95f);
    float nearOcc = nP1 * w1Pos + nM1 * w1Neg + nP2 * w2Pos + nM2 * w2Neg;

    float wideCofferOcc = 0.0f;
    float wP1 = 0.0f, wM1 = 0.0f, wP2 = 0.0f, wM2 = 0.0f;
    if (domN.y < -0.5f) {
        wP1 = isDuskCavitySolid(vGrid, vOrg, pNear + t1 * 1.75f);
        wM1 = isDuskCavitySolid(vGrid, vOrg, pNear - t1 * 1.75f);
        wP2 = isDuskCavitySolid(vGrid, vOrg, pNear + t2 * 1.75f);
        wM2 = isDuskCavitySolid(vGrid, vOrg, pNear - t2 * 1.75f);
        wideCofferOcc = (wP1 + wM1 + wP2 + wM2) * 0.24f;
    }

    float sideCountWide = (domN.y < -0.5f) ? (max(nP1, wP1) + max(nM1, wM1) + max(nP2, wP2) + max(nM2, wM2)) : nearOcc;
    float cofferEnclosure = (domN.y < -0.5f) ? saturate((sideCountWide - 1.25f) * 0.55f) : 0.0f;
    float voxelAo = clamp(1.0f - nearOcc * 0.24f - wideCofferOcc * 0.30f, 0.54f, 1.0f);
    return float2(voxelAo, cofferEnclosure);
}

// Sealed non-emissive solid dividing wall / wide ceiling-slab barrier isolation (continuous stride, ignores emissive walls & railings)
bool isDuskBarrierWallCell(StructuredBuffer<uint> vGrid, int3 vc) {
    if (!inVoxelBounds512Common(vc)) return false;
    uint idx = voxelLinearIndex512Common(vc);
    uint tag = metality_voxel_tag(metality_voxel_read_byte(vGrid, idx));
    return (tag == 1u) || (tag == 12u);
}

float evalDuskSealedBarrierVis(StructuredBuffer<uint> vGrid, int3 vOrg, float3 startW, float3 lightW, float dDist, float absDy) {
    float segLen = dDist - 0.90f;
    if (segLen <= 0.75f) return 1.0f;
    float3 dir = (lightW - startW) / max(dDist, 1e-4f);
    int stepCount = clamp(int(ceil((segLen - 0.75f) / 1.05f)) + 1, 1, 6);
    float stepDt = (stepCount > 1) ? ((segLen - 0.75f) / float(stepCount - 1)) : 0.0f;
    for (int i = 0; i < 6; ++i) {
        if (i >= stepCount) break;
        float3 pW = startW + dir * (0.75f + float(i) * stepDt);
        int3 c = int3(floor(pW)) - vOrg;
        if (!isDuskBarrierWallCell(vGrid, c)) continue;
        bool vert2 = isDuskBarrierWallCell(vGrid, c + int3(0, 1, 0));
        if (!vert2 && absDy <= 1.05f) continue;
        bool wideX = isDuskBarrierWallCell(vGrid, c + int3(1, 0, 0)) && isDuskBarrierWallCell(vGrid, c + int3(-1, 0, 0));
        if (vert2 && wideX) return 0.04f;
        bool wideZ = isDuskBarrierWallCell(vGrid, c + int3(0, 0, 1)) && isDuskBarrierWallCell(vGrid, c + int3(0, 0, -1));
        if ((vert2 && wideZ) || (absDy > 1.05f && wideX && wideZ)) return 0.04f;
    }
    return 1.0f;
}

struct DuskShadowSsgiOut {
    float4 col0 : SV_Target0;
    float4 col1 : SV_Target1;
};

[shader("fragment")]
DuskShadowSsgiOut fsDuskShadowSsgi(float4 pixelPos : SV_Position) {
    DuskShadowSsgiOut outVal;
    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    MeteorDepthSample ds = loadDepthAtUv(sceneDepthTex, uv);
    bool isSky = isSkyDepth(ds.depth);
    float3 rayDir = reconstructSkyWorldDir(uFrame, ds.centerUv);
    float3 camPos = uFrame.camWorldPos.xyz;
    int3 vOrg = uFrame.voxelOrigin.xyz;
    float3 viewPos = isSky ? float3(0.0f, 0.0f, 0.0f) : reconstructViewPos(uFrame, ds.centerUv, ds.depth);
    float3 relPos = isSky ? (rayDir * 280.0f) : mul(uFrame.invViewRot, float4(viewPos, 0.0f)).xyz;
    float3 worldPos = camPos + relPos;
    float terrainT = isSky ? 1e6f : length(viewPos);
    bool canSampleVoxels = (uFrame.voxelOrigin.w & 1) != 0;
    bool has3dWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & 2) != 0);
    bool hasWaterVoxels = (uFrame.dimensionId != -1) && canSampleVoxels && ((uFrame.voxelOrigin.w & (2 | 8)) != 0);

    bool hitW = false;
    if (hasWaterVoxels && meteorFeatureWater(uFrame)) {
        if (uFrame.submergedMode == 1) {
            hitW = (rayDir.y > 0.005f);
        } else {
            float seaSurfaceY = uFrame.seaLevel - 0.111111f;
            int seaBlockY = int(floor(uFrame.seaLevel)) - 1;
            if (uFrame.dimensionId == 0 && camPos.y > seaSurfaceY + 0.01f && rayDir.y < -0.0005f) {
                float tSea = (seaSurfaceY - camPos.y) / rayDir.y;
                if (tSea > 0.04f && tSea < terrainT - 0.004f) {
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
                            if (tagAbove != 3u) hitW = true;
                        }
                    } else if (isFarOrHighSeaWaterAt(voxelGrid, vOrg, seaHitProbe, seaBlockY)) {
                        hitW = true;
                    }
                }
            }
            if (!hitW && has3dWaterVoxels && rayOverlapsWaterYBounds(uFrame, camPos.y, isSky ? (camPos.y + rayDir.y * 160.0f) : worldPos.y, rayDir, isSky)) {
                WaterDdaHit wh = traceWaterMacroDda(voxelGrid, vOrg, camPos, rayDir, 0.04f, isSky ? 160.0f : min(terrainT, 160.0f), uFrame.voxelOrigin.w);
                if (wh.hit) hitW = true;
            }
            if (!hitW && !isSky && uFrame.dimensionId == 0 && rayDir.y < -0.0005f) {
                int twY = sampleTopWaterWorldY(voxelGrid, vOrg, int2(floor(worldPos.xz)));
                if (twY > -9000 && float(twY) + 0.888f > worldPos.y + 0.05f && camPos.y > float(twY) + 0.90f) {
                    hitW = true;
                }
            }
        }
    }

    if (isSky) {
        outVal.col0 = float4(0.0f, 0.0f, 0.0f, -2.0f);
        outVal.col1 = float4(hitW ? -0.001f : 0.0f, 0.0f, 1.0f, 0.0f);
        return outVal;
    }

    float dist = terrainT;
    float3 viewDir = (dist > 1e-4f) ? (-relPos / dist) : float3(0.0f, 0.0f, 1.0f);
    float3 surfNormal = reconstructFastNormal(uFrame, ds.centerUv, relPos, sceneDepthTex);

    uint activeTag = 0u;
    uint activeSub = 0u;
    uint emitLvl = 0u;
    if (canSampleVoxels) {
        MeteorSurfaceVoxel sv = sampleMeteorSurfaceVoxel(voxelGrid, vOrg, worldPos, rayDir, surfNormal);
        activeTag = sv.activeTag;
        activeSub = sv.activeSub;
        emitLvl = sv.emitLvl;
    }
    bool isPassThroughVeg = (activeTag == 14u && activeSub == 15u) ||
        (activeTag == 0u && abs(surfNormal.y) < 0.28f && abs(surfNormal.x) > 0.42f && abs(surfNormal.z) > 0.42f);
    float3 originNrm = isPassThroughVeg ? normalize(surfNormal * 0.35f + float3(0.0f, 0.94f, 0.0f)) : surfNormal;
    bool isEmissiveBlock = (activeTag == 4u || activeTag == 5u || activeTag == 6u || activeTag == 7u ||
                            activeTag == 9u || activeTag == 10u || activeTag == 11u || activeTag == 13u ||
                            (emitLvl >= 12u && activeTag != 3u && activeTag != 8u && activeTag != 12u && activeTag < 14u));

    float3 sunDir = normalize(uFrame.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 keyDir = sunDir;
    if (sunDir.y < -0.05f && uFrame.dimensionId == 0) {
        keyDir = normalize(uFrame.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    } else if (uFrame.dimensionId == 1) {
        keyDir = getMeteorBlackHoleDir();
    }
    float3 shadowKeyDir = (uFrame.dimensionId == 0) ? normalize(float3(keyDir.x, max(keyDir.y, 0.10f), keyDir.z)) : keyDir;

    bool enableShadows = meteorFeatureShadows(uFrame);
    bool enableGiAo = meteorFeatureGiAo(uFrame);
    uint tier = meteorShadowTier(uFrame);
    MeteorEnvFactors env = analyzeMeteorEnv(uFrame);

    float skyOpen = (uFrame.dimensionId == 0 && canSampleVoxels)
        ? evalDuskFastSkyOpen(voxelGrid, vOrg, worldPos + originNrm * 0.06f, originNrm)
        : ((uFrame.dimensionId == -1) ? 0.0f : 1.0f);

    // -------------------------------------------------------------------------
    // 1. Hardware 2-Cascade CSM Sun/Moon Shadow + L2 Far Heightmap Fallback (ZERO Voxel Sun DDA)
    // -------------------------------------------------------------------------
    float sunVis = (uFrame.dimensionId == -1) ? 0.0f : 1.0f;
    float ndotlKey = max(dot(surfNormal, keyDir), 0.0f);
    bool allowSunDirect = (ndotlKey > 0.002f) || isEmissiveBlock || (activeTag == 2u) || (activeTag == 8u) || (activeTag == 3u) || isPassThroughVeg;
    bool overworldSunOrMoonAbove = (uFrame.dimensionId != 0) || (sunDir.y >= -0.05f) || (normalize(uFrame.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f)).y > 0.01f);

    if (uFrame.dimensionId != -1) {
        uint cascadeCnt = metality_shadow_cascade_count(shadowMatrices);
        if (!enableShadows || cascadeCnt == 0u) {
            sunVis = allowSunDirect ? (smoothstep(0.0f, 0.25f, keyDir.y) * smoothstep(-0.10f, 0.35f, originNrm.y) * 0.85f) : 0.0f;
            if (isEmissiveBlock) sunVis = max(sunVis, 0.92f);
        } else if (!allowSunDirect || !overworldSunOrMoonAbove) {
            sunVis = isEmissiveBlock ? 0.92f : 0.0f;
        } else {
            bool hasC1 = (cascadeCnt > 1u) && (metality_shadow_cascade_half_extent(shadowMatrices, 1) > 1.0f);
            bool backlitLeaf = (activeTag == 2u && ndotlKey <= 0.02f && keyDir.y > 0.02f);
            bool isSubBlockTop = (activeTag >= 14u && activeSub != 15u && surfNormal.y > 0.7f);
            bool useReceiverPlane = (!isPassThroughVeg && !backlitLeaf);

            float3 posC0 = evalCascadeSamplePos(shadowMatrices, 0, relPos, surfNormal, shadowKeyDir, ndotlKey, isPassThroughVeg, backlitLeaf, isSubBlockTop);
            float w0 = evalCascadeCoverageWeight(shadowMatrices, 0, posC0, 0.68f, 0.94f);

            float3 posC1 = posC0;
            float w1 = 0.0f;
            if (hasC1 && w0 < 0.99f) {
                posC1 = evalCascadeSamplePos(shadowMatrices, 1, relPos, surfNormal, shadowKeyDir, ndotlKey, isPassThroughVeg, backlitLeaf, isSubBlockTop);
                w1 = evalCascadeCoverageWeight(shadowMatrices, 1, posC1, 0.78f, 0.96f);
            }

            float cascadeVis = 1.0f;
            if (w0 < 0.99f && w1 < 0.99f && uFrame.dimensionId == 0 && canSampleVoxels) {
                cascadeVis = evalDuskFarHorizonShadow(voxelGrid, vOrg, worldPos + originNrm * 0.06f, shadowKeyDir);
            }

            int c0Taps = 5;
            int c1Taps = (tier >= 1u) ? 5 : 1;
            if (w1 > 0.005f && w0 < 0.99f) {
                float v1 = sampleCascadePcssFast(uFrame, shadowMapTex, shadowMatrices, 1, posC1, surfNormal, ndotlKey, c1Taps, useReceiverPlane);
                cascadeVis = lerp(cascadeVis, v1, w1);
            }
            if (w0 > 0.005f) {
                float v0 = sampleCascadePcssFast(uFrame, shadowMapTex, shadowMatrices, 0, posC0, surfNormal, ndotlKey, c0Taps, useReceiverPlane);
                cascadeVis = lerp(cascadeVis, v0, w0);
            }
            sunVis = cascadeVis;

            if (sunVis > 0.005f && uFrame.dimensionId == 0 && canSampleVoxels && !isEmissiveBlock && shadowKeyDir.y > 0.02f) {
                float3 roofProbeW = worldPos + originNrm * 0.06f;
                if (isColumnSkyBlockedFast(voxelGrid, vOrg, roofProbeW)) {
                    int rTopY = sampleTopSolidWorldY(voxelGrid, int(floor(roofProbeW.x)) - vOrg.x, int(floor(roofProbeW.z)) - vOrg.z);
                    bool deepSealedCave = (skyOpen <= 0.01f) && (rTopY > -9000) && (float(rTopY) - roofProbeW.y > 4.5f);
                    if (deepSealedCave || (max(w0, w1) <= 0.25f && isSunRayBlockedByHeightmapRoof(voxelGrid, vOrg, roofProbeW, shadowKeyDir))) {
                        sunVis = 0.0f;
                    }
                }
            }
            if (backlitLeaf) sunVis *= 0.55f;
            if (isEmissiveBlock) sunVis = max(sunVis, 0.92f);
        }
    }

    // -------------------------------------------------------------------------
    // 2. 8-Tap 2-Ring Depth-Only Horizon Contact AO + 3D Voxel Cavity AO
    // -------------------------------------------------------------------------
    float gtaoVis = 1.0f;
    if (enableGiAo && dist < 16.0f) {
        float3 centerViewPosAo = viewPos;
        float centerViewZAo = max(-viewPos.z, 0.01f);
        float3 viewNormalAo = mul(uFrame.viewRot, float4(surfNormal, 0.0f)).xyz;
        float baseRad = clamp(0.36f / max(dist, 1.4f), 0.009f, 0.052f);
        float2 screenRadius = float2(baseRad, baseRad * (float(uFrame.width) / max(float(uFrame.height), 1.0f)));
        uint2 qPx = uint2(max(floor(pixelPos.xy), float2(0.0f, 0.0f)));
        float bayer2 = (float((((qPx.x ^ qPx.y) & 1u) << 1u) | (qPx.y & 1u)) + 0.5f) * 0.25f;
        float ang = bayer2 * (METEOR_PI * 0.5f);
        float cs = cos(ang);
        float sn = sin(ang);
        float2 ax0 = float2(cs, sn);
        float2 ax1 = float2(-sn, cs);
        float aoOcc = 0.0f;
        float2 dir0 = ax0 * (screenRadius * 0.58f);
        float2 dir1 = ax1 * screenRadius;
        for (int ax = 0; ax < 2; ++ax) {
            float2 dAx = (ax == 0) ? dir0 : dir1;
            for (int s = -1; s <= 1; s += 2) {
                float2 suv = uv + dAx * float(s);
                if (suv.x < 0.002f || suv.x > 0.998f || suv.y < 0.002f || suv.y > 0.998f) continue;
                MeteorDepthSample ns = loadDepthAtUv(sceneDepthTex, suv);
                if (!isSkyDepth(ns.depth)) {
                    float3 sView = reconstructViewPos(uFrame, ns.centerUv, ns.depth);
                    float3 diffV = sView - centerViewPosAo;
                    float d2 = dot(diffV, diffV);
                    if (d2 > 0.002f && d2 < 14.0f) {
                        float dLen = sqrt(d2);
                        float cosUp = dot(viewNormalAo, diffV / dLen);
                        float viewDepthJump = abs((-sView.z) - centerViewZAo);
                        float cutoutGuard = lerp(1.0f, 0.15f, smoothstep(max(0.55f, dist * 0.09f), max(1.10f, dist * 0.18f), viewDepthJump));
                        aoOcc += saturate(cosUp - 0.12f) * clamp(1.0f - dLen / 3.6f, 0.0f, 1.0f) * cutoutGuard;
                    }
                }
            }
        }
        aoOcc *= 0.50f;
        if (activeTag == 8u || isPassThroughVeg) aoOcc *= 0.25f;
        else if (activeTag == 2u) aoOcc *= 0.35f;
        float aoIndoorWInit = smoothstep(0.04f, 0.26f, skyOpen);
        float gtaoMin = lerp(0.62f, 0.88f, aoIndoorWInit);
        float gtaoScale = lerp(0.40f, 0.18f, aoIndoorWInit);
        float aoFade = (1.0f - smoothstep(11.0f, 16.0f, dist)) * lerp(1.0f, 0.78f, env.nightFactor);
        gtaoVis = lerp(1.0f, clamp(1.0f - aoOcc * gtaoScale * clamp(uFrame.lightingParams.y, 0.5f, 2.0f), gtaoMin, 1.0f), aoFade);
    }
    float aoIndoorW = smoothstep(0.04f, 0.26f, skyOpen);
    float2 vCav = (enableGiAo && canSampleVoxels && aoIndoorW < 0.80f && dist < 18.0f && activeTag != 8u && activeTag != 2u && !isPassThroughVeg)
        ? evalDuskVoxelCavityAo(voxelGrid, vOrg, worldPos, surfNormal)
        : float2(1.0f, 0.0f);
    float voxelAo = lerp(vCav.x, 1.0f, aoIndoorW * 0.72f);
    float cofferEnc = vCav.y * (1.0f - aoIndoorW * 0.85f);
    float aoMinPair = min(gtaoVis, voxelAo);
    float aoMaxPair = max(gtaoVis, voxelAo);
    float totalAo = clamp(aoMinPair * lerp(1.0f, aoMaxPair, 0.45f), lerp(0.56f, 0.84f, aoIndoorW), 1.0f);

    // -------------------------------------------------------------------------
    // 3. Focused Complementary-Style Radial Point Lights + Sealed-Barrier Isolation
    // -------------------------------------------------------------------------
    uint lightCount = metality_light_total_count(emissiveLights);
    float centerViewZ = max(-viewPos.z, 0.01f);
    MetalityLightCluster tileCluster = metality_light_cluster_query(tileLightGrid, lightCount, uv, centerViewZ, 63u);
    uint scanCap = tileCluster.count;
    bool allowWrapBehind = isPassThroughVeg || activeTag == 2u || activeTag == 8u || activeTag == 3u;

    float3 pointLightAccum = float3(0.0f, 0.0f, 0.0f);
    uint sealedChecks = 0u;
    for (uint ti = 0u; ti < scanCap; ++ti) {
        uint li = metality_light_cluster_index(tileLightGrid, tileCluster, ti);
        if (li >= lightCount) continue;
        float4 lp = metality_light_pos_power(emissiveLights, li);
        float3 toL = lp.xyz - relPos;
        float dist2 = dot(toL, toL);
        float roughMaxR = clamp(sqrt(max(lp.w, 0.5f)) * 2.42f + 1.9f, 7.2f, 16.8f);
        if (dist2 >= roughMaxR * roughMaxR || dist2 < 0.005f) continue;
        float ndRaw = dot(surfNormal, toL);
        if (!isEmissiveBlock && !allowWrapBehind && ndRaw < 0.0f && ndRaw * ndRaw > 0.0004f * dist2) continue;

        float4 lc = metality_light_color_radius(emissiveLights, li);
        float lcMax = max(lc.r, max(lc.g, lc.b));
        float lcMin = min(lc.r, min(lc.g, lc.b));
        float isNeutralLamp = smoothstep(0.54f, 0.74f, lcMin / max(lcMax, 1e-4f));
        float duskMaxR = roughMaxR * lerp(1.0f, 0.75f, isNeutralLamp);
        if (dist2 >= duskMaxR * duskMaxR) continue;

        float dDist = sqrt(dist2);
        float ndL = ndRaw / dDist;
        if (!isEmissiveBlock && !allowWrapBehind && ndL <= -0.02f) continue;

        float lightRad = clamp(lc.w, 0.18f, 1.60f);
        float uR = saturate(dDist / duskMaxR);
        float winDusk = 1.0f - uR * uR;
        winDusk *= winDusk;
        float frontFade = (isEmissiveBlock || allowWrapBehind) ? 1.0f : smoothstep(-0.02f, 0.055f, ndL);
        float wrapFloor = lerp(0.45f, 0.18f, isNeutralLamp);
        float radialWrap = lerp(wrapFloor, 1.0f, smoothstep(0.0f, 0.72f, ndL)) * frontFade;
        if (allowWrapBehind) {
            radialWrap = max(radialWrap, 0.55f);
        }
        float atten = (lp.w * 1.06f / (dist2 * 1.08f + 0.82f + lightRad * 0.32f)) * radialWrap * winDusk;
        if (canSampleVoxels && sealedChecks < 6u && dDist > 1.55f && dDist < 9.5f && atten > 0.035f && !isEmissiveBlock) {
            atten *= evalDuskSealedBarrierVis(voxelGrid, vOrg, worldPos + originNrm * 0.50f, camPos + lp.xyz, dDist, abs(toL.y));
            ++sealedChecks;
        }
        if (atten > 0.0003f) {
            pointLightAccum += lc.rgb * atten;
        }
    }

    float rawMaxC = max(pointLightAccum.r, max(pointLightAccum.g, pointLightAccum.b));
    float rawMinC = min(pointLightAccum.r, min(pointLightAccum.g, pointLightAccum.b));
    float rawNeutral = clamp(rawMinC / max(rawMaxC, 1e-4f), 0.0f, 1.0f);
    float ptShoulder = lerp(0.30f, 0.56f, smoothstep(0.28f, 0.72f, rawNeutral));
    float3 pointLightTotal = pointLightAccum / (float3(1.0f) + max(pointLightAccum, float3(0.0f)) * ptShoulder);
    float ptPeak = max(pointLightTotal.r, max(pointLightTotal.g, pointLightTotal.b));
    float ptHotDesat = smoothstep(0.70f, 2.40f, ptPeak) * 0.22f * (1.0f - rawNeutral);
    pointLightTotal = lerp(pointLightTotal, float3(luminance(pointLightTotal)), ptHotDesat);
    float neutralLampW = smoothstep(0.52f, 0.82f, rawNeutral);
    pointLightTotal *= lerp(float3(1.0f, 1.0f, 1.0f), float3(1.06f, 0.97f, 0.86f), neutralLampW);

    // -------------------------------------------------------------------------
    // 4. Architectural Face Shading + Comfortable Daytime Fill + Warm Indoor Mood
    // -------------------------------------------------------------------------
    float3 directCol = evalMeteorDirectLight(uFrame, env);
    float3 skyNrm = (activeTag == 2u || isPassThroughVeg)
        ? normalize(surfNormal * 0.55f + float3(0.0f, 0.84f, 0.0f))
        : surfNormal;
    float hemiSky = clamp(skyNrm.y * 0.30f + 0.70f, 0.34f, 1.0f);
    if (activeTag == 2u || isPassThroughVeg) hemiSky = max(hemiSky, 0.62f);

    float sideAxisShade = lerp(0.84f, 0.93f, abs(surfNormal.z));
    float faceShadeAmb = lerp(sideAxisShade, (surfNormal.y >= 0.0f) ? 1.0f : 0.68f, smoothstep(0.35f, 0.85f, abs(surfNormal.y)));
    float faceShadePt = lerp(lerp(0.84f, 0.93f, abs(surfNormal.z)), (surfNormal.y >= 0.0f) ? 1.0f : 0.86f, smoothstep(0.35f, 0.85f, abs(surfNormal.y)));
    faceShadePt = lerp(1.0f, faceShadePt, smoothstep(0.18f, 0.42f, rawNeutral));

    float3 indirectGi = float3(0.0f, 0.0f, 0.0f);
    if (uFrame.dimensionId == 0) {
        float3 skyBaseCol = evalDirectionalSkyIrradiance(skyNrm, uFrame, env);
        float skyCurve = pow(max(clamp(skyOpen, 0.0f, 1.0f), 1e-4f), 0.48f) * smoothstep(0.015f, 0.11f, skyOpen);
        float skyGainDusk = lerp(0.84f, 0.48f, smoothstep(0.38f, 0.90f, skyOpen));
        float3 indoorSkyTint = lerp(float3(0.95f, 0.95f, 0.98f), float3(0.98f, 0.99f, 1.01f), smoothstep(0.15f, 0.55f, skyOpen));
        float sunBounceStrength = skyCurve * (1.0f - env.nightFactor * 0.88f) * (1.0f - env.rainFactor * 0.65f);
        float warmBoost = 1.0f + env.goldenFactor * 0.45f + env.sunsetFactor * 0.70f;
        float3 warmBounce = directCol * float3(0.24f, 0.20f, 0.14f) * (sunBounceStrength * 0.42f * warmBoost * lerp(0.82f, 1.0f, saturate(sunVis)));
        float3 overhangFloor = lerp(float3(0.0055f, 0.0075f, 0.0115f), float3(0.0150f, 0.0160f, 0.0185f), smoothstep(0.01f, 0.12f, skyOpen));
        indirectGi = skyBaseCol * indoorSkyTint * (hemiSky * faceShadeAmb * skyCurve * skyGainDusk) + warmBounce * 0.78f + overhangFloor;
    } else if (uFrame.dimensionId == -1) {
        float3 netherAmb = lerp(float3(0.22f, 0.09f, 0.04f), float3(0.30f, 0.05f, 0.04f), env.netherCrimsonFactor);
        netherAmb = lerp(netherAmb, float3(0.06f, 0.22f, 0.28f), env.netherSoulFactor);
        netherAmb = lerp(netherAmb, float3(0.05f, 0.24f, 0.22f), env.netherWarpedFactor);
        indirectGi = netherAmb * hemiSky;
    } else {
        indirectGi = float3(0.08f, 0.045f, 0.14f) * hemiSky;
    }
    indirectGi *= totalAo;

    float clampedSunVis = clamp(sunVis, 0.0f, 1.0f);
    float ptAoCurve = smoothstep(0.16f, 0.92f, totalAo);
    float ptAo = lerp(lerp(0.62f, 1.0f, ptAoCurve), lerp(0.82f, 1.0f, totalAo), aoIndoorW);
    ptAo *= lerp(1.0f, 0.18f, cofferEnc);
    float ceilFactorPt = smoothstep(-0.15f, -0.75f, surfNormal.y);
    float ptLumaCeil = luminance(pointLightTotal);
    float ceilBrightMask = ceilFactorPt * smoothstep(0.56f, 0.80f, rawNeutral) * smoothstep(0.18f, 0.72f, ptLumaCeil);
    float ceilShadePt = lerp(1.0f, 0.44f, ceilBrightMask);
    float3 totalIndirect = indirectGi + pointLightTotal * (0.90f * ptAo * faceShadePt * ceilShadePt);
    outVal.col0 = float4(max(totalIndirect, float3(0.0f, 0.0f, 0.0f)), clampedSunVis);
    outVal.col1 = float4(hitW ? -centerViewZ : centerViewZ, surfNormal.x, surfNormal.y, surfNormal.z);
    return outVal;
}
