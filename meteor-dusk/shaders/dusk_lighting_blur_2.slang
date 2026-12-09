// Meteor Dusk Pass 2b — Resolution-Adaptive 1D Vertical Edge-Stopping Separable Gaussian (0.5x -> 0.5x)
module meteor_dusk_lighting_blur_2;
import metality;

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> duskLightingStep1;
Texture2D<half4> duskSunStep1;
Texture2D<half4> duskHalfGbuf;

struct DuskLightingBlur2Out {
    float4 col0 : SV_Target0;
    float4 col1 : SV_Target1;
};

[shader("fragment")]
DuskLightingBlur2Out fsDuskLightingBlur2(float4 pixelPos : SV_Position) {
    DuskLightingBlur2Out o;
    int2 rawDim = max(metality_tex_size(duskLightingStep1), int2(1, 1));
    int2 maxPx = rawDim - int2(1, 1);
    int2 rawPx = clamp(int2(pixelPos.xy), int2(0, 0), maxPx);

    half4 centerVal = duskLightingStep1.Load(int3(rawPx, 0));
    half4 centerSun = duskSunStep1.Load(int3(rawPx, 0));
    half waterHint = centerSun.a;
    bool allowWaterHint = ((uFrame.tonemapMode & 0x100u) == 0u) || ((uFrame.tonemapMode & 0x800u) != 0u);
    if (allowWaterHint && (uFrame.voxelOrigin.w & (2 | 8)) != 0 && waterHint < 0.5h) {
        for (int wdy = -3; wdy <= 3; ++wdy) {
            if (wdy == 0) continue;
            int wy = clamp(rawPx.y + wdy, 0, maxPx.y);
            waterHint = max(waterHint, duskSunStep1.Load(int3(rawPx.x, wy, 0)).a);
        }
    }
    half4 centerGb = duskHalfGbuf.Load(int3(rawPx, 0));
    half cZ = centerGb.x;
    if (cZ <= 0.005h || centerVal.a < -0.5h) {
        o.col0 = float4(centerVal);
        o.col1 = float4(max(float3(centerSun.rgb), float3(0.0f)), float(waterHint));
        return o;
    }

    float2 invDim = 1.0f / float2(rawDim);
    float2 cUv = (float2(rawPx) + 0.5f) * invDim;
    float4 vh0 = mul(uFrame.invProj, float4(cUv.x * 2.0f - 1.0f, cUv.y * 2.0f - 1.0f, 0.5f, 1.0f));
    float4 vhY = mul(uFrame.invProj, float4(cUv.x * 2.0f - 1.0f, (cUv.y + invDim.y) * 2.0f - 1.0f, 0.5f, 1.0f));
    float3 rayC = vh0.xyz / max(-vh0.z, 1e-5f);
    float3 rayDy = vhY.xyz / max(-vhY.z, 1e-5f) - rayC;
    float3 cViewPos = rayC * float(cZ);
    float3 cViewN = mul(uFrame.viewRot, float4(float3(centerGb.yzw), 0.0f)).xyz;

    half3 cN = centerGb.yzw;
    float planeTol = max(0.095f + float(cZ) * 0.018f, 0.095f);
    float invPlaneTol2 = 1.0f / (planeTol * planeTol);
    float planeBreak = planeTol * 2.5f;
    half maxDz = half(max(float(cZ) * 0.35f, 1.40f));

    uint bTier = ((uFrame.tonemapMode & 0x100u) != 0u) ? ((uFrame.tonemapMode >> 17u) & 3u) : 2u;
    bool bGiAo = ((uFrame.tonemapMode & 0x100u) == 0u) || ((uFrame.tonemapMode & 0x8000u) != 0u);
    bool fastMedium = (bTier <= 1u && !bGiAo);
    bool hiRes = (rawDim.y > 180);
    int radius = fastMedium ? 3 : (hiRes ? 6 : 4);
    float sigmaGi = fastMedium ? 3.20f : (hiRes ? 5.40f : 2.35f);
    float sigmaSun = fastMedium ? 1.25f : (hiRes ? 1.45f : 1.00f);
    float inv2SigmaGi2 = 0.5f / (sigmaGi * sigmaGi);
    float inv2SigmaSun2 = 0.5f / (sigmaSun * sigmaSun);

    half3 giAccum = centerVal.rgb;
    half giWSum = 1.0h;
    half sunAlphaAccum = centerVal.a;
    half sunAlphaWSum = 1.0h;
    half3 sunAccum = centerSun.rgb;
    half sunWSum = 1.0h;
    float cSunLum = dot(float3(centerSun.rgb), float3(0.2126f, 0.7152f, 0.0722f));
    float cSunAlpha = float(centerVal.a);
    bool needSunAlpha = (uFrame.dimensionId != -1);
    bool needSunRgb = ((uFrame.voxelOrigin.w & 4) != 0) && (uFrame.dimensionId == 0);

    for (int side = 0; side < 2; ++side) {
        int dirY = (side == 0) ? -1 : 1;
        for (int step = 1; step <= 6; ++step) {
            if (step > radius) break;
            int stepPx = (hiRes && step >= 5) ? ((step == 5) ? 6 : 8) : step;
            int offY = dirY * stepPx;
            int ny = rawPx.y + offY;
            if (ny < 0 || ny > maxPx.y) break;
            int2 nPx = int2(rawPx.x, ny);

            half4 sGb = duskHalfGbuf.Load(int3(nPx, 0));
            half sZ = sGb.x;
            if (sZ <= 0.005h) break;
            if (abs(sZ - cZ) > maxDz) break;
            half nDot = saturate(dot(cN, sGb.yzw));
            if (nDot <= 0.84h) break;

            float3 sViewPos = (rayC + rayDy * float(offY)) * float(sZ);
            float planeDist = abs(dot(sViewPos - cViewPos, cViewN));
            if (planeDist > planeBreak) break;

            half4 sVal = duskLightingStep1.Load(int3(nPx, 0));
            if (sVal.a < -0.5h) break;

            half pd2 = half((planeDist * planeDist) * invPlaneTol2);
            half planeW = half(1.0h) / (half(1.0h) + pd2 + half(0.5h) * pd2 * pd2);
            half n2 = nDot * nDot;
            half geomW = planeW * (n2 * n2);

            float fd = float(stepPx);
            half gd2 = half((fd * fd) * inv2SigmaGi2);
            half spGi = half(1.0h) / (half(1.0h) + gd2 + half(0.5h) * gd2 * gd2);
            half wGi = spGi * geomW;
            giAccum += sVal.rgb * wGi;
            giWSum += wGi;

            if (needSunAlpha) {
                half sd2 = half((fd * fd) * inv2SigmaSun2);
                half spSun = half(1.0h) / (half(1.0h) + sd2 + half(0.5h) * sd2 * sd2);
                half ad = half(abs(float(sVal.a) - cSunAlpha) * 2.6f);
                half alphaStop = half(1.0h) / (half(1.0h) + ad + half(0.5h) * ad * ad);
                half waSun = spSun * geomW * alphaStop;
                sunAlphaAccum += sVal.a * waSun;
                sunAlphaWSum += waSun;

                if (needSunRgb) {
                    half3 sSun = duskSunStep1.Load(int3(nPx, 0)).rgb;
                    float sSunLum = dot(float3(sSun), float3(0.2126f, 0.7152f, 0.0722f));
                    half sld = half(abs(sSunLum - cSunLum) * 2.6f);
                    half sunStop = half(1.0h) / (half(1.0h) + sld + half(0.5h) * sld * sld);
                    half wSun = spSun * geomW * sunStop;
                    sunAccum += sSun * wSun;
                    sunWSum += wSun;
                }
            }
        }
    }

    half sunAlphaOut = needSunAlpha ? (sunAlphaAccum / max(sunAlphaWSum, 1e-4h)) : 0.0h;
    o.col0 = float4(float3(giAccum / max(giWSum, 1e-4h)), float(sunAlphaOut));
    o.col1 = float4(needSunRgb ? max(float3(sunAccum / max(sunWSum, 1e-4h)), float3(0.0f)) : float3(float(sunAlphaOut)), float(waterHint));
    return o;
}
