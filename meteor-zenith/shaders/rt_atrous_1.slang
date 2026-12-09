// Meteor Shader Pass 2c — Pure FP16 Cached 0.5x G-Buf Edge-Stopping À-Trous Step 1 (step=1, 0.5x MRT: GI + Tinted SunVis)
module meteor_rt_atrous_1;
import metality;

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> rtGiTemporal;
Texture2D<half4> rtGbufCurr;
Texture2D<half4> rtSunTemporal;

struct RtAtrous1Out {
    float4 gi : SV_Target0;
    float4 sun : SV_Target1;
};

[shader("fragment")]
RtAtrous1Out fsRtAtrous1(float4 pixelPos : SV_Position) {
    RtAtrous1Out o;
    int2 rawDim = max(metality_tex_size(rtGiTemporal), int2(1, 1));
    int2 maxPx = rawDim - int2(1, 1);
    int2 rawPx = clamp(int2(pixelPos.xy), int2(0, 0), maxPx);

    half4 centerVal = rtGiTemporal.Load(int3(rawPx, 0));
    half4 centerSunFull = rtSunTemporal.Load(int3(rawPx, 0));
    half3 centerSun = max(centerSunFull.rgb, half3(0.0h, 0.0h, 0.0h));
    half waterHint = saturate(centerSunFull.a);
    bool hasWaterVoxels = ((uFrame.voxelOrigin.w & (2 | 8)) != 0);
    half4 centerGb = rtGbufCurr.Load(int3(rawPx, 0));
    half cZ = centerGb.x;
    if (cZ <= 0.005h || centerVal.a < -0.5h) {
        if (hasWaterVoxels && waterHint < 0.5h) {
            for (int wdy = -1; wdy <= 1; ++wdy) {
                for (int wdx = -1; wdx <= 1; ++wdx) {
                    if (wdx == 0 && wdy == 0) continue;
                    int2 nPx = rawPx + int2(wdx, wdy);
                    if (nPx.x < 0 || nPx.x > maxPx.x || nPx.y < 0 || nPx.y > maxPx.y) continue;
                    waterHint = max(waterHint, saturate(rtSunTemporal.Load(int3(nPx, 0)).a));
                }
            }
        }
        o.gi = float4(centerVal);
        o.sun = float4(float3(centerSun), float(waterHint));
        return o;
    }

    float2 invDim = 1.0f / float2(rawDim);
    float2 cUv = (float2(rawPx) + 0.5f) * invDim;
    float4 c0 = mul(uFrame.invProj, float4(1.0f, 0.0f, 0.0f, 0.0f));
    float4 c1 = mul(uFrame.invProj, float4(0.0f, 1.0f, 0.0f, 0.0f));
    float4 vh0 = mul(uFrame.invProj, float4(cUv.x * 2.0f - 1.0f, cUv.y * 2.0f - 1.0f, 0.5f, 1.0f));
    float4 vhX = vh0 + c0 * (invDim.x * 2.0f);
    float4 vhY = vh0 + c1 * (invDim.y * 2.0f);
    float3 rayC = vh0.xyz / max(-vh0.z, 1e-5f);
    float3 rayDx = vhX.xyz / max(-vhX.z, 1e-5f) - rayC;
    float3 rayDy = vhY.xyz / max(-vhY.z, 1e-5f) - rayC;
    float3 cViewPos = rayC * float(cZ);
    float3 cViewN = mul(uFrame.viewRot, float4(float3(centerGb.yzw), 0.0f)).xyz;

    half3 cN = centerGb.yzw;
    float planeTol = max(0.055f + float(cZ) * 0.010f, 0.055f);
    float invPlaneTol2 = 1.0f / (planeTol * planeTol);
    half maxDz = half(max(float(cZ) * 0.38f, 1.60f));

    half3 giAccum = centerVal.rgb * 0.50h;
    half visAccum = centerVal.a * 0.55h;
    half3 sunAccum = centerSun * 0.55h;
    half giWSum = 0.50h;
    half visWSum = 0.55h;
    float cLum = dot(float3(centerVal.rgb), float3(0.2126f, 0.7152f, 0.0722f));
    float cSunLum = dot(float3(centerSun), float3(0.2126f, 0.7152f, 0.0722f));

    bool needSunColor = (uFrame.dimensionId != -1);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 nPx = rawPx + int2(dx, dy);
            if (nPx.x < 0 || nPx.x > maxPx.x || nPx.y < 0 || nPx.y > maxPx.y) continue;
            half4 sSunFull = half4(0.0h);
            bool sunLoaded = false;
            if (hasWaterVoxels && waterHint < 0.5h) {
                sSunFull = rtSunTemporal.Load(int3(nPx, 0));
                sunLoaded = true;
                waterHint = max(waterHint, saturate(sSunFull.a));
            }
            half4 sGb = rtGbufCurr.Load(int3(nPx, 0));
            half sZ = sGb.x;
            if (sZ <= 0.005h) continue;
            half dz = abs(sZ - cZ);
            if (dz > maxDz) continue;
            half nDot = saturate(dot(cN, sGb.yzw));
            if (nDot <= 0.84h) continue;
            half4 sVal = rtGiTemporal.Load(int3(nPx, 0));
            if (sVal.a < -0.5h) continue;

            float3 sViewPos = (rayC + rayDx * float(nPx.x - rawPx.x) + rayDy * float(nPx.y - rawPx.y)) * float(sZ);
            float planeDist = abs(dot(sViewPos - cViewPos, cViewN));
            half px = half(min((planeDist * planeDist) * invPlaneTol2, 60.0f));
            half planeW = half(1.0h) / (half(1.0h) + px + half(0.5h) * px * px);
            half n2 = nDot * nDot;
            half baseW = planeW * (n2 * n2);

            float sLum = dot(float3(sVal.rgb), float3(0.2126f, 0.7152f, 0.0722f));
            half lx = half(min(abs(sLum - cLum) / (0.40f + cLum * 0.65f), 60.0f));
            half lumaStop = half(1.0h) / (half(1.0h) + lx + half(0.5h) * lx * lx);
            half giW = ((dx == 0 || dy == 0) ? 0.88h : 0.62h) * baseW * lumaStop;
            giAccum += sVal.rgb * giW;
            giWSum += giW;

            if (needSunColor) {
                half3 sSun = max(sunLoaded ? sSunFull.rgb : rtSunTemporal.Load(int3(nPx, 0)).rgb, half3(0.0h, 0.0h, 0.0h));
                float sSunLum = dot(float3(sSun), float3(0.2126f, 0.7152f, 0.0722f));
                half sx = half(min(abs(sSunLum - cSunLum) * 1.25f, 60.0f));
                half sunStop = half(1.0h) / (half(1.0h) + sx + half(0.5h) * sx * sx);
                half visW = ((dx == 0 || dy == 0) ? 0.85h : 0.60h) * baseW * sunStop;
                visAccum += sVal.a * visW;
                sunAccum += sSun * visW;
                visWSum += visW;
            }
        }
    }

    half invGiW = 1.0h / max(giWSum, 1e-4h);
    half invVisW = 1.0h / max(visWSum, 1e-4h);
    o.gi = float4(float3(giAccum * invGiW), needSunColor ? float(visAccum * invVisW) : 0.0f);
    o.sun = float4(needSunColor ? max(float3(sunAccum * invVisW), float3(0.0f)) : float3(0.0f), float(waterHint));
    return o;
}
