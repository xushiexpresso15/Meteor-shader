// Meteor Dusk Pass 2 — Single-Pass Fast Isotropic Edge-Aware Blur (0.5x -> 0.5x, Zero invProj Matrix Math)
module meteor_dusk_lighting_blur;
import metality;

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> duskLightingRaw;
Texture2D<half4> duskHalfGbuf;

[shader("fragment")]
float4 fsDuskLightingBlur(float4 pixelPos : SV_Position) : SV_Target0 {
    int2 rawDim = max(metality_tex_size(duskLightingRaw), int2(1, 1));
    int2 maxPx = rawDim - int2(1, 1);
    int2 rawPx = clamp(int2(pixelPos.xy), int2(0, 0), maxPx);

    half4 centerVal = duskLightingRaw.Load(int3(rawPx, 0));
    half4 centerGb = duskHalfGbuf.Load(int3(rawPx, 0));
    half cZ = abs(centerGb.x);
    if (cZ <= 0.005h || centerVal.a < -0.5h) {
        return float4(centerVal);
    }

    half3 cN = centerGb.yzw;
    half zTol = max(0.18h, cZ * 0.08h);
    half cA = centerVal.a;

    uint bTier = ((uFrame.tonemapMode & 0x100u) != 0u) ? ((uFrame.tonemapMode >> 17u) & 3u) : 2u;
    bool bGiAo = ((uFrame.tonemapMode & 0x100u) == 0u) || ((uFrame.tonemapMode & 0x8000u) != 0u);
    bool fastMode = (bTier <= 1u && !bGiAo);

    const int2 kOffsets[8] = {
        int2( 1,  0), int2(-1,  0), int2( 0,  1), int2( 0, -1),
        int2( 1,  1), int2(-1,  1), int2( 1, -1), int2(-1, -1)
    };
    half cW = fastMode ? 1.05h : 0.85h;
    half3 giAccum = centerVal.rgb * cW;
    half giWSum = cW;
    half sunAccum = cA * 1.05h;
    half sunWSum = 1.05h;
    int tapCap = fastMode ? 4 : 8;

    for (int i = 0; i < 8; ++i) {
        if (i >= tapCap) break;
        int2 nPx = clamp(rawPx + kOffsets[i], int2(0, 0), maxPx);
        half4 sGb = duskHalfGbuf.Load(int3(nPx, 0));
        half sZ = abs(sGb.x);
        if (sZ <= 0.005h || abs(sZ - cZ) > zTol) continue;
        half nDot = saturate(dot(cN, sGb.yzw));
        if (nDot < 0.86h) continue;
        half4 sVal = duskLightingRaw.Load(int3(nPx, 0));
        if (sVal.a < -0.5h) continue;

        half spGi = fastMode ? 0.90h : ((i < 4) ? 0.85h : 0.72h);
        half wGi = spGi * nDot * nDot;
        giAccum += sVal.rgb * wGi;
        giWSum += wGi;

        half aDiff = abs(sVal.a - cA);
        half rF = half(saturate(uFrame.rainStrength));
        half aStopK = lerp(1.8h, 0.45h, rF);
        half aStop = 1.0h / (1.0h + aDiff * aStopK);
        half tapW = (i < 4) ? lerp(0.55h, 0.80h, rF) : (0.55h * rF);
        if (tapW > 0.01h) {
            half wSun = tapW * nDot * nDot * aStop;
            sunAccum += sVal.a * wSun;
            sunWSum += wSun;
        }
    }

    return float4(max(float3(giAccum / max(giWSum, 1e-4h)), float3(0.0f)), clamp(float(sunAccum / max(sunWSum, 1e-4h)), 0.0f, 1.0f));
}
