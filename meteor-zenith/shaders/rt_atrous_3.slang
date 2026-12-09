// Meteor Shader Pass 2c3 — Pure FP16 Cached 0.5x G-Buf Edge-Stopping À-Trous Step 3 (step=4 GI smoothing)
module meteor_rt_atrous_3;
import metality;

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> rtGiStep2;
Texture2D<half4> rtGbufCurr;

[shader("fragment")]
float4 fsRtAtrous3(float4 pixelPos : SV_Position) : SV_Target0 {
    int2 rawDim = max(metality_tex_size(rtGiStep2), int2(1, 1));
    int2 maxPx = rawDim - int2(1, 1);
    int2 rawPx = clamp(int2(pixelPos.xy), int2(0, 0), maxPx);

    half4 centerVal = rtGiStep2.Load(int3(rawPx, 0));
    half4 centerGb = rtGbufCurr.Load(int3(rawPx, 0));
    half cZ = centerGb.x;
    if (cZ <= 0.005h || centerVal.a < -0.5h) {
        return float4(centerVal);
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
    float planeTol = max(0.110f + float(cZ) * 0.018f, 0.110f);
    float invPlaneTol2 = 1.0f / (planeTol * planeTol);
    half maxDz = half(max(float(cZ) * 0.38f, 1.60f));

    half3 giAccum = centerVal.rgb * 0.55h;
    half giWSum = 0.55h;
    float cLum = dot(float3(centerVal.rgb), float3(0.2126f, 0.7152f, 0.0722f));

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 nPx = rawPx + int2(dx * 4, dy * 4);
            if (nPx.x < 0 || nPx.x > maxPx.x || nPx.y < 0 || nPx.y > maxPx.y) continue;
            half4 sGb = rtGbufCurr.Load(int3(nPx, 0));
            half sZ = sGb.x;
            if (sZ <= 0.005h) continue;
            half dz = abs(sZ - cZ);
            if (dz > maxDz) continue;
            half nDot = saturate(dot(cN, sGb.yzw));
            if (nDot <= 0.84h) continue;
            half4 sVal = rtGiStep2.Load(int3(nPx, 0));
            if (sVal.a < -0.5h) continue;

            float3 sViewPos = (rayC + rayDx * float(nPx.x - rawPx.x) + rayDy * float(nPx.y - rawPx.y)) * float(sZ);
            float planeDist = abs(dot(sViewPos - cViewPos, cViewN));
            half px = half(min((planeDist * planeDist) * invPlaneTol2, 60.0f));
            half planeW = half(1.0h) / (half(1.0h) + px + half(0.5h) * px * px);
            half n2 = nDot * nDot;
            float sLum = dot(float3(sVal.rgb), float3(0.2126f, 0.7152f, 0.0722f));
            half lx = half(min(abs(sLum - cLum) / (0.28f + cLum * 0.50f), 60.0f));
            half lumaStop = half(1.0h) / (half(1.0h) + lx + half(0.5h) * lx * lx);
            half spatialW = (dx == 0 || dy == 0) ? 0.85h : 0.58h;
            half w = spatialW * planeW * (n2 * n2) * lumaStop;
            giAccum += sVal.rgb * w;
            giWSum += w;
        }
    }

    half invGiW = 1.0h / max(giWSum, 1e-4h);
    return float4(float3(giAccum * invGiW), float(centerVal.a));
}
