// Meteor Shader Pass 4a — FP16 Depth-Aware 13-Tap Jiménez CoD Bloom Downsample (1.0x -> 0.25x)
module meteor_bloom_downsample;
import metality;

#include "lib/meteor_common.slang"

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> hdrVolumetricTex;
Texture2D<float4> sceneDepthTex;

half3 karisSoftBrightHalf(half3 raw, half threshold, half maxCap, half karisK) {
    half3 c = clamp(raw, half3(0.0h, 0.0h, 0.0h), half3(512.0h, 512.0h, 512.0h));
    half lum = max(c.r, max(c.g, c.b));
    half knee = half(0.28h);
    half soft = clamp(lum - threshold + knee, half(0.0h), knee * half(2.0h));
    soft = (soft * soft) * (half(1.0h) / (half(4.0h) * knee + half(1e-4h)));
    half contrib = max(soft, lum - threshold) / max(lum, half(1e-4h));
    half3 res = min(c * max(contrib, half(0.0h)), half3(maxCap, maxCap, maxCap));
    half rLum = dot(res, half3(0.2126h, 0.7152h, 0.0722h));
    return res / (half(1.0h) + rLum * karisK);
}

half3 sampleBloomTap(
    Texture2D<half4> hdrTex,
    Texture2D<float4> depthTex,
    float2 tuv,
    half geomThresh,
    half skyThresh,
    int dimId
) {
    half3 raw = hdrTex.SampleLevel(metality_linear_clamp, tuv, 0.0f).rgb;
    float tapD = depthTex.SampleLevel(metality_nearest_clamp, tuv, 0.0f).r;
    if (isSkyDepth(tapD)) {
        if (dimId == 0) {
            return karisSoftBrightHalf(raw, skyThresh, half(2.4h), half(0.075h)) * half(0.12h);
        }
        if (dimId == 1) {
            return karisSoftBrightHalf(raw, geomThresh, half(8.0h), half(0.065h)) * half(0.45h);
        }
        return karisSoftBrightHalf(raw, geomThresh, half(6.0h), half(0.065h)) * half(0.32h);
    }
    return karisSoftBrightHalf(raw, geomThresh, half(24.0h), half(0.055h));
}

[shader("fragment")]
float4 fsBloomDownsample(float4 pixelPos : SV_Position) : SV_Target0 {
    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    int2 srcDim = max(metality_tex_size(hdrVolumetricTex), int2(1, 1));
    float2 t = float2(1.0f, 1.0f) / float2(srcDim);
    float bloomThresh = clamp(uFrame.tonemapParams.w, 0.40f, 3.00f);
    float effThresh = clamp(bloomThresh * 1.18f, 1.60f, 1.98f);
    half geomThresh = half((uFrame.dimensionId == -1) ? 1.55f : effThresh);
    half skyThresh = half(max(effThresh, 3.50f));
    int dimId = uFrame.dimensionId;

    // Smooth 9-tap balanced footprint covering 4x4 region without sky-edge bleed
    half3 c  = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, uv, geomThresh, skyThresh, dimId);

    half3 d0 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2(-1.15f, -1.15f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);
    half3 d1 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2( 1.15f, -1.15f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);
    half3 d2 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2(-1.15f,  1.15f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);
    half3 d3 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2( 1.15f,  1.15f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);

    half3 e0 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2(-2.10f,  0.00f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);
    half3 e1 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2( 2.10f,  0.00f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);
    half3 e2 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2( 0.00f, -2.10f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);
    half3 e3 = sampleBloomTap(hdrVolumetricTex, sceneDepthTex, clamp(uv + float2( 0.00f,  2.10f) * t, 0.001f, 0.999f), geomThresh, skyThresh, dimId);

    half3 bloom = c * half(0.20h)
                + (d0 + d1 + d2 + d3) * half(0.125h)
                + (e0 + e1 + e2 + e3) * half(0.075h);
    return float4(max(float3(bloom), float3(0.0f, 0.0f, 0.0f)), 1.0f);
}
