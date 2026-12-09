// Meteor Shader Pass 5 — FP32 AgX Punchy Filmic Tonemap & sRGB Output (Ring-Free Full-Precision Curve)
module meteor_final_tonemap;
import metality;

#include "lib/meteor_common.slang"

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> hdrLitTex;
Texture2D<half4> bloomBlurTex;
Texture2D<half4> godraysShaftTex;
Texture2D<float4> sceneDepthTex;

[shader("fragment")]
float4 fsFinalTonemap(float4 pixelPos : SV_Position) : SV_Target0 {
    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    int2 hdrDim = max(metality_tex_size(hdrLitTex), int2(1, 1));
    int2 hdrPx = clamp(int2(floor(pixelPos.xy)), int2(0, 0), hdrDim - int2(1, 1));
    float3 hdr = float3(hdrLitTex.Load(int3(hdrPx, 0)).rgb);
    float bloomStrengthF = clamp(uFrame.userParams.x, 0.0f, 2.0f);
    bool useBloom = meteorFeatureBloom(uFrame) && (bloomStrengthF > 0.005f);
    bool useGodrays = meteorFeatureGodrays(uFrame) && (uFrame.userParams.y > 0.005f);
    float3 bloom = useBloom ? float3(bloomBlurTex.SampleLevel(metality_linear_clamp, uv, 0.0f).rgb) : float3(0.0f, 0.0f, 0.0f);
    float3 shafts = float3(0.0f, 0.0f, 0.0f);
    if (useGodrays) {
        shafts = float3(godraysShaftTex.SampleLevel(metality_linear_clamp, uv, 0.0f).rgb);
        if (dot(shafts, float3(1.0f, 1.0f, 1.0f)) > 0.002f) {
            float centerD = sceneDepthTex.SampleLevel(metality_nearest_clamp, uv, 0.0f).r;
            if (!isSkyDepth(centerD)) {
                float centerZ = fastLinearViewZ(uFrame, centerD);
                float fgNear = (uFrame.submergedMode == 1) ? 1.2f : 2.6f;
                float fgFar  = (uFrame.submergedMode == 1) ? 8.0f : 7.5f;
                shafts *= smoothstep(fgNear, fgFar, centerZ);
            }
        }
    }
    if (!isfinite(hdr.r) || !isfinite(hdr.g) || !isfinite(hdr.b)) {
        hdr = float3(0.0f, 0.0f, 0.0f);
    }
    if (!isfinite(bloom.r) || !isfinite(bloom.g) || !isfinite(bloom.b)) {
        bloom = float3(0.0f, 0.0f, 0.0f);
    }
    if (!isfinite(shafts.r) || !isfinite(shafts.g) || !isfinite(shafts.b)) {
        shafts = float3(0.0f, 0.0f, 0.0f);
    }

    if (uFrame.dimensionId == 1 && luminance(hdr) < 0.007f) {
        bloom *= 0.05f;
    }
    float3 softBloom = bloom / (1.0f + luminance(max(bloom, float3(0.0f, 0.0f, 0.0f))) * 0.24f);
    hdr += shafts + softBloom * (0.48f * bloomStrengthF);

    float2 vigDelta = uv - 0.5f;
    float vignette = clamp(1.0f - dot(vigDelta, vigDelta) * 0.28f, 0.76f, 1.0f);
    float expUser = clamp(uFrame.tonemapParams.x, 0.40f, 2.00f);
    float exposure = expUser * ((uFrame.dimensionId == -1) ? 0.86f : ((uFrame.dimensionId == 1) ? 0.90f : 0.58f));
    hdr = clamp(hdr * (exposure * vignette), float3(0.0f, 0.0f, 0.0f), float3(2048.0f, 2048.0f, 2048.0f));

    // Full-FP32 AgX curve avoids FP16 catastrophic cancellation in the 6th-order polynomial (-40.14*x^5 + 31.96*x^4)
    MetalityFrame fDusk = uFrame;
    fDusk.lightingParams.y = lerp(0.88f, clamp(uFrame.lightingParams.y, 0.5f, 2.0f), 0.50f);
    fDusk.tonemapParams.y = lerp(1.00f, clamp(uFrame.tonemapParams.y, 0.7f, 1.8f), 0.45f);
    float3 graded = meteorAgxTonemap(hdr, fDusk);
    float3 srgbOut = pow(max(graded, float3(1e-6f, 1e-6f, 1e-6f)), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));
    float d1 = interleavedGradientNoise(pixelPos.xy, uFrame.camWorldPos.w);
    float ditherMask = step(0.002f, max(srgbOut.r, max(srgbOut.g, srgbOut.b)));
    srgbOut = saturate(srgbOut + ((d1 - 0.5f) * (0.9f / 255.0f)) * ditherMask);
    return float4(srgbOut, 1.0f);
}
