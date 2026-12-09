// Meteor Shader Pass — FP16 13-Tap Jiménez CoD 2x Progressive Downsample (0.25x -> 0.125x -> 0.0625x -> 0.03125x)
module meteor_bloom_down_mip;
import metality;

#include "lib/meteor_common.slang"

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> srcMipTex;

[shader("fragment")]
float4 fsBloomDownMip(float4 pixelPos : SV_Position) : SV_Target0 {
    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    int2 srcDim = max(metality_tex_size(srcMipTex), int2(1, 1));
    float2 st = float2(1.0f, 1.0f) / float2(srcDim);

    half3 c  = srcMipTex.SampleLevel(metality_linear_clamp, uv, 0.0f).rgb;

    half3 d0 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-st.x, -st.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 d1 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2( st.x, -st.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 d2 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-st.x,  st.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 d3 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2( st.x,  st.y), 0.001f, 0.999f), 0.0f).rgb;

    half3 e0 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-2.0f * st.x,  0.0f),        0.001f, 0.999f), 0.0f).rgb;
    half3 e1 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 2.0f * st.x,  0.0f),        0.001f, 0.999f), 0.0f).rgb;
    half3 e2 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 0.0f,        -2.0f * st.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 e3 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 0.0f,         2.0f * st.y), 0.001f, 0.999f), 0.0f).rgb;

    half3 k0 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-2.0f * st.x, -2.0f * st.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 k1 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 2.0f * st.x, -2.0f * st.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 k2 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-2.0f * st.x,  2.0f * st.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 k3 = srcMipTex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 2.0f * st.x,  2.0f * st.y), 0.001f, 0.999f), 0.0f).rgb;

    half3 sum = (d0 + d1 + d2 + d3) * half(0.125h)
              + c * half(0.125h)
              + (e0 + e1 + e2 + e3) * half(0.0625h)
              + (k0 + k1 + k2 + k3) * half(0.03125h);
    return float4(max(float3(sum), float3(0.0f, 0.0f, 0.0f)), 1.0f);
}
