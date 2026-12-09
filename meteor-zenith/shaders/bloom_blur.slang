// Meteor Shader Pass — FP16 Multi-Octave Jiménez Radial Bloom Combine (0.25x + 0.125x + 0.0625x -> 0.25x)
module meteor_bloom_blur;
import metality;

#include "lib/meteor_common.slang"

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<half4> bloomHalfTex;
Texture2D<half4> bloomEighthTex;
Texture2D<half4> bloom32Tex;

half3 sampleOctaveTent9(Texture2D<half4> tex, float2 uv, float2 off) {
    half3 c = tex.SampleLevel(metality_linear_clamp, uv, 0.0f).rgb * half(0.25h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-off.x,  0.0f),  0.001f, 0.999f), 0.0f).rgb * half(0.125h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( off.x,  0.0f),  0.001f, 0.999f), 0.0f).rgb * half(0.125h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 0.0f,  -off.y), 0.001f, 0.999f), 0.0f).rgb * half(0.125h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 0.0f,   off.y), 0.001f, 0.999f), 0.0f).rgb * half(0.125h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-off.x, -off.y), 0.001f, 0.999f), 0.0f).rgb * half(0.0625h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( off.x, -off.y), 0.001f, 0.999f), 0.0f).rgb * half(0.0625h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-off.x,  off.y), 0.001f, 0.999f), 0.0f).rgb * half(0.0625h);
    c += tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( off.x,  off.y), 0.001f, 0.999f), 0.0f).rgb * half(0.0625h);
    return c;
}

half3 sampleOctaveJimenez13(Texture2D<half4> tex, float2 uv, float2 off) {
    half3 c  = tex.SampleLevel(metality_linear_clamp, uv, 0.0f).rgb;
    half3 d0 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-off.x, -off.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 d1 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( off.x, -off.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 d2 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-off.x,  off.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 d3 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( off.x,  off.y), 0.001f, 0.999f), 0.0f).rgb;

    half3 e0 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-2.0f * off.x,  0.0f),        0.001f, 0.999f), 0.0f).rgb;
    half3 e1 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 2.0f * off.x,  0.0f),        0.001f, 0.999f), 0.0f).rgb;
    half3 e2 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 0.0f,         -2.0f * off.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 e3 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 0.0f,          2.0f * off.y), 0.001f, 0.999f), 0.0f).rgb;

    half3 k0 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-2.0f * off.x, -2.0f * off.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 k1 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 2.0f * off.x, -2.0f * off.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 k2 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2(-2.0f * off.x,  2.0f * off.y), 0.001f, 0.999f), 0.0f).rgb;
    half3 k3 = tex.SampleLevel(metality_linear_clamp, clamp(uv + float2( 2.0f * off.x,  2.0f * off.y), 0.001f, 0.999f), 0.0f).rgb;

    return (d0 + d1 + d2 + d3) * half(0.125h)
         + c * half(0.125h)
         + (e0 + e1 + e2 + e3) * half(0.0625h)
         + (k0 + k1 + k2 + k3) * half(0.03125h);
}

[shader("fragment")]
float4 fsBloomBlur(float4 pixelPos : SV_Position) : SV_Target0 {
    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    float2 t1 = float2(1.0f, 1.0f) / float2(max(metality_tex_size(bloomHalfTex), int2(1, 1)));
    float2 t2 = float2(1.0f, 1.0f) / float2(max(metality_tex_size(bloomEighthTex), int2(1, 1)));
    float2 t3 = float2(1.0f, 1.0f) / float2(max(metality_tex_size(bloom32Tex), int2(1, 1)));

    half3 m1 = sampleOctaveTent9(bloomHalfTex, uv, t1 * 0.95f);
    half3 m2 = sampleOctaveTent9(bloomEighthTex, uv, t2 * 1.25f);
    half3 m3 = sampleOctaveTent9(bloom32Tex, uv, t3 * 1.45f);

    half3 combined = m1 * half(0.50h) + m2 * half(0.32h) + m3 * half(0.18h);
    return float4(max(float3(combined), float3(0.0f, 0.0f, 0.0f)), 1.0f);
}
