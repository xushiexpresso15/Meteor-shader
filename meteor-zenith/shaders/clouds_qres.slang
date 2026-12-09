// Meteor Shader Shared Pass — 0.5x Swept Cirrus + Sculpted Volumetric Cumulus (RGBA16F: rgb=radiance, a=cloudAlpha)
module meteor_clouds_qres;
import metality;

#include "lib/meteor_common.slang"
#include "lib/meteor_sky_end_nether.slang"

ConstantBuffer<MetalityFrame> uFrame;
Texture2D<float4> sceneDepthTex;

[shader("fragment")]
float4 fsCloudsQres(float4 pixelPos : SV_Position) : SV_Target0 {
    if (uFrame.dimensionId != 0 || !meteorFeatureClouds(uFrame)) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float2 uv = safeScreenUv(pixelPos.xy, uFrame, 1.0f);
    float3 rayDir = reconstructSkyWorldDir(uFrame, uv);
    if (rayDir.y < 0.015f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Dilated 5-tap sky mask (+/-2 full-res px) matched cleanly to 0.5x texels so silhouettes never bleed black halos
    int2 dDim = max(metality_tex_size(sceneDepthTex), int2(1, 1));
    int2 maxD = dDim - int2(1, 1);
    int2 cpx = snapDepthCoord(dDim, uv);
    bool anySky = isSkyDepth(sceneDepthTex.Load(int3(cpx, 0)).r);
    if (!anySky) {
        int2 p0 = clamp(cpx + int2(-2, -2), int2(0, 0), maxD);
        int2 p1 = clamp(cpx + int2( 2, -2), int2(0, 0), maxD);
        int2 p2 = clamp(cpx + int2(-2,  2), int2(0, 0), maxD);
        int2 p3 = clamp(cpx + int2( 2,  2), int2(0, 0), maxD);
        anySky = isSkyDepth(sceneDepthTex.Load(int3(p0, 0)).r)
              || isSkyDepth(sceneDepthTex.Load(int3(p1, 0)).r)
              || isSkyDepth(sceneDepthTex.Load(int3(p2, 0)).r)
              || isSkyDepth(sceneDepthTex.Load(int3(p3, 0)).r);
    }
    if (!anySky) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    MeteorEnvFactors env = analyzeMeteorEnv(uFrame);
    uint tier = meteorShadowTier(uFrame);
    int steps = (tier >= 3u) ? 8 : ((tier >= 2u) ? 7 : 5);
    CloudTraceResult cum = sampleVolumetricCloudsNAt(rayDir, pixelPos.xy, uFrame, env, steps, tier < 2u);
    CloudTraceResult cir;
    cir.radiance = float3(0.0f, 0.0f, 0.0f);
    cir.transmittance = 1.0f;
    if (cum.transmittance > 0.05f) {
        cir = evalOverworldCirrusClouds(rayDir, uFrame, env);
    }
    float3 combRad = cir.radiance * cum.transmittance + cum.radiance;
    float combTrans = cir.transmittance * cum.transmittance;
    return float4(max(combRad, float3(0.0f, 0.0f, 0.0f)), saturate(1.0f - combTrans));
}
