import {
  Format,
  PipelineConfig,
  RendererConfig,
  StorageHint,
  defineOption,
  defineProfile,
} from "../../sdk/src/index";

/**
 * Meteor Zenith v0.1.0-beta.2 — Next-Gen Apple Silicon Ray Tracing Edition
 * Unified Metal Hardware BVH (M3–M5) + 512x128x512 Voxel DDA Fallback (M1–M2):
 * Soft Penumbra Sun Shadows, Next-Event Estimation (NEE) Physical Point Lights,
 * 1-Bounce Colored GI with Temporal Reprojection & À-Trous Filtering,
 * 3D Ray-Traced Water Refraction/Caustics/Reflections, Multi-Mip Bloom & AgX Punchy.
 */
defineOption("BLOOM_STRENGTH", 0.95, [0.25, 0.50, 0.95, 1.15, 1.45], true, "PostProcessing");
defineOption("BLOOM_THRESHOLD", 1.28, [0.95, 1.15, 1.28, 1.50, 1.85], true, "PostProcessing");
defineOption("EXPOSURE", 0.90, [0.70, 0.82, 0.90, 1.02, 1.20], true, "ColorGrading");
defineOption("CONTRAST", 1.10, [0.88, 0.98, 1.10, 1.18, 1.28], true, "ColorGrading");
defineOption("SATURATION", 1.03, [0.85, 0.96, 1.03, 1.12, 1.28], true, "ColorGrading");
defineOption("HIGHLIGHT_BOOST", 1.08, [0.85, 0.95, 1.08, 1.18, 1.32], true, "Lighting");
defineOption("SHADOW_DEPTH", 0.96, [0.80, 0.90, 0.96, 1.05, 1.20], true, "Lighting");
defineOption("EMISSIVE_INTENSITY", 1.25, [0.65, 0.95, 1.25, 1.50, 1.90], true, "Lighting");
defineOption("ATMOS_HAZE", 0.86, [0.25, 0.55, 0.86, 1.05, 1.35], true, "Atmosphere");
defineOption("GODRAY_STRENGTH", 1.15, [0.0, 0.65, 1.15, 1.35, 1.65], true, "Atmosphere");
defineOption("WATER_CLARITY", 1.0, [0.5, 0.8, 1.0, 1.3, 1.6], true, "Water");
defineOption("WATER_WAVE_HEIGHT", 1.15, [0.4, 0.8, 1.15, 1.5, 2.0], true, "Water");
defineOption("WATER_RIPPLE_STRENGTH", 1.15, [0.0, 0.6, 1.15, 1.5, 2.0], true, "Water");
defineOption("SPECULAR_STRENGTH", 1.15, [0.4, 0.8, 1.15, 1.5, 2.0], true, "PBR");
defineOption("REFLECTION_STRENGTH", 1.10, [0.0, 0.4, 0.8, 1.10, 1.4, 1.8], true, "PBR");
defineOption("RT_QUALITY", 1.0, [0.5, 0.85, 1.0, 1.5, 2.0], true, "RayTracing");
defineOption("ENABLE_SHADOWS", true, [false, true], false, "Performance");
defineOption("ENABLE_REFLECTIONS", true, [false, true], false, "Performance");
defineOption("ENABLE_WATER_SHADER", true, [false, true], false, "Performance");
defineOption("ENABLE_VOLUMETRIC_CLOUDS", true, [false, true], false, "Performance");
defineOption("ENABLE_GODRAYS", true, [false, true], false, "Performance");
defineOption("ENABLE_BLOOM", true, [false, true], false, "Performance");
defineOption("ENABLE_GI_AO", true, [false, true], false, "Performance");
defineOption("ENABLE_PBR_RAIN", true, [false, true], false, "Performance");

defineProfile("LOW", {
  BLOOM_STRENGTH: "0.0",
  BLOOM_THRESHOLD: "1.35",
  EXPOSURE: "0.92",
  CONTRAST: "0.98",
  SATURATION: "0.98",
  HIGHLIGHT_BOOST: "1.00",
  SHADOW_DEPTH: "0.94",
  EMISSIVE_INTENSITY: "1.05",
  ATMOS_HAZE: "0.60",
  GODRAY_STRENGTH: "0.0",
  WATER_CLARITY: "0.90",
  WATER_WAVE_HEIGHT: "0.80",
  WATER_RIPPLE_STRENGTH: "0.0",
  SPECULAR_STRENGTH: "0.40",
  REFLECTION_STRENGTH: "0.0",
  RT_QUALITY: "0.5",
  ENABLE_SHADOWS: "false",
  ENABLE_REFLECTIONS: "false",
  ENABLE_WATER_SHADER: "false",
  ENABLE_VOLUMETRIC_CLOUDS: "false",
  ENABLE_GODRAYS: "false",
  ENABLE_BLOOM: "false",
  ENABLE_GI_AO: "false",
  ENABLE_PBR_RAIN: "false",
});

defineProfile("MEDIUM", {
  BLOOM_STRENGTH: "0.75",
  BLOOM_THRESHOLD: "1.22",
  EXPOSURE: "0.90",
  CONTRAST: "1.00",
  SATURATION: "1.00",
  HIGHLIGHT_BOOST: "1.00",
  SHADOW_DEPTH: "0.95",
  EMISSIVE_INTENSITY: "1.12",
  ATMOS_HAZE: "0.80",
  GODRAY_STRENGTH: "0.95",
  WATER_CLARITY: "1.00",
  WATER_WAVE_HEIGHT: "1.05",
  WATER_RIPPLE_STRENGTH: "1.00",
  SPECULAR_STRENGTH: "0.90",
  REFLECTION_STRENGTH: "0.80",
  RT_QUALITY: "0.85",
  ENABLE_SHADOWS: "true",
  ENABLE_REFLECTIONS: "false",
  ENABLE_WATER_SHADER: "true",
  ENABLE_VOLUMETRIC_CLOUDS: "true",
  ENABLE_GODRAYS: "true",
  ENABLE_BLOOM: "true",
  ENABLE_GI_AO: "false",
  ENABLE_PBR_RAIN: "false",
});

defineProfile("HIGH", {
  BLOOM_STRENGTH: "0.96",
  BLOOM_THRESHOLD: "1.26",
  EXPOSURE: "0.92",
  CONTRAST: "1.10",
  SATURATION: "1.03",
  HIGHLIGHT_BOOST: "1.08",
  SHADOW_DEPTH: "0.96",
  EMISSIVE_INTENSITY: "1.30",
  ATMOS_HAZE: "0.88",
  GODRAY_STRENGTH: "1.18",
  WATER_CLARITY: "1.15",
  WATER_WAVE_HEIGHT: "1.25",
  WATER_RIPPLE_STRENGTH: "1.20",
  SPECULAR_STRENGTH: "1.25",
  REFLECTION_STRENGTH: "1.20",
  RT_QUALITY: "1.0",
  ENABLE_SHADOWS: "true",
  ENABLE_REFLECTIONS: "true",
  ENABLE_WATER_SHADER: "true",
  ENABLE_VOLUMETRIC_CLOUDS: "true",
  ENABLE_GODRAYS: "true",
  ENABLE_BLOOM: "true",
  ENABLE_GI_AO: "true",
  ENABLE_PBR_RAIN: "true",
});

defineProfile("ULTRA", {
  BLOOM_STRENGTH: "1.05",
  BLOOM_THRESHOLD: "1.24",
  EXPOSURE: "0.92",
  CONTRAST: "1.12",
  SATURATION: "1.05",
  HIGHLIGHT_BOOST: "1.10",
  SHADOW_DEPTH: "0.98",
  EMISSIVE_INTENSITY: "1.38",
  ATMOS_HAZE: "0.92",
  GODRAY_STRENGTH: "1.28",
  WATER_CLARITY: "1.30",
  WATER_WAVE_HEIGHT: "1.35",
  WATER_RIPPLE_STRENGTH: "1.30",
  SPECULAR_STRENGTH: "1.35",
  REFLECTION_STRENGTH: "1.30",
  RT_QUALITY: "1.5",
  ENABLE_SHADOWS: "true",
  ENABLE_REFLECTIONS: "true",
  ENABLE_WATER_SHADER: "true",
  ENABLE_VOLUMETRIC_CLOUDS: "true",
  ENABLE_GODRAYS: "true",
  ENABLE_BLOOM: "true",
  ENABLE_GI_AO: "true",
  ENABLE_PBR_RAIN: "true",
});

export function configureRenderer(config: RendererConfig): void {
  config.disableShade = true;
  config.ambientOcclusionLevel = 1.0;

  config.shadow.enabled = true;
  config.shadow.resolution = 2048;
  config.shadow.cascades = 3;
  config.shadow.gpuDrivenCulling = true;

  config.appleSilicon.enableEDR = true;
  config.appleSilicon.enableHardwareRayTracing = true;
  config.appleSilicon.thermalAdaptiveScaling = true;
}

export function configurePipeline(pipeline: PipelineConfig): void {
  const skyViewLut = pipeline
    .createTexture("sky_view_lut")
    .format(Format.RGBA16F)
    .size(192, 96)
    .storage(StorageHint.Persistent)
    .build();

  const skyReflLut = pipeline
    .createTexture("sky_refl_lut")
    .format(Format.RGBA16F)
    .size(192, 96)
    .storage(StorageHint.Persistent)
    .build();

  const cloudsQres = pipeline
    .createTexture("clouds_qres")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGiRaw = pipeline
    .createTexture("meteor_rt_gi_raw")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtReflectRaw = pipeline
    .createTexture("meteor_rt_reflect_raw")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtReflectTemporal = pipeline
    .createTexture("meteor_rt_reflect_temporal")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtReflectHistory = pipeline
    .createTexture("meteor_rt_reflect_history")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGiTemporal = pipeline
    .createTexture("meteor_rt_gi_temporal")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGiHistory = pipeline
    .createTexture("meteor_rt_gi_history")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGbufCurr = pipeline
    .createTexture("meteor_rt_gbuf_curr")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGbufHistory = pipeline
    .createTexture("meteor_rt_gbuf_history")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGiStep1 = pipeline
    .createTexture("meteor_rt_gi_step1")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGiStep2 = pipeline
    .createTexture("meteor_rt_gi_step2")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtGiStep3 = pipeline
    .createTexture("meteor_rt_gi_step3")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtSunRaw = pipeline
    .createTexture("meteor_rt_sun_raw")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtSunTemporal = pipeline
    .createTexture("meteor_rt_sun_temporal")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtSunHistory = pipeline
    .createTexture("meteor_rt_sun_history")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtSunStep1 = pipeline
    .createTexture("meteor_rt_sun_step1")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const rtSunStep2 = pipeline
    .createTexture("meteor_rt_sun_step2")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const hdrLit = pipeline
    .createTexture("meteor_hdr_lit")
    .format(Format.RG11B10F)
    .scale(1.0)
    .storage(StorageHint.AutoTileOptimal)
    .build();

  const godraysShaft = pipeline
    .createTexture("meteor_godrays_shaft")
    .format(Format.RGBA16F)
    .scale(0.25)
    .storage(StorageHint.Persistent)
    .build();

  const bloomHalf = pipeline
    .createTexture("meteor_bloom_half")
    .format(Format.RG11B10F)
    .scale(0.25)
    .storage(StorageHint.Persistent)
    .build();

  const bloomEighth = pipeline
    .createTexture("meteor_bloom_eighth")
    .format(Format.RG11B10F)
    .scale(0.125)
    .storage(StorageHint.Persistent)
    .build();

  const bloom32 = pipeline
    .createTexture("meteor_bloom_32")
    .format(Format.RG11B10F)
    .scale(0.0625)
    .storage(StorageHint.Persistent)
    .build();

  const bloomCombined = pipeline
    .createTexture("meteor_bloom_combined")
    .format(Format.RG11B10F)
    .scale(0.25)
    .storage(StorageHint.Persistent)
    .build();

  pipeline
    .createCommandList("DEFERRED")
    .fullscreenPass({
      name: "meteor_sky_lut",
      shader: "shaders/sky_lut.slang",
      entry: "fsSkyLut",
      reads: [],
      writes: [skyViewLut, skyReflLut],
    })
    .fullscreenPass({
      name: "meteor_clouds_qres",
      shader: "shaders/clouds_qres.slang",
      entry: "fsCloudsQres",
      reads: [pipeline.mainDepthTex],
      writes: [cloudsQres],
      samplesNeighbors: true,
    })
    .computeDispatch({
      name: "meteor_rt_pathtrace",
      shader: "shaders/rt_pathtrace.slang",
      entry: "csMeteorRayTrace",
      workgroupSize: [8, 4, 1],
      reads: [pipeline.builtinSceneColor, pipeline.mainDepthTex, skyViewLut, skyReflLut],
      writes: [rtGiRaw, rtReflectRaw, rtSunRaw, rtGbufCurr],
      bindRayTracingScene: true,
    })
    .fullscreenPass({
      name: "meteor_rt_temporal",
      shader: "shaders/rt_temporal.slang",
      entry: "fsRtTemporal",
      reads: [rtGiRaw, rtGiHistory, rtGbufHistory, rtSunRaw, rtSunHistory, rtGbufCurr],
      writes: [rtGiTemporal, rtSunTemporal],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_rt_atrous_1",
      shader: "shaders/rt_atrous_1.slang",
      entry: "fsRtAtrous1",
      reads: [rtGiTemporal, rtGbufCurr, rtSunTemporal],
      writes: [rtGiStep1, rtSunStep1],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_rt_atrous_2",
      shader: "shaders/rt_atrous_2.slang",
      entry: "fsRtAtrous2",
      reads: [rtGiStep1, rtGbufCurr, rtSunStep1],
      writes: [rtGiStep2, rtSunStep2],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_rt_atrous_3",
      shader: "shaders/rt_atrous_3.slang",
      entry: "fsRtAtrous3",
      reads: [rtGiStep2, rtGbufCurr],
      writes: [rtGiStep3],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_rt_reflect_temporal",
      shader: "shaders/rt_reflect_temporal.slang",
      entry: "fsRtReflectTemporal",
      reads: [rtReflectRaw, rtReflectHistory, rtGbufHistory, rtGbufCurr],
      writes: [rtReflectTemporal],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_rt_world_composite",
      shader: "shaders/rt_world_composite.slang",
      entry: "fsRtWorldComposite",
      reads: [
        pipeline.builtinSceneColor,
        pipeline.mainDepthTex,
        rtGiStep3,
        rtReflectTemporal,
        rtSunStep2,
        skyViewLut,
        skyReflLut,
        cloudsQres,
        rtGbufCurr,
        pipeline.hasCapability("entityShadowMap")
          ? pipeline.builtinEntityShadowMap
          : pipeline.builtinShadowMap,
      ],
      writes: [hdrLit],
    });

  pipeline
    .createCommandList("POST_TRANSLUCENT")
    .fullscreenPass({
      name: "meteor_volumetric_godrays",
      shader: "shaders/volumetric_godrays.slang",
      entry: "fsVolumetricGodrays",
      reads: [pipeline.mainDepthTex, cloudsQres],
      writes: [godraysShaft],
      samplesNeighbors: true,
    });

  pipeline
    .createCommandList("FINAL")
    .fullscreenPass({
      name: "meteor_bloom_down_half",
      shader: "shaders/bloom_downsample.slang",
      entry: "fsBloomDownsample",
      reads: [hdrLit, pipeline.mainDepthTex],
      writes: [bloomHalf],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_bloom_down_eighth",
      shader: "shaders/bloom_down_mip.slang",
      entry: "fsBloomDownMip",
      reads: [bloomHalf],
      writes: [bloomEighth],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_bloom_down_32",
      shader: "shaders/bloom_down_mip.slang",
      entry: "fsBloomDownMip",
      reads: [bloomEighth],
      writes: [bloom32],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_bloom_upsample",
      shader: "shaders/bloom_blur.slang",
      entry: "fsBloomBlur",
      reads: [bloomHalf, bloomEighth, bloom32],
      writes: [bloomCombined],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_final_tonemap",
      shader: "shaders/final_tonemap.slang",
      entry: "fsFinalTonemap",
      reads: [hdrLit, bloomCombined, godraysShaft, pipeline.mainDepthTex],
      writes: [pipeline.builtinSceneColor],
    })
    .present(pipeline.builtinSceneColor);
}
