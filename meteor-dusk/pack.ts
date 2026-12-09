import {
  Format,
  PipelineConfig,
  RendererConfig,
  StorageHint,
  defineOption,
  defineProfile,
} from "../../sdk/src/index";

/**
 * Meteor Dusk — Ultra-Fast Stylized Apple Silicon Raster Pipeline (11 Passes, Zero Voxel Raytracing)
 * Lush Meteor atmosphere with Hardware CSM Shadows, L2 Heightmap Sky Openness, Fast 4-Tap Guarded
 * Radial Point Lights, 2-Tap Depth AO, 1-Pass Edge-Aware Blur, Fast SSR, Clouds, Godrays & Water.
 */
defineOption("BLOOM_STRENGTH", 0.88, [0.25, 0.50, 0.88, 1.10, 1.35], true, "PostProcessing");
defineOption("BLOOM_THRESHOLD", 1.28, [1.00, 1.15, 1.28, 1.50, 1.85], true, "PostProcessing");
defineOption("EXPOSURE", 0.90, [0.70, 0.82, 0.90, 1.00, 1.15], true, "ColorGrading");
defineOption("CONTRAST", 1.04, [0.88, 0.96, 1.04, 1.12, 1.24], true, "ColorGrading");
defineOption("SATURATION", 1.03, [0.85, 0.95, 1.03, 1.10, 1.24], true, "ColorGrading");
defineOption("HIGHLIGHT_BOOST", 1.05, [0.85, 0.96, 1.05, 1.15, 1.30], true, "Lighting");
defineOption("SHADOW_DEPTH", 0.94, [0.82, 0.90, 0.94, 1.02, 1.15], true, "Lighting");
defineOption("EMISSIVE_INTENSITY", 1.22, [0.65, 0.95, 1.22, 1.45, 1.85], true, "Lighting");
defineOption("ATMOS_HAZE", 0.74, [0.25, 0.55, 0.74, 1.00, 1.35], true, "Atmosphere");
defineOption("GODRAY_STRENGTH", 0.95, [0.0, 0.65, 0.95, 1.20, 1.55], true, "Atmosphere");
defineOption("WATER_CLARITY", 1.0, [0.5, 0.8, 1.0, 1.3, 1.6], true, "Water");
defineOption("WATER_WAVE_HEIGHT", 1.15, [0.4, 0.8, 1.15, 1.5, 2.0], true, "Water");
defineOption("WATER_RIPPLE_STRENGTH", 1.15, [0.0, 0.6, 1.15, 1.5, 2.0], true, "Water");
defineOption("SPECULAR_STRENGTH", 1.15, [0.4, 0.8, 1.15, 1.5, 2.0], true, "PBR");
defineOption("REFLECTION_STRENGTH", 1.10, [0.0, 0.4, 0.8, 1.10, 1.4, 1.8], true, "PBR");
defineOption("SHADOW_QUALITY", 1.0, [0.5, 0.85, 1.0, 1.5, 2.0], true, "Shadows");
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
  BLOOM_THRESHOLD: "1.70",
  EXPOSURE: "0.94",
  CONTRAST: "1.00",
  SATURATION: "1.02",
  HIGHLIGHT_BOOST: "1.00",
  SHADOW_DEPTH: "0.94",
  EMISSIVE_INTENSITY: "1.05",
  ATMOS_HAZE: "0.52",
  GODRAY_STRENGTH: "0.0",
  WATER_CLARITY: "0.90",
  WATER_WAVE_HEIGHT: "0.80",
  WATER_RIPPLE_STRENGTH: "0.0",
  SPECULAR_STRENGTH: "0.40",
  REFLECTION_STRENGTH: "0.0",
  SHADOW_QUALITY: "0.5",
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
  BLOOM_THRESHOLD: "1.62",
  EXPOSURE: "0.94",
  CONTRAST: "1.03",
  SATURATION: "1.06",
  HIGHLIGHT_BOOST: "1.00",
  SHADOW_DEPTH: "0.95",
  EMISSIVE_INTENSITY: "1.12",
  ATMOS_HAZE: "0.70",
  GODRAY_STRENGTH: "0.85",
  WATER_CLARITY: "1.00",
  WATER_WAVE_HEIGHT: "1.05",
  WATER_RIPPLE_STRENGTH: "1.00",
  SPECULAR_STRENGTH: "0.90",
  REFLECTION_STRENGTH: "0.80",
  SHADOW_QUALITY: "0.85",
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
  BLOOM_STRENGTH: "0.88",
  BLOOM_THRESHOLD: "1.26",
  EXPOSURE: "0.90",
  CONTRAST: "1.04",
  SATURATION: "1.03",
  HIGHLIGHT_BOOST: "1.05",
  SHADOW_DEPTH: "0.94",
  EMISSIVE_INTENSITY: "1.22",
  ATMOS_HAZE: "0.74",
  GODRAY_STRENGTH: "0.98",
  WATER_CLARITY: "1.15",
  WATER_WAVE_HEIGHT: "1.25",
  WATER_RIPPLE_STRENGTH: "1.20",
  SPECULAR_STRENGTH: "1.25",
  REFLECTION_STRENGTH: "1.20",
  SHADOW_QUALITY: "1.0",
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
  BLOOM_STRENGTH: "0.92",
  BLOOM_THRESHOLD: "1.24",
  EXPOSURE: "0.90",
  CONTRAST: "1.05",
  SATURATION: "1.05",
  HIGHLIGHT_BOOST: "1.06",
  SHADOW_DEPTH: "0.95",
  EMISSIVE_INTENSITY: "1.26",
  ATMOS_HAZE: "0.78",
  GODRAY_STRENGTH: "1.08",
  WATER_CLARITY: "1.30",
  WATER_WAVE_HEIGHT: "1.35",
  WATER_RIPPLE_STRENGTH: "1.30",
  SPECULAR_STRENGTH: "1.35",
  REFLECTION_STRENGTH: "1.30",
  SHADOW_QUALITY: "1.5",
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
  config.shadow.resolution = 1280;
  config.shadow.cascades = 2;
  config.shadow.gpuDrivenCulling = true;

  config.appleSilicon.enableEDR = true;
  config.appleSilicon.enableHardwareRayTracing = false;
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

  const duskLightingRaw = pipeline
    .createTexture("dusk_lighting_raw")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const duskHalfGbuf = pipeline
    .createTexture("dusk_half_gbuf")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const duskLightingFiltered = pipeline
    .createTexture("dusk_lighting_filtered")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const duskReflRaw = pipeline
    .createTexture("dusk_refl_raw")
    .format(Format.RGBA16F)
    .scale(0.5)
    .storage(StorageHint.Persistent)
    .build();

  const hdrLit = pipeline
    .createTexture("dusk_hdr_lit")
    .format(Format.RG11B10F)
    .scale(1.0)
    .storage(StorageHint.AutoTileOptimal)
    .build();

  const godraysShaft = pipeline
    .createTexture("dusk_godrays_shaft")
    .format(Format.RGBA16F)
    .scale(0.25)
    .storage(StorageHint.Persistent)
    .build();

  const bloomHalf = pipeline
    .createTexture("dusk_bloom_half")
    .format(Format.RG11B10F)
    .scale(0.25)
    .storage(StorageHint.Persistent)
    .build();

  const bloomEighth = pipeline
    .createTexture("dusk_bloom_eighth")
    .format(Format.RG11B10F)
    .scale(0.125)
    .storage(StorageHint.Persistent)
    .build();

  const bloom32 = pipeline
    .createTexture("dusk_bloom_32")
    .format(Format.RG11B10F)
    .scale(0.0625)
    .storage(StorageHint.Persistent)
    .build();

  const bloomCombined = pipeline
    .createTexture("dusk_bloom_combined")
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
    .fullscreenPass({
      name: "meteor_dusk_shadow_ssgi",
      shader: "shaders/dusk_shadow_ssgi.slang",
      entry: "fsDuskShadowSsgi",
      reads: [pipeline.builtinSceneColor, pipeline.mainDepthTex, pipeline.builtinShadowMap],
      writes: [duskLightingRaw, duskHalfGbuf],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_dusk_lighting_blur",
      shader: "shaders/dusk_lighting_blur.slang",
      entry: "fsDuskLightingBlur",
      reads: [duskLightingRaw, duskHalfGbuf],
      writes: [duskLightingFiltered],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_dusk_ssr",
      shader: "shaders/dusk_ssr.slang",
      entry: "fsDuskSsr",
      reads: [pipeline.builtinSceneColor, pipeline.mainDepthTex, duskLightingFiltered, duskHalfGbuf, skyReflLut],
      writes: [duskReflRaw],
      samplesNeighbors: true,
    })
    .fullscreenPass({
      name: "meteor_dusk_world_composite",
      shader: "shaders/dusk_world_composite.slang",
      entry: "fsDuskWorldComposite",
      reads: [
        pipeline.builtinSceneColor,
        pipeline.mainDepthTex,
        duskLightingFiltered,
        duskReflRaw,
        skyViewLut,
        skyReflLut,
        cloudsQres,
        pipeline.builtinShadowMap,
        duskHalfGbuf,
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
