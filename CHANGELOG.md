# Changelog

All notable changes to **Meteor Shader** (`Meteor Dusk` & `Meteor Zenith`) are documented here.

## [0.1.0-beta.2] - 2026-12-09

Synchronized with **Metality Engine `v0.1.0-beta.2`** (`Shader Platform ABI v2`, `"shaderAbi": 2`, `"engineMinVersion": "0.1.0-beta.2"`).

### Meteor Dusk (`meteor-dusk-0.1.0-beta.2.zip`)
- **Full ABI v2 Migration**: Migrated all shader passes and `pack.ts` to `metality_*` ABI v2 intrinsics and `pipeline.hasCapability("entityShadowMap")` with zero direct engine buffer offset indexing.
- **Tone, Exposure & Shadow Polish**: Balanced overall brightness/exposure, softened harsh contrast, eliminated floor/wall shadow stripes and item-frame map cyan blowout, fixed altitude-drop shadow shifts and stacked-shadow darkening.
- **Reflections & Performance**: Fixed far-distance reflection cutoffs and wax-like glass transitions; major Apple Silicon performance improvements (`3024×1842` HIGH **171.1 FPS**, ULTRA **143.7 FPS**, 4K UHD **135.6 FPS** on M4 Max).

### Meteor Zenith (`meteor-zenith-0.1.0-beta.2.zip`)
- **Full ABI v2 Migration**: Migrated all RT/composite passes and `pack.ts` to `metality_*` ABI v2 intrinsics while keeping `shaders/lib/` 100% byte-identical with Meteor Dusk.
- **RT Reflections & Stability**: Fixed glass diagonal split artifacts, angle-dependent reflection dropouts, jump white-ghosting, and fluid-entry shader stutter; improved M4 Max performance (`3200×1800` ULTRA Day **79.1 FPS**, Cave **66.0 FPS**).

## [0.1.0-beta.1] - 2026-11-25

First public beta release synchronized with **Metality Engine `v0.1.0-beta.1`**.

### Meteor Dusk (`meteor-dusk-0.1.0-beta.1.zip`)
- 2-cascade texel-snapped PCSS shadows, screen-space contact shadows, multi-direction GTAO + SSGI, and hierarchical SSR.
- Full-resolution (`1.0x`) crisp entity sun shadows while keeping terrain shadows soft.
- Analytical soft-penumbra point-light shadows and smooth falloff for torches, lava, and glow lichen (with cave lava-fall flicker eliminated).
- Under-roof voxel sky-openness & cave sun-leak guards for dark sealed rooms and deep caves.

### Meteor Zenith (`meteor-zenith-0.1.0-beta.1.zip`)
- Metal Hardware BVH ray tracing on Apple M3–M5 (`512x128x512` voxel DDA fallback on M1–M2) with 1-bounce colored GI and temporal/À-Trous denoising.
- 3D ray-traced water refraction, caustics, and reflections, plus deep-water attenuation on all profiles (`LOW`–`ULTRA`).

### Shared Core Aesthetics (`Meteor Dusk` & `Meteor Zenith`)
- `RGBA16F` sky & volumetric godray pipeline with FP32 AgX tonemapping (zero sun banding or thin-glass godray glitches).
- Balanced daytime sun & nighttime moon lighting with soft cloud occlusion.
- Full-resolution (`1.0x`) Milky Way, northern aurora, and moonlit clouds.
