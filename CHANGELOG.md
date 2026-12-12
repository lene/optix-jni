# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- A scene with a curve keeps the nearest-hit path for its ambient-occlusion rays (lene/optix-jni#145).
  OptiX's built-in curve intersector does not report every hit under
  `OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT` that the same ray finds without it, so the first-hit
  path changed images: menger's "curve open 4-point" (radius 0.75) differed in 44 of 30,000
  pixels, a thin curve in 2. The other built-in primitives (sphere, triangle mesh, cylinder, cone,
  plane) render byte-identically on both paths; `OcclusionRayFlagsIdentitySuite` checks each.

## [0.5.12] - 2026-12-12

### Changed

- Ambient-occlusion rays are traced with `OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT` when every
  visible instance of the scene blocks all light, and keep `OPTIX_RAY_FLAG_NONE` (the nearest hit,
  the deterministic path of lene/optix-jni#121) as soon as one does not: a material alpha below
  1, an instance coverage below 1 (`setInstanceCoverage`), or a vertex alpha below 1 in a stride-12
  mesh. The decision is made on the host for every launch (`OcclusionRays.h`) and passed as the
  launch parameter `occlusion_terminate_on_first_hit`. With nothing to charge, every hit
  gives the same answer, so the first one ends the ray: images are byte-identical (lene/optix-jni#145).
  A custom-geometry intersection program (`registerCustomGeometry`) can read
  `optixGetRayFlags()` and return early on `OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT`; its
  hit programs still run for the accepted hit. Rays that go to a light (`traceShadowRay`) are
  unchanged. No public API change. The new launch parameter sits in the padding after
  `transparent_shadows_enabled`: no other field moved and `sizeof(BaseParams)` is unchanged, so a
  custom-geometry module built against the earlier headers keeps working (`optixLaunch` is an
  error only when it passes more bytes than a module's launch-parameter variable declares).
  Consequence for a third-party custom shadow program: if it attenuates by anything other than the
  instance's material alpha, coverage and mesh vertex alpha (what the decision reads), its result
  becomes order-dependent under the first-hit flag whenever the rest of the scene is opaque. Its
  transparency has to show in the instance's alpha, or the scene stays on the nearest-hit path.
  `updateCpuTriangleMeshAttributes` of a range can only turn the vertex-alpha check on, since the
  host keeps no copy of the other vertices; an update of the whole mesh recomputes it.

## [0.5.11] - 2026-12-11

### Added

- `OptiXRenderer.updateCpuTriangleMeshAttributes(slot, vertices, firstVertex, vertexCount,
  vertexStride)` replaces the vertex attributes of a range of a CPU-uploaded mesh (a per-vertex
  alpha or colour, normals, uvs) by copying them into the slot's existing device vertex buffer
  (lene/optix-jni#143). The GAS, the IAS and the device pointers the hit programs read stay as
  they are and nothing is allocated, where `updateCpuTriangleMesh` allocates a second copy of the
  mesh and builds a new GAS: on 13.7M triangles a transient of about 1950 MiB and a GAS build per
  call. Only the range crosses the JNI boundary, copied into a host buffer (0.3 ms for 2.6 MB)
  before the upload, so a caller that changes a small part of a large mesh pays for that part;
  the whole mesh is the range `0` to its vertex count.
  The vertex positions and the indices must be those the slot was uploaded with, because the GAS
  is not refitted. An invalid slot, a GPU-projected 4D mesh, a stride that is not the slot's, an
  empty range or one that leaves the mesh, and an array of another length throw
  `IllegalArgumentException` and leave the mesh unchanged. Rendering after the call equals a fresh
  build with the same data, pixel for pixel. Binary compatible: new methods only.

## [0.5.10] - 2026-12-07

### Added

- `OptiXRenderer.setCausticsIntensity(intensity)` scales the radiance of the caustics alone, so a
  scene can have more or less caustic than the physical one without changing the photon count
  (lene/menger#66, F69). It takes a factor in (0, 100] and throws `IllegalArgumentException`
  for anything else. The default 1 leaves the radiance untouched: renders that never call it are
  bit-identical to before. It is a setting of its own, kept across `setCaustics`, `disableCaustics`
  and `setCausticsConfig`, and forgotten, like every setting, by `reinitialize`. A binary-compatible
  addition: `CausticsConfig` in menger-common is unchanged.
- `OptiXRenderer.addNestedInstance(nodes, root, transform, material, textureIndex)`: a nested
  instance acceleration structure built from a DAG of distinct nodes, added as one top-level
  instance (lene/menger#210). A node is a `NestedNode.Leaf` (any uploaded mesh, so leaves may
  differ) or a `NestedNode.Inner` with one transform per child; nodes come children first. Each
  distinct node is built once, so a DAG with 42 nodes per level costs 42 sub-IASes per level, not
  20^level. The root may be 14 layers deep, like a recursive sponge's level. An invalid DAG is an
  `IllegalArgumentException` naming the problem, as is a leaf that is a projected 4D mesh: leaves
  must be static, as a refit every frame would leave the sub-IASes' bounds stale. Binary
  compatible: new methods and types only; `addRecursiveIASSpongeInstance` is unchanged.
- Triangle meshes accept vertex stride 12, `pos(3) normal(3) uv(2) r g b a`: a per-vertex RGBA,
  interpolated barycentrically, that multiplies the material's colour (after the texture lookup)
  and alpha (lene/menger#192). Alpha 0 is transparent, 1 opaque. It applies to the camera
  shading and the shadow rays; a caustic photon crossing a glass face is tinted by it and has its
  absorption scaled by the alpha (it is not faded). It is for static and CPU meshes, including
  leaves of a nested instance; 4D meshes projected on the GPU stay stride 8. A stride-8 mesh
  renders bit-identically to before (verified by the SHA of a render against the build without
  stride 12); strides 6 and 9 run the same expressions as before (checked by reading, not by a
  render). Any other stride is still rejected. The public `addTriangleMesh(TriangleMeshData)`
  takes it with menger-common 0.4.2, whose `TriangleMeshData` accepts stride 12 and builds such a
  mesh with `TriangleMeshData.withColours(mesh, rgba)`.

### Changed

- The menger-common dependency is 0.4.2 (it was 0.4.1) (lene/menger#192).

### Fixed

- Caustics now show with denoising on (lene/optix-jni#140). The denoise path accumulates and
  denoises a linear colour buffer that only the primary pass wrote, and builds the final image
  from it, so the caustic pass's addition to the image was thrown away: a denoised render had no
  caustics, and `setCausticsIntensity` changed nothing. The caustic radiance pass now adds the
  caustic to that buffer as well, once per frame and tone mapped once, like the image. Renders
  without denoising are unchanged.

## [0.5.9] - 2026-11-29

### Changed

- MiMa compares the build against the last release before its own version (the highest version
  tag other than the one being built), not a fixed 0.4.11 (lene/menger-common#32).

### Fixed

- A dispersive material no longer settles to a flat orange-brown (lene/optix-jni#126). Each ray of
  a dispersive material carries one wavelength and is multiplied by that wavelength's colour, and
  those colours have to average to white over the visible range. They averaged to (1.76, 0.95,
  0.70), and a ray that entered and left a solid was multiplied by its wavelength's colour twice,
  once at each interface, which does not average to white either. Each channel of the wavelength
  colour is now divided by its mean over [380, 730] nm, so the mean is (1, 1, 1) and the
  wavelength-to-wavelength differences, the colour fringes, are unchanged. The first dispersive
  refraction on a path applies the colour, once. A dispersive glass sphere in front of a grey
  background rendered at 2.7 times the red and 1.3 times the blue of the same sphere in plain
  glass after 32 accumulated frames; it is now within 1 % in every channel.
  Limit: the renderer clamps each colour to 8 bits, and the colour of a single wavelength peaks at
  about 8 times its mean, so the mean is white only on a dim background. The share of the mean
  that survives the clamp, per channel (red, green, blue), by the brightness of what the glass
  refracts (linear grey): 0.12: 1.00, 1.00, 1.00; 0.30: 0.93, 0.89, 0.70; 0.60: 0.61, 0.57, 0.43;
  0.90: 0.45, 0.41, 0.31; 1.00: 0.42, 0.38, 0.28. In front of a bright background a dispersive
  sphere is still 40 to 60 % too dark and shifted towards orange. Antialiasing sample rays, the
  continuation rays through fully transparent surfaces and through coverage-transparent
  surfaces, and the final bailout ray now carry the pixel's wavelength (they traced with fewer
  payload values than the pipeline has, and lost it), the camera path draws its wavelengths at
  the middle of 350 one-nanometre bins so that it averages to white as exactly as the photon
  path, and the tinted colour is rounded, not truncated, to the 8-bit level.

## [0.5.8] - 2026-11-20

### Fixed

- optix-jni now works with menger-common 0.4.1 (lene/menger#196). menger-common 0.4.1 removed
  `RenderConfig.shadows` (shadows are always on in menger), but `setRenderConfig` still read it, so
  any render that applied a `RenderConfig` failed with `NoSuchMethodError` once menger-common 0.4.1
  was on the classpath. optix-jni is now built against menger-common 0.4.1 (it was 0.1.4), and
  `setRenderConfig` no longer touches shadows: they stay on unless `setShadows(false)` turns them
  off. With menger-common before 0.4.1, a `RenderConfig(shadows = false)` therefore no longer turns
  shadows off; call `setShadows(false)` instead.

## [0.5.7] - 2026-11-19

### Fixed

- A glass surface is no longer darkened by the retention of the glass shadow (lene/optix-jni#132).
  0.5.6 charged every shadow ray to a light, caustics off, that crosses glass 0.6 of the light
  that stays in the shadow, whatever the ray started on. A glass surface that is shaded by direct
  light (a glass sponge's walls where the ray depth runs out, the bailout bounce; a cylinder, which
  is shaded as a solid whatever its material) shadowed its neighbours' walls, so a glass sponge's
  direct-light shading turned flat grey (the tesseract-sponge of level 1.5 in glass, 400x300: 35,527
  pixels changed by more than 16 levels from 0.5.5 to 0.5.6). The retention was measured against a
  diffuse floor, and pbrt's glass has no direct-light term at all. A shadow ray that starts on
  glass (refractive, not opaque, not a thin film: the test the occluder uses) now casts and
  receives the shadow it did in 0.5.5: no retention, the alpha opacity of the glass in its way with
  plain shadows and its Fresnel and absorption losses with transparent shadows. Every other
  surface (opaque of any IOR, metals, non-refractive tints, thin films) keeps the 0.5.6 shadow, so
  the shadow on a diffuse floor does not change.

## [0.5.6] - 2026-11-19

### Fixed

- Caustics at 1080p and above no longer drop the hit points past a fixed 2,000,000
  (lene/optix-jni#129). The hit-point buffer held 2,000,000 hit points, fewer than the 2,073,600
  pixels of a 1080p frame (8.3 million at 4K): in a frame where every pixel hits a diffuse surface
  the last pixels got no caustics and the renderer logged "exceeds MAX_HIT_POINTS". The hit-point
  pass takes at most one slot per pixel (antialiasing takes none), so the buffer now holds
  width x height hit points, reallocated when the resolution changes: 149 MB at 1080p, 597 MB at 4K
  (72 bytes per hit point), and less than before below 2,000,000 pixels. Images under the old limit
  do not change. The new `getHitPointStats` returns a `HitPointStats(collected, dropped)`: the hit
  points that got a slot and those that found the buffer full. The buffer of sorted hit point
  indices grows with the hit points above 4096x4096 pixels (it was sized by the 256^3 grid cells,
  which a frame with more pixels than that would have overrun). The C++ constant
  `RayTracingConstants::MAX_HIT_POINTS` is gone.

### Changed

- With caustics off, the shadow of a refractive object (IOR above 1.05) is the physical one, not
  the straight line's (lene/optix-jni#132). A shadow ray let 0.97 of the light an opaque level-2
  glass sponge blocks through (plain shadows) or 0.65 (transparent shadows) where pbrt-v4 returns
  0.39 into the shadow footprint, because the light glass bends away landed in the shadow anyway.
  A shadow ray to a light now passes refractive objects (plain shadows too: the any-hit programs of
  spheres and triangle meshes) and is charged their Fresnel and absorption losses, the transparent
  shadows model, and once `GlassShadowConstants::RETENTION` = 0.6 of what is left: the share that
  stays in the shadow; the rest was bent out of it, where only photons could say where it lands.
  The constant is measured, not derived, and fixed (accepted by the user 2026-11-19; for lenses use caustics): pbrt returns 0.60 and 0.59 of the straight line's light
  into the footprint of a level-2 sponge and a cube (0.82 for a sphere, which focuses the light:
  its shadow depends on how far the floor is from the focus, 0.08 to 0.82, and no constant fits).
  With caustics on nothing changes (the shadow to the photon light stays opaque, other lights and
  ambient occlusion keep their shadows); ambient occlusion and image-based light keep their
  transparent shadows; cones, cylinders and curves of glass are not covered yet. A flat glass
  slab, which bends nothing out of its footprint, gets too dark a shadow without caustics (0.54
  where Fresnel allows 0.9).

## [0.5.5] - 2026-11-17

### Fixed

- A partly present triangle instance (`setInstanceCoverage`) no longer hides what lies behind it
  from a shadow ray when transparent shadows are off. The ray stopped at the instance, charged it
  its coverage, and never tested the geometry behind: the fading hole caps of a fractional sponge
  let light through the tunnel walls behind them, and the floor shadow was speckled (menger#57).
  The ray now passes the instance, charged its coverage on either face, and goes on.
- Caustics returned about a third of the light a refractive object blocks and counted the rest
  twice (lene/menger#150). Three causes, each measured (a flat glass slab must return the share
  its Fresnel loss leaves, 0.9; a level-2 sponge against pbrt-v4):
  - With caustics on, the direct shadow of the light the photons come from let most of its light
    through a refractive object (alpha 0.1 for the glass preset), and the photons carried it again.
    That shadow is now opaque for every object with an IOR above 1.05; a non-refractive transparent
    object, a second light, ambient occlusion and image-based light keep their transparent shadow.
  - The caustic was shaded as a Lambertian `albedo / pi * E`, but the direct light is shaded
    `albedo * I * cos(theta) * 0.7` (no `1/pi`, the 0.7 the share of direct light), so every
    caustic was `1 / (pi * 0.7) = 0.45` of the light it stands for. It is `albedo * 0.7 * E` now (1
    instead of 0.7 under image-based lighting). Every caustic is about 2.2 times brighter.
  - A photon was cut off after ten surface interactions; a ray through a level-2 sponge crosses up
    to twelve walls, and 12.5% of the photons that hit it never reached the floor. The limit is 64.

### Added

- `CausticsFlatGlassSuite`: the light a flat glass slab returns to the floor, with the photons
  nearly off, with them on, and through six stacked slabs.

## [0.5.4] - 2026-11-16

### Fixed

- Caustics aim photons at each triangle-mesh instance's own bounds (optix-jni#63). Every instance
  used to be aimed at the bounds of the most recently uploaded mesh, under its own transform, so
  in a scene with two meshes the first got the second's target; and the bounds never followed new
  vertices, so an animated 4D object (`updateMesh4DProjection` every frame) or a replaced mesh
  (`updateCpuTriangleMesh`) kept the target of its first upload. A refractive cylinder no longer
  counts toward the per-instance target limit (it never had a target of its own).

### Added

- `OptiXTestHooks.causticTargets(renderer)`: the spheres caustics aim photons at, as the next
  render computes them, for tests.

### Security

- The native build pins stb_image to a commit (`9600522`, stb_image v2.32) instead of fetching
  upstream `master`, so every build and every published artifact compiles the same reviewed image
  loader; googletest's release archive is checked against its SHA-256 (optix-jni#119).

## [0.5.3] - 2026-11-15

### Added

- `OptiXRenderer.setIBLSunExclusion(directionToSun, halfAngleDegrees)` and `clearIBLSunExclusion()`
  leave the sun out of image-based lighting. The env-map texels within the cone count as black for
  the lighting: the importance sampler never draws them (its tables are built without them and its
  probabilities renormalised over the rest) and the cosine-weighted strategy reads no radiance
  there, so the two strategies still combine without bias. The background, reflections and
  refractions still show the sun. This is for a scene that lights the sun with a directional light
  of the sun's measured strength: without the exclusion the sun would be counted twice, once as the
  light and once as a few env texels. Off by default, and an off exclusion changes nothing. Setting
  it after the env map is loaded rebuilds the sampling tables from the texture on the device, so
  no host copy of the env map (537 MB at 8k) is kept.

- `envmap.EnvMapSun.measure(path)` measures the sun of an equirectangular `.hdr` environment map
  without a GPU or the native library, so a tool that cannot load the renderer (menger's scene
  validator, in a sandbox) can light a scene's sun by a directional light. It returns the direction
  to the sun (the luminance centroid of the brightest 0.01 % of the texels), the half-angle of the
  cone that holds it (the smallest of 0.5, 1, 2 and 4 degrees at which doubling adds less than
  0.5 % of the sun's irradiance), the per-channel irradiance `sum L cos dw` over that cone, the
  intensity of the directional light that matches it (`max(irradiance) / pi`, because IBL returns
  `albedo * E / pi`), its colour, and the share of the map's power in the cone. A map with no
  distinct sun (black, or equal everywhere) is rejected. `envmap.RadianceHdr` is the pure-JVM
  Radiance RGBE reader underneath (run-length encoded and flat scanlines); it decodes the Kiara
  4k maps bit for bit as the native loader (stb_image) does, which uses `(mantissa + 0.5) *
  2^(exponent - 136)`, so directions and irradiances agree with what the renderer shows.

### Changed

- Image-based lighting is physically scaled: a Lambertian surface of albedo `a` returns `a * E / pi`
  (E the irradiance of the env map), so a matte surface under a uniform env of radiance `L` returns
  `a * L`, as bright as the env map it faces and the background it is drawn against. It used to
  return `a * E`, pi times too much, so every IBL-lit surface was about 3.14 times too bright
  against its own background; the factor was not noticed while the surfaces were lit mostly by a
  constant ambient fill. **IBL scenes get darker by a factor pi** (IBL off is unchanged). A
  directional light's convention (`intensity * cos`) is unchanged.

- Image-based lighting is far less noisy under a bright, low sun (optix-jni#112). Each IBL sample
  now takes two candidate directions, one drawn from the env map by luminance as before and one
  cosine-weighted about the surface normal, and combines them with the balance heuristic of
  multiple importance sampling (each candidate contributes `L cos / (pdf_env + pdf_cosine)`). The
  estimate stays unbiased and its mean is unchanged. The luminance sampling alone sent most samples
  to the sun (79 % of the Kiara sunrise's power) where a horizontal surface sees it at cos 0.07,
  and left the sky, which lights the surface, to rare large-weight samples. On a test env with the
  same share of power in a sun 4 to 7 degrees above the horizon the variance of the pixel falls by
  a factor of 60 at the same sample count. **Cost:** two shadow rays per IBL sample instead of one
  (none for a candidate that sees no light). Rendering differs from 0.5.2 in the noise pattern, not
  in brightness.

- With image-based lighting on there is no constant ambient fill and no blend factor. The 0.3
  ambient fill (an occlusion-weighted fill by default, with its occlusion rays) and the 0.7 factor
  on lights, IBL and highlights exist to approximate a sky that is not there; with an environment
  map the sky is the light. Under IBL a surface gets its lights and the environment at full
  strength, a surface the environment does not light is black, and no ambient occlusion rays are
  traced for it (a render that does not use IBL, or whose env map did not load, is **pixel
  identical to before**: ambient 0.3 plus 0.7 times the direct light). **IBL scenes change**: a
  directional light is 1/0.7 stronger, the 0.3 floor is gone, and the highlight of a glossy
  surface is 1/0.7 stronger. `setAmbient` has no effect while IBL is on.

- A scene's tone mapping covers the whole image (optix-jni#112). It used to apply only to the
  environment-map background and to caustics: a surface lit above 1, say by a sun in an HDR env
  map, clipped to pure white next to a tone-mapped background. Now a lit surface is tone mapped,
  too, at the point where its radiance becomes a display value, so a Reinhard or ACES scene keeps
  the gradient of a bright surface. The background and the caustics are mapped as before, each
  once; **with the denoiser on, the background used to be mapped twice (the final conversion
  mapped the frame again) and is now mapped once**, so it is brighter than it was. Renders without
  tone mapping are bit-for-bit unchanged. Limits: the colours passed between shaders are 8-bit
  display values, so a reflection or refraction carries the mapped colour of what it saw, an
  accumulated frame is the average of mapped frames, the denoiser sees mapped values, and a
  caustic is mapped by itself and added; a float HDR film (backlog F-HDR-FILM) would map the sum
  once after the average and the denoiser.

### Fixed

- Image-based lighting under-lit smooth environments (optix-jni#112). Each importance-sampled env
  direction was weighted by a one-sample MIS factor `pdf_env^2 / (pdf_env^2 + pdf_bsdf^2)` although
  no BSDF sample is ever taken, so the estimate was biased low wherever the env's pdf is small
  against the cosine lobe's: a uniform env lit a matte sphere with 0.177 of its irradiance, a sky
  over black ground with 0.37 (top region), and the dim part of a sunset (the underside of a sphere
  lit by `rogland_sunset_2k.hdr`) with 1/30 of it. A small bright patch (a sun) was unaffected, its
  factor being 0.998. The estimate is now the plain importance-sampling estimator
  `L * cos / pdf_env`, which is unbiased. **IBL scenes with a smooth environment get brighter.**
  The convention is unchanged by this fix: IBL adds the irradiance `E = integral of L cos dw` (no
  1/pi, as for a directional light's `intensity * cos`). It changes later in this release, see
  Changed.

## [0.5.2] - 2026-11-14

**Note:** 0.5.1 is defective — use 0.5.2.

### Fixed

- Ambient occlusion no longer depends on the order the acceleration structure is traversed
  (optix-jni#121). Its occlusion rays were traced with `TERMINATE_ON_FIRST_HIT`, so they ended at
  the first opaque hit traversal met rather than the nearest, and the transparent hits charged by
  then depended on how the IAS was built: a scene with transparent (film) geometry moved in place
  (refitted IAS) rendered differently from the same scene built fresh. They are now traced like the
  light shadow rays. Cost on a 640x480 test scene with ambient occlusion on: unchanged ray count,
  frame time within about 3 %.

## [0.5.1] - 2026-11-14

### Added

- `OptiXTestHooks.failNextDeviceAllocations(renderer, n)` (tests only): the n-th device allocation
  from now on fails once with a plain `OptiXException`, as if the GPU were out of memory (`n = 1` is
  the next one, `0` disarms). It counts every allocation made through `CudaBuffer::allocate` (the
  image, denoise, caustics, params, stats and denoiser buffers, and any other `CudaBuffer`), the
  mesh-update and IAS-rebuild buffers, and the temp and output buffers of a triangle-mesh GAS build,
  and nothing else; a test that fixes `n` depends on the allocations of the path it exercises.
  Thrown before any CUDA call, so it never latches the context as lost. The counter is process-wide.
- `AmbientModel` and `OptiXRenderer.setAmbient(model)` (optix-jni#106): how the ambient fill (0.3
  times the colour) that every surface gets is computed.
  - `AmbientModel.Occlusion(samples = 16, radius = Float.PositiveInfinity)`, the default,
    weights the fill by ambient occlusion: the share of cosine-weighted hemisphere rays from the
    hit that escape within `radius`. Samples are stratified over a grid (4x4 for 16; a
    prime count has one column, so the elevation follows a golden-ratio sequence) shifted at
    random per hit, decorrelated across pixels, antialiasing subsamples and accumulation
    frames, and the same every time the same frame is rendered. `samples` is 1 to 64 and `radius`
    at least 0.01 (infinity: every occluder counts, at any distance); an out-of-range value is
    rejected with an `IllegalArgumentException` naming the value and the range.
  - `AmbientModel.Constant` keeps the old fill; a render with it is byte-identical to the build before
    this change (b13c283, which already has #105's highlights, so Plastic differs from 0.5.0), checked
    on a sponge, a backlit sponge and a glass/gold/cylinder scene by `AmbientOcclusionSuite`
    (on the GPU of the committed references).
  - Occlusion rays are shadow-type rays: a transparent occluder darkens by its shadow
    attenuation, not fully. They count in `RayStats.totalRays` but not in `shadowRays`.
  - Checks: an open floor gets exactly the constant fill; the floor of a square shaft gets the
    analytic cosine-weighted visibility (0.2394 rendered against 0.2386); the per-pixel factor
    on a level-1 sponge on a floor matches pbrt-v4's `ambientocclusion` integrator (mean absolute
    error 0.0135, 95th percentile 0.034, bias -0.002; twin scene and reference in
    `test-resources/ambient-occlusion-pbrt/`).

### Fixed

- A failed device allocation no longer poisons the renderer (optix-jni#96, #87, #81). Buffers that
  are in use are replaced allocate-first, and a size is asked of the buffer, never cached:
  - Image, denoise and caustics buffers (#96, High): after a failed allocation the next render
    at the old size skipped the allocation (the cached size said "allocated") and launched with a
    null image pointer; the illegal address latched the CUDA context as lost, so every later call
    in the process threw `OptiXContextLostException`. The three cached sizes are gone; each buffer
    is checked against its own size, so the next call allocates again.
  - Denoiser (#96): a failure between reallocating the state buffer and `optixDenoiserSetup`
    left the old setup size in place, and a later request at or below it denoised with a state
    buffer that was never set up. The setup size is reset first and set after the setup succeeded.
  - `updateCpuTriangleMesh` (#87): it freed the slot's vertex and index buffers before allocating
    new ones, so a failure left the IAS materials pointing at freed memory, and a failing GAS build
    left the slot with a freed GAS and stale handles. The new buffers are uploaded and the new GAS
    is built from them first; vertices, indices and GAS are then swapped in together.
    `buildTriangleMeshGAS` builds before it frees the old GAS.
  - `buildIAS` full rebuild (#81): it freed the live IAS before building the new one. The
    replacement is now built into guarded locals and swapped in after the build succeeded.
- Image-based lighting lights from the azimuth the background shows (optix-jni#112): the IBL
  sampler turned a texel's u back into azimuth 2*pi*u while the background maps
  u = 0.5 + atan2(z, x) / 2pi, so IBL was rotated by 180 degrees against the visible sky. Both now
  share `EnvMapMapping.h`. Every IBL render changes; menger's IBL reference images move at its
  next pin bump (menger-toplevel#115).
- The holes of a Menger sponge show (optix-jni#106): a surface the lights miss got the same
  constant fill as the inside of a cavity, so an unlit face and a hole were identical under the
  default light and when backlit. With the default occlusion ambient, a hole is darker than the
  face around it.
- An opaque dielectric's `specular` and `roughness` take effect (optix-jni#105): each direct
  light leaves a highlight on it. Plastic rendered pixel-identical to Matte, and flat faces had
  no highlight.
  - Model: a GGX microfacet lobe (Cook-Torrance, height-correlated Smith visibility) with plain
    Schlick Fresnel, normal-incidence reflectance `F0 = 0.08 * specular` (Disney) and GGX alpha
    `roughness`². The highlight is untinted and follows the light's shadow; on a double-sided
    plane it shows only where viewer and light are on the same side. `specular` 0 gives none, so
    Matte renders exactly as before.
  - Scope: every primitive shades through it (sphere, triangle mesh, cylinder, cone, curve, plane
    instance, legacy plane), as does a triangle-mesh face faded by a non-refractive alpha
    (Parchment) before it is blended. Metals, refractive and transparent materials (including
    their depth and nesting fallbacks), ambient and IBL light, and the caustics photon pass are
    unchanged.
- A cylinder receives shadows. Its diffuse shading skipped shadow rays, documented as a guard
  against recursion, but a shadow ray never recurses and `TraceDepth` keeps a nesting level free
  for it; a sphere above a cylinder's top cap cast no shadow on it (menger#156). Edge tubes
  (cylinders) now show the shadows that fall on them.
- A cone receives shadows too (optix-jni#109), for the same reason: its diffuse shading and
  highlight skipped shadow rays.
- A cone's side normal points outward and toward the apex (`__intersection__cone`,
  optix-jni#108). It tilted toward the base, so the cone's diffuse light and highlight came from
  the wrong side. Visual change: every cone, including its metallic reflections, glass and
  other transparent cones (refraction and Fresnel use the normal), triplanar procedural
  textures, normal maps and denoiser guides, which all use that normal.

### Changed

- Visual change: cavities and contact areas are darker than before, as the default ambient is
  now occluded (see Added); a surface with nothing above it renders as before. Cost: each
  shaded hit casts 16 more rays by default; `AmbientModel.Constant` or fewer samples lower it.
- Visual change: every surface with `specular` > 0 now shows a highlight, including those built
  from `Material(color, ior)` and set through `setInstanceMaterial`, whose defaults are specular
  0.5 and roughness 0.5. `specular = 0` keeps the old look.
- A surface given no material has `specular` 0, so it keeps its diffuse-only look:
  `MaterialDefaults::DEFAULT_SPECULAR` (single-object mode, the C++ `add*Instance` default
  arguments), a custom-geometry instance before `setInstanceMaterial`, and a legacy plane added
  without a material (`addPlane`, `addPlaneSolidColor`, `addPlaneCheckerColors`).
- A legacy (miss-shader) plane with a material uses the shared highlight; its own Phong term lit
  only the first light, ignored shadows, and was off from roughness 0.95 up.
- Shader API for custom-geometry registrants (`helpers.cu`): `handleFullyOpaque` has an overload
  taking a `SpecularLobe` (`specularLobe(ray_direction, specular, roughness, metallic)`); a
  registrant must call it to shade the highlight. The old signature remains for compatibility
  and shades diffuse only. `alphaFromRoughness` moved here from `caustics_ppm.cu`.

### Known issues

- An area light's highlight is evaluated toward the disk centre only (its shadow is sampled over
  the disk), so a large disk mirrors as a dot.
- A cone has no base cap (its base is open), and a hit on its inside is shaded with the outward
  normal.

## [0.5.0] - 2026-10-29

### Added

- `io.github.lene.optix.testing.OptiXTestHooks`: fault injection (`failNextProjectionReadback`,
  `simulateContextLost`, `clearContextLost`) and `iasUpdateCounts` for the tests of code built on
  optix-jni, which no longer need to declare classes in `io.github.lene.optix` (optix-jni#76).
- MiMa runs in the pre-push gate and CI (the `mima` suite), against the last release (0.4.11);
  every intentional break is a filter in `build.sbt` with its reason.

### Changed

- The README states the API boundary: `private[optix]` members are internal.

### Breaking

- A call on an `OptiXRenderer` that is not initialized, or was disposed, throws
  `IllegalStateException` (optix-jni#72). Setters were skipped silently and the `Int`-returning
  entries returned -1, `render` returned `null`; `setAccumulationFrames`, `setDenoisingEnabled` and
  `isDenoisingEnabled` skipped their call. `initialize`, `reinitialize`, `dispose` and
  `freeGpuMemoryBytes` are unchanged.
- After a sticky CUDA error, every renderer call throws `OptiXContextLostException`, not only
  `render` (optix-jni#73): setters and instance calls ran into the lost context.
- Every native failure throws: `OptiXContextLostException` for a lost context, `OptiXException`
  otherwise. 46 entries logged and swallowed it, among them every setter, `removeInstance`,
  `clearAllInstances`, `getInstanceCount`, `uploadTextureFromFile` and `getCausticsStats`'s native
  part. Argument errors stay `IllegalArgumentException`.
- `NativeOptiXApi` (optix-jni#72) returns and takes typed handles (`ContextHandle`, `ModuleHandle`,
  `ProgramGroupHandle`, `PipelineHandle`, `DenoiserHandle`, all `AutoCloseable`) instead of raw
  `Long`s; `close()` replaces the `destroy*` methods. A second close does nothing, a closed handle
  is refused, a handle from another context is refused, and closing a context closes its
  children first; a `Cleaner` frees a handle that was never closed. A failed `create*` throws
  `OptiXException` instead of returning `0L`, and `denoiseFloat4` throws instead of returning an
  empty array. `OptiXDenoiser` keeps its contract.
- Typed indices (menger#110): `add*Instance` returns an `InstanceId`, `addTriangleMesh` and
  `setProjectedMesh` a `MeshSlot`, `uploadTexture` a `TextureIndex`, and the calls that take them
  are typed to match (`TextureIndex.NoTexture` replaces `-1`). All three are opaque `Int`s:
  Scala callers cannot mix them up, Java and Kotlin callers see `int`, and the bytecode is
  unchanged. An `add*` that fails throws `OptiXException` instead of returning `-1`.
- `setInstanceMaterial`, `setInstanceTransform`, `setInstanceCoverage`, `setInstanceVisible` and
  `updateCustomGeometryInstanceData` return `Unit` and throw `IllegalArgumentException` for an
  instance that does not exist; they returned `-1`, which callers ignored (menger#103).
- `PipelineManager` cleanup latches a sticky CUDA error instead of "clearing" it with
  `cudaGetLastError()`, which cannot clear one.

## [0.4.11] - 2026-10-23

### Fixed

- An opaque object casts a full shadow with transparent shadows on. The shadow closest-hit
  charged an occluder `alpha * (1 - colour)` per channel, so an opaque cyan sphere let green and
  blue through, an opaque grey floor 31% of the light it blocks, and an opaque white object cast
  no shadow at all. Since 0.4.10 the any-hits pass every transparent surface on, so the
  closest-hit only sees opaque occluders; it now blocks all channels. `setShadowPayload` keeps
  its two-argument form for custom-geometry shaders built against `helpers.cu`.
- Camera rays use the exact unpolarised Fresnel reflectance at a dielectric surface, with total
  internal reflection on the way out. It was Schlick's approximation without its `(1 - R0)`
  factor, which over-reflected towards grazing angles and never reached 1 inside the glass.
  Shadow rays (`surfaceTransmissionAt`) share the same function, `fresnelReflectanceExact` in
  `VectorMath.h`.
- Where a camera ray leaves coloured glass, the light reflected back inside is absorbed over the
  glass it crossed, as the refracted light is. Only the refracted share was; with exact Fresnel
  that would have let totally internally reflected light cross a segment of the glass
  unabsorbed.

### Changed

- `updateCylinderInstances` copies each cylinder's bounding box asynchronously and synchronises
  once after the loop, instead of waiting for each refit before the next copy. menger's level-2
  tesseract sponge with edge tubes (27,648 cylinders) moves in 0.49 s per frame instead of
  0.74 s (lene/menger#129).

## [0.4.10] - 2026-10-23

### Fixed

- A transparent shadow through a refractive triangle mesh with an object frame charges the glass
  the shadow ray actually crosses: the exact Fresnel loss of every surface at the ray's angle to
  it (air side), and Beer-Lambert absorption over the length between each entry and exit face.
  Before, it charged the whole object's mean chord at every front face, so a glass sponge (many
  thin walls) over-absorbed: against pbrt-v4 its shadow's green-to-red ratio was 5.6 where the
  physical render has 1.7; now 1.42, and the light in the shadow 0.65 / 0.43 (clear / absorbing
  glass) where pbrt has 0.50 / 0.24 and 0.4.9 had 0.63 / 0.07 (lene/menger#128). A flat slab's
  shadow lets through T(45 deg)^2 * exp(-sigma * L) of the direct light, within 0.006.
  Spheres, cones, cylinders, curves and planes keep the mean-chord model.
- Shadow rays accumulate optical depth (payloads 0-2), turned into attenuation in the shadow
  miss program, so the sum does not depend on the order any-hit reports hits in.
- Triangle geometry is built with `OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL`, so a shadow
  ray's any-hit runs once per triangle.
- The triangle shadow any-hit takes entry and exit from the vertex normal, as the camera ray's
  refraction does, not from the triangle's winding.

## [0.4.9] - 2026-10-22

### Added

- `OptiXRenderApi.renderMix(size, instanceIds, passes)`: one native call renders several
  visibility passes and sums their RGBA8 images with the passes' weights (rounded and clamped).
  Ray stats are summed. At most 64 passes. It replaces one render, one array and one JVM-side
  mix per pass (menger's fractional-glass level mix, lene/menger#85).
- `OptiXContextLostException` (extends `OptiXException`): thrown by every render after a sticky
  CUDA error (illegal address, launch failure, ...), on any renderer, naming the first error
  (#73).

### Changed

- Instance transform, visibility and material changes (`setInstanceTransform`,
  `setInstanceVisible`, `setInstanceMaterial`, `setInstanceCoverage` and the per-instance
  texture, procedural and frame setters) update the IAS in place and refit it instead of
  rebuilding all instance buffers. Adding or removing
  instances still rebuilds (#66).
- The native library is built as Release. The host C++ had been compiled at -O0, because the
  build's own CMake configuration replaced the tool's default build type. The shader PTX is
  unchanged (#67).

### Fixed

- A sticky CUDA error is latched as a context-lost state. Before, the code called
  `cudaGetLastError()` to "clear" it, which cannot recover the context, and renders kept
  launching into it. The denoiser no longer swallows it (#73).

### Tests

- Perf gates for 64 instances, a moved instance per frame, `renderMix` vs the JVM loop, an SPI
  custom-geometry instance and caustics (#67).

## [0.4.8] - 2026-10-16

### Security

- The native entries validate their input (review 2026-10-14, #68-#71). They are the
  library's only trusted boundary. Inputs a caller passed before and that are now rejected:
  - Image and texture sizes are computed in 64 bits and capped at 16384 x 16384 pixels.
    32768 x 32769 had wrapped, so a 128 KiB array was accepted for a ~4 GiB copy.
  - Null or short arrays and strings throw `NullPointerException` / `IllegalArgumentException`.
    Before, they aborted the JVM or were read past their end. `updateCpuTriangleMesh` had no
    checks at all.
  - Triangle indices must be below the vertex count. A custom-geometry `typeId` must be a
    registered custom type.
  - Range checks for the max ray depth (1-5), AA depth (1-4) and threshold (0-1), IBL samples
    (1-64), accumulation frames (1-1024), caustics photons (1-10^7) and iterations (1-1000),
    and the plane axis (0-2). The IBL, AA and caustics limits apply only when the feature is
    enabled.
- `dispose`/`reinitialize` wait for native calls running on other threads instead of freeing
  the renderer under them (use-after-free).

## [0.4.7] - 2026-10-14

### Added

- `setInstanceVisible(instanceId, visible)`: show or hide an instance (default visible). A
  hidden instance stays in the scene with visibility mask 0, so no ray hits it -- camera,
  shadow or caustics photon -- and no photon is aimed at it. Unlike `removeInstance` it can be
  shown again, and the other instances keep their ids, so a recursive-IAS sponge added after it
  keeps its material. Renders a scene in alternative versions without rebuilding it: menger
  renders the two levels of a fractional glass sponge separately and mixes the images
  (lene/menger#69). Returns -1 for an unknown instance id.

### Changed

- `clearAllInstances()` is a plain method around a private native call, so a subclass that keeps
  per-instance state of its own can override it and call `super` (Scala 3 rejects `super` calls
  to a native method). Same signature; menger's renderer forgets its level mixes there.

## [0.4.6] - 2026-10-06

### Added

- `setObjectFrame(instanceId, worldToLocal)`: an instance's object frame, a row-major 3x4
  world → object-local transform mapping its bounding box onto [0,1]³ (#61). Throws
  `IllegalArgumentException` for a matrix that is not 12 finite floats.
- `ProceduralType.XYZToRGBLocal` (11): like `XYZToRGB`, in the object frame, so a centred object
  gets each colour once, following its rotation, instead of world colours mirrored at 0 (#61).
  Without a frame it falls back to world coordinates.

### Changed

- The shadow of a transparent surface uses the colour the camera sees there, procedural colour
  included, not only the material colour (#61). For a refractive material on an instance with an
  object frame, it is the colour seen through the object: Beer-Lambert absorption over its mean
  chord (2/3 of the box extent), the extinction camera rays use, times the Fresnel transmission
  of two surfaces. A red glass now casts a red shadow; the old alpha × (1 − colour) tint was
  next to nothing for glass. Without a frame, or for a non-refractive material, shadows keep the
  surface model.

## [0.4.5] - 2026-10-03

### Added

- `setInstanceCoverage(instanceId, coverage)`: how much of a triangle instance is present
  (0..1, default 1), separate from its material's alpha. Coverage c renders c × the instance +
  (1 − c) × what lies behind it, for every material, and weakens its shadow accordingly. Fades a
  refractive instance, whose alpha is Beer-Lambert absorption and couldn't: the hole caps of a
  fractional glass or film sponge looked the same at every fractional level (lene/menger#56).
  For a non-refractive material, coverage c renders exactly like alpha c did. Returns -1 for an
  unknown instance id; throws `IllegalArgumentException` outside [0, 1].

### Fixed

- `OptiXRenderer.extractedPtxPath` returns a `String` (empty when the jar carries no PTX)
  instead of `Option[String]`: `private[optix]` is public in bytecode, so 0.4.4 exposed a Scala
  type to Java callers. A new ArchUnit rule keeps Scala types out of JVM-public method
  signatures (#59).

## [0.4.4] - 2026-10-03

### Changed

- `setProjectedMesh` no longer registers a mesh whose projected vertices couldn't be synchronized
  or read back: the native call returns -2 (the Scala wrapper raises `IllegalArgumentException`)
  instead of a mesh index with untrusted vertices and a stale AABB (#41).

### Fixed

- Loading the library no longer writes `target/native/x86_64-linux/bin/optix_shaders.ptx` into
  the JVM's working directory: the bundled PTX is extracted into a temp directory and native code
  loads it from there; the relative paths remain as developer fallbacks (#55).
- A partly covering (coverage-alpha) triangle instance with a metallic material is shaded as
  metal, blended with what lies behind it. It used plain diffuse shading, so the fading hole
  caps of a fractional gold sponge came out brighter than the opaque metal around them
  (lene/menger#55).

## [0.4.3] - 2026-10-01

### Added

- `setInstanceTransform(instanceId, transform)`: replace an existing instance's 4x3 row-major
  transform. Only the top-level IAS is rebuilt on the next render; every child GAS is reused.
  An animation that moves or rotates an object no longer has to clear and re-add it (a
  rotating level-2 tesseract sponge preview rebuilt its whole scene each frame, ~1.1 s).
  Returns -1 for an unknown instance id; throws `IllegalArgumentException` unless the array
  has 12 elements.

## [0.4.2] - 2026-09-29

### Fixed

- GPU memory leak: `clearAllInstances()` freed a projected 4D mesh's vertex, index and GAS
  buffers but not its resident 4D-projection buffers (`setProjectedMesh`'s quad and UV
  buffers), which `clearTriangleMesh()` already freed. Every clear-and-rebuild of a scene with
  a projected 4D mesh leaked 64 bytes per quad; an animated 4D preview that rebuilds each frame
  filled a 6 GB GPU within minutes.
- `xyzToRGB` procedural texture: the 0.4.1 fix mapped only an exact integer to full-scale. A
  real hit point on a face at an integer coordinate carries a few ulps of float noise either
  side, so the pixels just above it still wrapped to ~0 and the face rendered speckled.
  Values within 1e-4 above a positive integer now count as that edge.

## [0.4.1] - 2026-09-27

### Added

- `addTriangleMesh(mesh): Int`, returning the new mesh's index. `setTriangleMesh` was always
  an append (menger's multi-mesh IAS scene builders rely on this), never a replace, but the
  name and the `Unit` return type suggested otherwise; it is now a `@deprecated` alias.
- Gate progress/ETA: the pre-push suite runner now prints elapsed time and an ETA next to
  each `[N/TOTAL]` suite header, and the final summary lists each suite's duration.

### Fixed

- `xyzToRGB` procedural texture (`helpers.cu`) lost a channel's color on an exact-integer
  world coordinate: `fmodf(x, 1)` wraps `1.0` to `0.0`, so a cube built via the common
  "positive octant, `pos = size/2`" DSL recipe had a face rendering fully black on that
  channel instead of full-scale.

## [0.4.0] - 2026-09-27

### Added

- `MENGER_OPTIX_DEBUG=1` turns on launch diagnostics: OptiX device-context validation mode
  (full log level), stack-overflow / trace-depth / user exceptions in every module and the
  pipeline, and an exception program that prints the exception code and launch index. Slow;
  off by default, and without it the pipeline is unchanged. Replaces the dead
  `MENGER_OPTIX_VALIDATION` stub, whose claim that OptiX 9.0 has no validation mode was wrong.
- `updateCylinderInstances(ids, p0s, p1s, radii)` moves existing cylinder instances in place:
  each cylinder's GAS (now built with `ALLOW_UPDATE`) and the IAS are refit, instead of
  clearing and re-adding every instance. For per-frame updates such as rotating an
  edge-rendered 4D object; renders byte-identical to re-adding the cylinder at its new place.
- `OptiXRenderer.maxInstances`: the IAS instance capacity of the current native handle, so
  callers can skip a `reinitialize` (a full native teardown and rebuild) when it suffices.

### Changed

- **Breaking (custom-geometry shaders):** a radiance ray's payload 3 now carries two counters,
  the bounce depth in bits 0-7 and the number of nested `optixTrace` calls in bits 8+. Hit
  programs read the bounce depth with `TraceDepth::bounce(optixGetPayload_3())` (helpers.cu);
  custom-geometry shaders that read payload 3 directly must do the same.
  `handleFullyTransparent` and `traceContinuationRay` now return `false` (without tracing) at
  the nesting limit, and the caller shades the face as opaque.
- The pipeline's `maxTraceDepth` is now 31, OptiX's own ceiling (was 10): ~4.5 MiB of VRAM per
  level, no measurable frame time.

### Fixed

- Rays passing through transparent or coverage-blended faces nested `optixTrace` without
  spending the bounce budget, so a ray crossing enough see-through faces (a fractional-level
  sponge) went past the pipeline's compiled trace depth: undefined behaviour, seen as
  intermittent, view-dependent CUDA 700/719 crashes. Every radiance trace now checks the
  nesting count, keeping one level free for the child's shadow ray, and a face the limit is
  reached at renders opaque.

## [0.3.4] - 2026-09-26

### Changed

- **Breaking (lighting):** a directional light's `direction` is now the direction the light
  *travels* everywhere: `(0, -1, 0)` shines straight down. Surface shading and shadow rays used
  to read it as "toward the light" while caustic photon emission read it as the travel
  direction, so every scene lit its surfaces from the opposite side to its caustics. Callers
  that relied on the shading reading must negate their directions; the built-in default light
  was negated so it still comes from above.

- Performance tests are now noise-aware gates (tag `Perf`) run by their own push-tier `perf`
  suite and CI job, and excluded from the regular test run. Each gate times its scene against a
  reference scene in interleaved rounds (shared helper `io.github.lene.qa.RelativeBenchmark`)
  and judges the median ratio by its confidence interval: a conclusive regression fails, an
  unjudgeable measurement is skipped visibly. Previously one calibration render, measured once
  per suite, failed gates on unchanged code when its value swung with GPU throttling.

### Fixed

- A render launch that fails after OptiX logged an error during it now reports that logged
  cause in the thrown error. OptiX can return success from `optixLaunch` while logging the real
  problem (e.g. `cblCudaReconfigureLocalMemory failed with out of memory` when GPU memory runs
  out for the per-thread stack); only a generic `unspecified launch failure (719)` from the
  following `cudaDeviceSynchronize()` used to surface. The error now leads with a plain-language
  explanation and remedy (for the out-of-GPU-memory case), quotes OptiX's messages verbatim,
  and keeps the `CUDA call '...' failed: ... (code)` line intact as its last line.

## [0.3.3] - 2026-08-29

### Fixed

- `setProjectedMesh` now genuinely skips the mesh-AABB update when GPU readback of
  projected vertices fails, instead of overwriting `mesh_aabb_min`/`mesh_aabb_max` with an
  inverted sentinel box that the caustics-target computation then consumed unconditionally,
  transforming it to Inf/NaN on any non-identity instance transform and feeding that into the
  GPU photon-mapping kernel. The mesh keeps its last-known-good AABB on a readback failure.
- 4D projection kernel's degenerate-face epsilon now scales with edge length instead of using
  a fixed threshold, avoiding false-positive degenerate-face rejection on small/large meshes.

## [0.3.2] - 2026-08-22

### Fixed

- `addCustomGeometryInstance` shared one GAS (acceleration structure) per geometry *type*,
  built from whichever instance's AABB happened to arrive first, and silently reused it for
  every later instance of the same type -- even though each instance's actual world-space
  position lives only in its per-instance blob (the IAS transform this SPI passes is
  identity, unlike sphere/cone/etc., which position a shared canonical GAS via a real
  per-instance transform). A second instance of a custom-geometry type therefore got a
  correctly-recorded position in its blob but an acceleration-structure bounding box still
  centred on the *first* instance's position -- the BVH's broad-phase culling rejected rays
  aimed at where the second instance actually was, so it never rendered. No error, no crash,
  just silently invisible; affects every consumer of the generic custom-geometry SPI (menger's
  menger4d/sierpinski4d/hexadecachoron4d GPU-projected 4D types, and any future custom
  primitive). Fixed by building a separate GAS per instance, keyed by instance id
  (`custom_geometry_gas_registry`), freed alongside the existing shared registry in
  `clearAllInstances()` -- same one-owner-per-buffer discipline as the CR-5 double-free fix.

## [0.3.1] - 2026-08-18

### Fixed

- `OptiXException` now declares an explicit `(String)` constructor. JNI `ThrowNew`
  (`throwException` in `JNIBindings.cpp`) resolves `<init>(Ljava/lang/String;)V` by exact
  signature, but the previous `class OptiXException(message: String, cause: Throwable = null)`
  emitted only `<init>(String, Throwable)` plus a default getter — Scala default parameters
  produce no single-argument overload. Every native failure therefore died with
  `NoSuchMethodError: OptiXException: method 'void <init>(java.lang.String)' not found`,
  masking the real error at exactly the moment it was needed. Surfaced by a menger integration
  run where a GPU out-of-memory condition was reported as the `NoSuchMethodError` instead.
  `JniErrorSurfaceSuite` gains a reflection check on the compiled signature; the existing
  source-scans could not catch this, since the class name is present either way.
- `clearAllInstances` no longer double-frees cylinder, cone, plane and curve GAS buffers.
  Each of those four geometry kinds stored the same `GASData` — the same `gas_buffer` and
  `aabb_buffer` device pointers — in both its per-type vector and, under a negative
  per-instance key, in `gas_registry`. CR-5 (0.3.0) started freeing the registry to close a
  real leak in the registry-owned sphere/`gtype` GAS, which made every one of those aliased
  buffers get `cudaFree`d twice; the second call returned `cudaErrorInvalidValue`, logged as
  `CUDA error after cleanup: invalid argument` on every scene teardown. The aliases were
  write-only (never read back) and are removed, leaving one owner per buffer. No memory was
  corrupted — nothing is allocated between the two frees, so the address could not have been
  recycled — but the blanket `cudaGetLastError()` that reported it also *cleared* the error
  state, so a genuine unrelated CUDA error could be swallowed and misattributed to cleanup.
  `GpuLeakSuite` now exercises all five GAS-owning geometry kinds instead of spheres only
  (spheres are the one kind that was never aliased, which is why the suite written for CR-5
  missed this), plus a source-level guard against reintroducing the alias.
- `hit_cone.cu`'s closest-hit had no alpha test, no `handleFullyTransparent`, and no
  `traceRefractedRay` anywhere in it, so every non-metallic cone — including
  `material=glass` (alpha 0.02) — fell straight through to flat diffuse shading regardless
  of transparency. Mirrors the branch structure already used by `hit_sphere.cu` /
  `hit_curve.cu`; the opaque path is unchanged. Two new `ConeSuite` tests pin the fix.
- The depth-cutoff bailout (`traceFinalNonRecursiveRay`) computed its reflection direction
  with `fabsf(dot(ray_direction, normal))` instead of the signed dot product used
  everywhere else. For a near head-on hit this flips the sign of the normal-correction term,
  degenerating the "reflection" into a near-identity transform — the ray continues forward
  almost unchanged instead of bouncing back, which reads as the metallic/glass surface being
  transparent. Fixed by extracting a single shared `reflect()` helper (`VectorMath.h`,
  host+device testable, covered by new `VectorMathTest.cpp`) used by both
  `traceReflectedRay` and `traceFinalNonRecursiveRay`.
  Fixing the sign bug alone exposed a second, previously-masked bug: the bailout ray was not
  actually non-recursive — its result carried the same depth as the original cutoff, so
  landing on another reflective/refractive surface re-entered the same bailout and traced
  again, unbounded, chaining past OptiX's compiled pipeline recursion limit and crashing
  (illegal memory access). Fixed by tagging the bailout ray's depth as `max_ray_depth + 1`
  and terminating with plain diffuse shading at every call site that used the same cutoff.
  Also decoupled `MAX_TRACE_DEPTH` (the user-facing `--max-ray-depth` bounce budget) from
  OptiX's own compile-time `maxTraceDepth`, which had been reusing the same constant; a new
  `PIPELINE_MAX_TRACE_DEPTH = 10` sizes the pipeline/stack with headroom for the bailout
  bounce and for raising the bounce budget later without another pipeline rebuild.
- Triangle-mesh vertex normals are stored in object space, but OptiX applies an instance
  transform (position/rotation/scale) to the geometry during traversal without ever
  transforming the normals, so a rotated triangle-mesh instance shaded and reflected exactly
  as though it were unrotated. Both `getTriangleGeometry` overloads now apply
  `optixTransformNormalFromObjectToWorldSpace` before the front-face flip test.
- Same defect, spheres: `__intersection__sphere` derives its normal attributes from the
  object-space ray whenever IAS is active, but the closest-hit program consumed them as
  world-space, so a rotated sphere carried its lighting and reflections around with it (a
  spinning mirror ball showed a spinning reflection of a fixed room). Fixed by transforming
  the normal used for shading/reflection to world space while deliberately leaving the
  normal used for `sphereUV()` texture lookup in object space, so a texture still rotates
  with the ball. `hit_cone.cu` and `hit_cylinder.cu` need no equivalent change — both are
  world-space primitives placed by explicit world-space endpoints, with no instance
  transform involved.

## [0.3.0] - 2026-08-03

**Note:** 0.3.0 is defective — the native error path cannot construct `OptiXException` and
throws `NoSuchMethodError` instead of the real failure. Fixed in [0.3.1]. Maven Central
artifacts are permanent, so 0.3.0 stays published.


Sprint 35 Native Seam Remediation, Phase 3 (Release B). All remaining public-API changes at the
JVM↔native seam, batched into one break: the material payload is packed (F2), the renderer
lifecycle is `AutoCloseable` with an atomic handle swap and a package-private handle (CR-6/CR-11),
the error surface is a typed `OptiXException` with a catch-all on every `JNIEXPORT` (F11/CR-9,
CR-4), and native logging is env-gated (F12). Breaking: the private `@native` material signatures,
`nativeHandle` visibility, and the native exception type all changed — consumers take one pin-bump.

### Added

- `OptiXException` (extends `RuntimeException`): the optix-jni-owned type that native runtime
  failures now surface as, giving the application a single type to translate at its boundary.
  Argument-precondition violations deliberately stay `IllegalArgumentException`. A source-scanning
  fitness function (`JniErrorSurfaceSuite`) asserts the split holds. (Sprint 35 Task 3.3 —
  F11 / CR-9)
- `OptiXRenderer` now implements `AutoCloseable` (`close()` delegates to `dispose()`), so it can
  be used with `scala.util.Using` or Java try-with-resources. Lifecycle transitions
  (`initialize` / `dispose` / `reinitialize`) are serialized by a per-renderer lock, making
  `reinitialize`'s dispose-then-create an atomic handle swap with no window where another
  lifecycle caller sees a half-swapped handle. Renderers remain thread-confined for rendering
  (one renderer per thread; OptiX contexts are not safe for concurrent launches on a shared
  handle). New `ThreadedLifecycleStressSuite` drives concurrent create/render/reinitialize/close
  across threads to catch handle races under compute-sanitizer. (Sprint 35 Tasks 3.2 / 3.5 —
  CR-6, CR-13)

### Changed

- Production native code now logs through an env-gated `OPTIX_LOG(level)` macro
  (`src/main/native/include/OptixLogging.h`) instead of raw `std::cerr` / `std::cout` — all 164
  `std::cerr` (→ `ERROR`) and 17 `std::cout` (→ `INFO`) writes across the native seam were
  migrated. Verbosity is read once from `OPTIX_LOG_LEVEL` (`NONE|ERROR|WARN|INFO|DEBUG`, default
  `ERROR`): error diagnostics stay visible, but the caustics/context progress chatter that
  previously spammed a host application's console is now silent unless opted in. A no-raw-writes
  fitness gate (`scripts/check-native-logging.sh`, wired into the pre-push hook and CI) fails if
  `std::cerr` / `std::cout` / `printf` reappears in production native. (Sprint 35 Task 3.4 — F12)
- Native runtime failures now cross into the JVM as `OptiXException` instead of a bare
  `java.lang.RuntimeException`, and every one of the 63 `JNIEXPORT` bodies now ends with a
  catch-all (`catch (...)` via `JNI_CATCH_UNKNOWN_*` macros) — previously a non-`std::exception`
  native throw (a raw OptiX/CUDA error type) could unwind across the JNI frame into the JVM as
  undefined behaviour. Each catch-all preserves its entry's existing contract (graceful
  degradation setters still log-and-swallow; failing operations still surface the error).
  `JniErrorSurfaceSuite` guards both invariants. (Sprint 35 Task 3.3 — F11 / CR-9, CR-4)
- `OptiXRenderer.nativeHandle` is now `private[optix]` (was public) — JNI still resolves it by
  name via `GetFieldID`, so the handle lookup is unaffected while external code can no longer
  read or overwrite it. (Sprint 35 Task 3.2 — CR-11)
- Material now crosses the JNI boundary as a single packed `float[]` (see `MaterialPayload`),
  unpacked once natively by `readMaterialPayload`, instead of ~12 positional `jfloat` arguments
  repeated across eight `add*Instance` / `setInstanceMaterial` entries. This removes the
  positional-mismatch hazard at the untyped JVM↔native seam and gives the Cauchy-coefficient
  derivation one home. Public Scala API (`addSphereInstance(transform, Material)` etc.) is
  unchanged; only the private `@native` decls and their native counterparts changed. Guarded by
  a native sizeof/field-count test (`MaterialPayloadTest`) and a Scala layout test
  (`MaterialPayloadSuite`). (Sprint 35 Task 3.1 / F2)

## [0.2.0] - 2026-08-01

First strictly-generic release (Sprint 35 Native Seam Remediation, Phases 1-2). The
built-in 4D fractal geometry is removed; custom geometry is now supplied by consumers
through the custom-geometry SPI. The Critical native-seam bugs (caustics OOB, GPU
leaks, unguarded JNI, stale-buffer reuse) are fixed and validated under
compute-sanitizer. See **BREAKING** under Removed.

### Added

- Custom-geometry SPI: register an external primitive (a PTX module + IS/CH/shadow/
  photon entry points) as a runtime geometry type and instance it, with optional
  generic per-instance data. Lets consumers (e.g. menger-geometry) supply their own
  intersection shaders without optix-jni knowing their geometry types. (Tasks 1.1a-d)
- `setInstanceMaterial(instanceId, ...)`: assign PBR material to any instance
  (built-in or custom). Custom instances start white; a registrant calls this so its
  shader reads colour/PBR via `getInstanceMaterialPBR`, keeping custom geometry on the
  shared material/texture pipeline. (Task 1.2b)
- `updateCustomGeometryInstanceData(instanceId, blob)`: overwrite a custom instance's
  per-instance blob in place. No GAS/IAS rebuild when the size is unchanged — for
  per-frame updates such as a 4D fractal's projection (eye/screen/rotation). (Task 1.2b)
- `NativeLibrary.load(name)` / `NativeLibrary.platform()`: the JNI native-library loader
  (java.library.path first, then classpath resource `/native/<platform>/lib<name>.so`
  extracted to a temp file) is now published API. Downstream JNI libraries that ship
  native code alongside optix-jni (e.g. menger-geometry's `libmengergeometry.so`) load
  via this instead of forking the loader. Java-interoperable signatures. (Task 1.3b)
- `freeGpuMemoryBytes()`: device free-memory probe (`cudaMemGetInfo`) over JNI, for
  leak-assertion tests that check a create/render/dispose or clear→re-add loop returns
  device memory to ~baseline. (Task 2.6)

### Fixed

- **Caustics hit-point counter overflow (CR-1)**: a dense scene (one hit point per
  camera pixel — e.g. full-HD is 2,073,600 > the 2,000,000 cap) bumped the atomic
  counter past `MAX_HIT_POINTS` before the per-thread capacity check, so the grid,
  radius-update and radiance passes launched at the raw count and read past the
  hit-point buffer (the July out-of-bounds corruption). The host now clamps the count,
  the four hit-point-width kernels clamp defensively, and the radiance pass
  bounds-checks the image write. Validated clean under compute-sanitizer memcheck.
  (Tasks 2.1, 2.7)
- **GPU memory leaks (CR-5)**: registry-owned GAS + AABB buffers are freed before the
  registry is cleared (previously freed on no path across scene reloads and on dispose);
  caustics raygen program groups are destroyed before recreation on a geometry-dirty
  rebuild; accel-build temp buffers free on the throw path via an RAII guard; and
  `setTriangleMesh` checks every `cudaMalloc`/`cudaMemcpy` and frees what it allocated on
  failure instead of registering a mesh with garbage pointers. (Task 2.3)
- **Stale device-buffer reuse after clear (CR-2)**: `clearAllInstances`/`releaseTextures`
  reset `last_*_count` (cylinder/cone/plane/curve/texture) when the backing device buffer
  is freed, so a clear→re-add of the same object count no longer skips the re-upload and
  renders against a freed pointer. (Task 2.2)
- **Unguarded JNI array arguments (CR-4)**: `setCamera` and `setLights` null- and
  length-check their `float[]` arguments and throw `IllegalArgumentException` instead of
  dereferencing null one bad field from a public entry point. (Task 2.4)

### Removed

- **BREAKING**: the built-in 4D fractal geometry (Menger4D / Sierpinski4D /
  Hexadecachoron4D), its `add/update*4DInstance` API, shaders, and geometry-type
  ids 5-7 — these move to menger-geometry via the SPI. (Task 1.2a)
- Dead `MAX_INSTANCES` (=64) native constant — unused and contradicting the real
  65536-instance limit. (CR-8, Task 2.5)

## [0.1.19] - 2026-07-13

### Added

- Rough/frosted refraction: GGX-VNDF microfacet importance sampling (Heitz 2018) in the photon
  closest-hit path, gated on `InstanceMaterial.roughness > 0` (alpha = roughness^2). Perturbs
  both the reflect and refract directions off one sampled microfacet normal, using the existing
  Fresnel/Russian-roulette split unchanged. Smooth glass (roughness=0.0, every existing preset)
  is byte-identical to pre-0.1.19 behavior.

## [0.1.18] - 2026-07-12

Arbitrary receiver surfaces for caustics (Phase 2 of the production-caustics roadmap).

### Added

- **Multi-plane caustic deposit**: `checkPlaneIntersection` and the hit-point-seeding path in
  `__raygen__hitpoints` now consider all enabled planes (`num_planes`, up to `MAX_PLANES = 4`)
  and target the nearest intersection, instead of always reading `planes[0]`. Scenes with a
  single enabled plane (every prior reference scene) are unaffected — the multi-plane loop
  reduces to the prior single-plane arithmetic exactly.
- **Diffuse mesh/sphere instance receivers**: caustics now deposit onto diffuse instances
  (`ior <= 1.05`), not only analytic planes. `__raygen__hitpoints` probes the camera ray against
  real geometry first (reusing the existing `RAY_TYPE_PHOTON` hit groups via a new probe-mode
  branch — no new ray type or SBT changes) and seeds a hit point at the real position/normal/
  albedo when it hits a diffuse instance; `__closesthit__photon` gains a matching deposit branch
  for real photon transport, preserving the existing LS⁺D gate (only photons that already
  touched glass may deposit).
- `CausticsWallReceiverSuite`, `CausticsMeshReceiverSuite` — regression tests locking both new
  receiver paths, using deterministic native stats (`CausticsStats.photonsDeposited`) rather than
  pixel deltas where a cross-scene pixel comparison proved noisy (~10% scene-composition noise
  from an added plane's own visible shading, measured empirically).

## [0.1.17] - 2026-07-11

Fix dead `CausticsStats.totalFluxReflected` (Sprint 33.11 / caustics coverage net).

### Fixed

- **`totalFluxReflected` was a dead stat**: declared in `OptiXData.h` ("Sum of Fresnel
  reflection losses") and exposed through JNI, but no shader code path ever wrote it — always 0.
  Found by a regression test (`CausticsCoverageSuite`) asserting the P2 Fresnel-reflect path
  carries flux for a glass caustic. Now accumulates the expected Fresnel-reflected energy
  (`F * flux`, summed raw across RGB channels — matching `totalFluxDeposited`/`totalFluxAbsorbed`/
  `totalFluxEmitted`'s convention) at each partial-reflection interface, and the full flux at
  total-internal-reflection interfaces. Stats-only: does not alter photon flux, direction, or
  deposition, so rendered pixels are unchanged.

### Added

- `CausticsCoverageSuite` — regression tests locking four previously-unasserted caustic *deposit*
  behaviors: tinted-glass caustic colour, reflective-flux presence (found the bug above),
  PPM dispersive chromatic deposit, and a bounded/deterministic energy-conservation-ratio
  regression guard (documented as a raw-ratio check, not a physical conservation claim — see
  `CausticsStats.energyConservationError`'s known normalization limitation, tracked separately).

## [0.1.16] - 2026-07-11

Soft caustics from area lights (Sprint 33.11 / F-CAUSTICS-AREA).

### Added

- **Area-light photon emission** (`emitAreaPhoton`): an `AREA` light now emits caustic photons from
  uniformly sampled points on its emitter disk instead of a single origin. Spreading the origins
  over the disk blurs the caustic into a soft, lower-peak penumbra — a point light's single origin
  gives a sharp caustic. Reuses the per-instance solid-angle cone aiming shared with the point light
  (extracted into `aimPhotonFromOrigin`), so multi-object targeting works for area lights too. Area
  lights were already plumbed end-to-end for soft shadows; this closes the caustics path. Before
  this, an `AREA` light fell through to the point-light emitter and produced a hard caustic.
- `AreaLightCausticsSuite` — regression test: at matched position/intensity/target an area light's
  peak caustic brightness (`CausticsStats.maxCausticBrightness`) must sit below the point light's,
  i.e. the caustic is measurably softer.

### Changed

- **Refactor (no behaviour change for point/directional):** the point light's per-instance target
  selection + cone sampling moved into `aimPhotonFromOrigin`, called by both `emitPointPhoton` and
  `emitAreaPhoton`. The `rnd()` draw order is preserved, so point and directional caustics are
  bit-identical to 0.1.15.

## [0.1.15] - 2026-07-11

Per-instance photon emission for correct multi-object caustics (Sprint 33.11 / F-CAUSTICS-MULTITARGET).

### Changed

- **Multi-object photon emission** (both point and directional lights): photons now aim at one
  bounding target **per refractive instance** instead of a single merged sphere spanning all of
  them. The old merged target sat in the empty gap between separated objects, so most photons flew
  through the middle and never refracted, yielding weak, mispositioned caustics for N > 1 objects.
  `emitPointPhoton` picks a target with probability ΔΩ_i / ΣΔΩ (flux Φ = I·ΣΔΩ/N);
  `emitDirectionalPhoton` picks a target's emission disk with probability A_i / ΣA (flux
  Φ = E·ΣA/N). Overlapping cones/disks double-count the overlap (documented approximation,
  negligible for separated objects). A single refractive object is **bit-identical** to the
  pre-multitarget emission (the CDF draw is guarded on N > 1, so no RNG-stream shift).
- **Auto gather radius now scales with per-instance object size** (mean of the per-instance
  target radii) instead of the merged bounding radius. For several separated objects the merged
  span is far larger than any one object, so the old auto radius over-smoothed each caustic into
  a blur; the per-instance mean keeps multi-object caustics as sharp as the single-object case.
- **`CAUSTICS_AUTO_RADIUS_FACTOR` recalibrated 0.6 -> 0.1.** The 0.6 was tuned against a
  measurement-buggy caustic-delta metric (a vertically-flipped mask + far-floor contamination
  overstated agreement). Against the corrected region-isolated metric, 0.6 over-smoothed the
  caustic (region correlation vs pbrt ~0.59); ~0.1*object_radius maximises the match (~0.73, the
  primary-ray structural ceiling) without the gather going noisy from low photon density.

### Added

- `CausticsParams.caustic_targets[MAX_CAUSTIC_TARGETS*4]` + `num_caustic_targets` — per-instance
  emission target list (packed center xyz + radius). `MAX_CAUSTIC_TARGETS = 16`; scenes with
  more refractive instances fall back to the merged single target. The merged
  `caustic_target_center/radius` remain for grid bounds + auto radius.
- `MultiObjectCausticsSuite` — regression test locking in the fix for **both** light types. Two
  separated glass spheres must retain the single-sphere photon-refraction rate (~1×); the pre-fix
  merged target collapses it (point light to < 10%, directional to ~13%). Asserts on
  `CausticsStats.refractionEvents` (immune to the fixed-photon-budget confound where total
  deposited energy stays ~constant while peaks halve).

## [0.1.14] - 2026-07-06

Shadow rays enabled by default + Fresnel-based dielectric shadow attenuation (Sprint 33).

### Changed

- **Shadows default to ON**: `shadows_enabled` now defaults to `true` instead of `false`.
- **Fresnel-based dielectric shadows**: Glass and other dielectrics (IOR > 1.0) now compute
  shadow opacity from the Fresnel normal-incidence reflectance instead of the near-zero
  surface alpha. Glass (IOR 1.5) blocks ~8% of direct light vs the old ~2%, producing
  a physically-motivated visible shadow.

## [0.1.13] - 2026-07-04

Caustics auto-tuning + dispersive photon caustics (Sprint 33.8 / 33.10).

### Added

- **Geometry-scaled auto gather radius**: when the caller leaves the PPM gather radius unset
  (`initial_radius <= 0`), it is derived from the refractive geometry's bounding radius
  (`CAUSTICS_AUTO_RADIUS_FACTOR * caustic_target_radius`) so bare caustics scale with object
  size instead of a fixed 1.0 world-space radius. Dormant when an explicit radius is passed.
- **`MENGER_CAUSTICS_RADIUS`** environment override — a runtime gather-radius calibration knob
  used to sweep the factor against the pbrt caustic-delta harness. Unset in normal use.
- **Dispersive photon caustics**: the PPM photon path carries a per-photon hero wavelength
  (payload p10), refracts with the Cauchy `n(λ) = a + b/λ²` for dispersive instances, and
  tints the deposited flux by the wavelength's CIE response — spectral (rainbow) floor
  caustics. Non-dispersive scenes are bit-identical (wavelength unread, flux untinted).

### Notes

- Calibration finding: menger renders primary-ray caustics only (no SDS paths), so the caustic
  carries ~1/5 the energy of a full pbrt SPPM render at every gather radius. Spatial
  correlation (caustic shape, ~0.86 vs pbrt) — not energy ratio — is the achievable acceptance
  criterion.

## [0.1.12] - 2026-07-03

Physics rebuild of the progressive-photon-mapping caustics pipeline (Sprint 33).
Fixes nine structural defects that made caustic brightness/shape uncalibratable;
validated against pbrt-v4 (`sppm`) via a caustic-delta metric — spatial
correlation with the reference rose from 0.11 (broken) to 0.86 (> 0.8 target).

### Fixed

- **P1 — emission measure**: photon flux now carries the cone/disk emission
  measure (point `I·2π(1−cosθmax)/N`, directional `E·π·r²/N`) instead of the
  bare `intensity/N`. Root cause of the long-running scale-factor chasing.
- **P2 — Fresnel-reflected energy discarded**: photons now Russian-roulette
  between reflect and refract with probability F (flux unweighted) instead of
  always refracting weighted `(1−F)`. Enables reflective caustics.
- **P3 — exact dielectric Fresnel** replacing the Schlick approximation.
- **P4 — non-physical composite**: caustic radiance is added linearly and passes
  through the single global tone-map operator instead of a private exponential
  tone map + screen blend into the 8-bit buffer.
- **P5 — density estimate**: uniform-disk deposit (dropped the spurious cosθ
  weight and unnormalized Gaussian) with Lambertian floor-albedo ρ/π.
- **P6 — cross-iteration normalization**: radiance divides accumulated flux by
  the iteration count (brightness was scaling ~linearly with iterations).
- **P8 — grid bounds**: photon-deposition grid derived from the refractive
  geometry's bounding sphere instead of a hard-coded ±3 box.
- **P9 — direct-light double counting**: only LS⁺D paths (photons that touched a
  specular surface) are deposited.
- `CausticsStats` JNI `FindClass` corrected to the top-level
  `io/github/lene/optix/CausticsStats` (was a stale nested-class name).

## [0.1.8] - 2026-07-01

### Fixed

- `heroWavelengthToRGB` was defined but never called — spectral tint was dead code.
  Dispersion now correctly tints refracted rays by CIE wavelength response after
  recursive trace (Sprint 32.5 fix).

## [0.1.7] - 2026-07-01

### Added

- Cauchy dispersion parameters (`cauchy_a`, `cauchy_b`) on all `add*Instance` methods
- Shader support for hero-wavelength spectral sampling in `helpers.cu`
- `cauchyCoefficients()` helper from `menger-common` 0.1.4 (Sprint 32)

### Changed

- `menger-common` dependency bumped 0.1.2 → 0.1.4

## [0.1.6] - 2026-06-28

### Added

- OptiX validation mode via `MENGER_OPTIX_VALIDATION=1` (Sprint 30)
- Shader execution reordering (SER) via `MENGER_OPTIX_SER=1`, Ada+ GPU gated
- MiMa binary compatibility enforcement (baseline 0.1.5)
- Scaladoc CI gate extended to all public API files
- API review document (`docs/api-review-1.0.md`)
- 1.0 release checklist (`docs/release-checklist-1.0.md`)

### Changed

- `setDenoisingEnabled` and `isDenoisingEnabled` now guarded with `isInitialized`
  check — silent no-op instead of native SIGSEGV when called before init
- `setAccumulationFrames` guarded in `OptiXRenderApi`
- 8 legacy single-object methods deprecated with migration paths to IAS API:
  `setIOR`, `setScale`, `setSphereColor`, `setTriangleMeshIOR`,
  `setTriangleMeshColor`, `clearTriangleMesh`, `hasTriangleMesh`,
  `setLight(direction, intensity)`
- GPU stream tunable removed — `optixLaunch` requires `CUstream` pointer,
  not unsigned int

### Fixed

- Per-frame GPU buffer re-allocation: 8 geometry-data arrays in IAS render path
  now only re-allocate on actual size changes (was unconditional)

## [0.1.5] - 2026-06-25

### Added

- Opt-in OptiX HDR denoiser: `OptiXDenoiser` Scala wrapper, `NativeOptiXApi`
  lifecycle methods (`createDenoiser`, `denoiseFloat4`, `destroyDenoiser`), and
  `OptiXRenderer.setDenoisingEnabled`. Disabled by default; existing render output
  unchanged when off. Guide AOVs (albedo, normal) supported via `DenoiseGuides`.
- World-space round cubic B-spline curves: `OptiXRenderer.addCurveInstance(points,
  widths, material)` backed by OptiX built-in curve GAS and
  `NativeOptiXApi.createCurveHitGroup`. Requires ≥ 4 control points; widths are
  per-control-point radii.

## [0.1.4] - 2026-06-14

### Changed

- Pin the CUDA Toolkit to the 13.x major version (`find_package(CUDAToolkit 13.0)`), failing
  the build on any other major. Published artifacts link the CUDA runtime
  (`libcudart.so.<major>`); the previous unpinned `>=12.0` let the build host's toolkit
  silently set the runtime ABI and minimum driver. 0.1.3 incidentally linked
  `libcudart.so.13`, raising the consumer's minimum NVIDIA driver to ≥580.65 with no record.
  Pinning makes the runtime ABI and driver floor deliberate and reproducible.

## [0.1.3] - 2026-06-11

### Added

- Add `OptiXRenderer.updateTexture` for in-place RGBA8 texture slot updates.

## [0.1.2] - 2026-06-07

### Changed

- Bump `menger-common` dependency from `0.1.0` to `0.1.1` (removes dead `gpuProject4D` field)

## [0.1.1] - 2026-06-06

### Fixed

- Publish CI job now sets CUDA PATH before cmake (was building stub instead of real library)
- Build aborts if PTX not found after nativeCompile (prevents accidental stub publish)
- Stub CMake target renamed to match real target name (fixes liboptix_jni.so vs liboptixjni.so mismatch)

**Note:** `0.1.0` on Maven Central is defective (contains stub library). Use `0.1.1` or later.

## [0.1.0] - 2026-06-04

### Added

- Initial public release as standalone GPU ray tracing library (Sprint 25/26)
- Zero Menger-specific types — general-purpose OptiX JNI bindings

[0.5.12]: https://github.com/lene/optix-jni/compare/0.5.11...0.5.12
[0.5.11]: https://github.com/lene/optix-jni/compare/0.5.10...0.5.11
[0.5.10]: https://github.com/lene/optix-jni/compare/0.5.9...0.5.10
[0.5.9]: https://github.com/lene/optix-jni/compare/0.5.8...0.5.9
[0.5.8]: https://github.com/lene/optix-jni/compare/0.5.7...0.5.8
[0.5.7]: https://github.com/lene/optix-jni/compare/0.5.6...0.5.7
[0.5.6]: https://github.com/lene/optix-jni/compare/0.5.5...0.5.6
[0.5.5]: https://github.com/lene/optix-jni/compare/0.5.4...0.5.5
[0.5.4]: https://github.com/lene/optix-jni/compare/0.5.3...0.5.4
[0.5.3]: https://github.com/lene/optix-jni/compare/0.5.2...0.5.3
[0.5.2]: https://github.com/lene/optix-jni/compare/0.5.1...0.5.2
[0.5.1]: https://github.com/lene/optix-jni/compare/0.5.0...0.5.1
[0.5.0]: https://github.com/lene/optix-jni/compare/0.4.11...0.5.0
[0.4.11]: https://github.com/lene/optix-jni/compare/0.4.10...0.4.11
[0.4.10]: https://github.com/lene/optix-jni/compare/0.4.9...0.4.10
[0.4.9]: https://github.com/lene/optix-jni/compare/0.4.8...0.4.9
[0.4.8]: https://github.com/lene/optix-jni/compare/0.4.7...0.4.8
[0.4.7]: https://github.com/lene/optix-jni/compare/0.4.6...0.4.7
[0.4.6]: https://github.com/lene/optix-jni/compare/0.4.5...0.4.6
[0.4.5]: https://github.com/lene/optix-jni/compare/0.4.4...0.4.5
[0.4.4]: https://github.com/lene/optix-jni/compare/0.4.3...0.4.4
[0.4.3]: https://github.com/lene/optix-jni/compare/0.4.2...0.4.3
[0.4.2]: https://github.com/lene/optix-jni/compare/0.4.1...0.4.2
[0.4.1]: https://github.com/lene/optix-jni/compare/0.4.0...0.4.1
[0.4.0]: https://github.com/lene/optix-jni/compare/0.3.4...0.4.0
[0.3.4]: https://github.com/lene/optix-jni/compare/0.3.3...0.3.4
[0.3.3]: https://github.com/lene/optix-jni/compare/0.3.2...0.3.3
[0.3.2]: https://github.com/lene/optix-jni/compare/0.3.1...0.3.2
[0.3.1]: https://github.com/lene/optix-jni/compare/0.3.0...0.3.1
[0.3.0]: https://github.com/lene/optix-jni/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/lene/optix-jni/compare/0.1.19...0.2.0
[0.1.19]: https://github.com/lene/optix-jni/compare/0.1.18...0.1.19
[0.1.18]: https://github.com/lene/optix-jni/compare/0.1.17...0.1.18
[0.1.17]: https://github.com/lene/optix-jni/compare/0.1.16...0.1.17
[0.1.16]: https://github.com/lene/optix-jni/compare/0.1.15...0.1.16
[0.1.15]: https://github.com/lene/optix-jni/compare/0.1.14...0.1.15
[0.1.14]: https://github.com/lene/optix-jni/compare/0.1.13...0.1.14
[0.1.13]: https://github.com/lene/optix-jni/compare/0.1.12...0.1.13
[0.1.12]: https://github.com/lene/optix-jni/compare/0.1.11...0.1.12
[0.1.9]: https://github.com/lene/optix-jni/compare/0.1.8...0.1.9
[0.1.8]: https://github.com/lene/optix-jni/compare/0.1.7...0.1.8
[0.1.7]: https://github.com/lene/optix-jni/compare/0.1.6...0.1.7
[0.1.6]: https://github.com/lene/optix-jni/compare/0.1.5...0.1.6
[0.1.5]: https://github.com/lene/optix-jni/compare/0.1.4...0.1.5
[0.1.4]: https://github.com/lene/optix-jni/compare/0.1.3...0.1.4
[0.1.3]: https://github.com/lene/optix-jni/compare/0.1.2...0.1.3
[0.1.2]: https://github.com/lene/optix-jni/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/lene/optix-jni/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/lene/optix-jni/releases/tag/0.1.0

## [0.1.9] - 2026-07-01

### Fixed

- `addPlaneInstanceNative` was missing `cauchy_a/cauchy_b` parameters in the
  JNI binding, Scala @native declaration, and wrapper call. Parameters were
  shifted, corrupting checkerboard planes (solid-color instead of checker).
  (Sprint 32 regression caught by `plane IS checker` integration test)


## [0.1.11] - 2026-07-02

### Added

- `metallic_texture_index`, `ao_texture_index`, `height_texture_index` to InstanceMaterial
- shader accessors: `getInstanceMetallicTextureIndex`, `getInstanceAoTextureIndex`,
  `getInstanceHeightTextureIndex`
- `applyMetallicMap(metallic, uv, index)` — per-texel metallic (multiplies scalar parameter)
- `applyAOMap(color, uv, index)` — per-texel ambient occlusion (multiplies diffuse term)
- Extended `setMapTextures` to accept metallic/ao/height texture indices

### Changed

- All hit shaders (hit_sphere.cu, hit_plane.cu, hit_triangle.cu) apply metallic + AO maps
  at closest-hit alongside existing normal/roughness maps
