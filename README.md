# OptiX JNI

Generic JNI bindings for the NVIDIA OptiX ray tracing API, usable from any JVM language —
spheres, meshes, planes, cones, curves, textures, PBR materials, caustics (progressive photon
mapping), the AI denoiser, and a custom-geometry SPI for registering your own intersection
programs. It contains no Menger-specific types; the [`menger`](https://github.com/lene/menger)
renderer is its main consumer and extends it through the SPI. Development happens in the
[`menger-toplevel`](https://github.com/lene/menger-toplevel) workspace.

## Standalone Usage

`optix-jni` publishes JNI bindings and native resources for Linux x86_64.
It depends on `menger-common` for shared scene types such as `Color`, `Vector`,
`ImageSize`, and `Material`.

Published to Maven Central. The versions below are the current releases at the time of
writing — check [CHANGELOG.md](CHANGELOG.md) (and menger-common's) for newer ones.

### sbt

```scala
ThisBuild / scalaVersion := "3.8.3"

libraryDependencies ++= Seq(
  "io.github.lene" %% "menger-common" % "0.2.0",
  "io.github.lene" % "optix-jni" % "0.4.0"
)
```

### Maven

```xml
<dependencies>
  <dependency>
    <groupId>io.github.lene</groupId>
    <artifactId>menger-common_3</artifactId>
    <version>0.2.0</version>
  </dependency>
  <dependency>
    <groupId>io.github.lene</groupId>
    <artifactId>optix-jni</artifactId>
    <version>0.4.0</version>
  </dependency>
</dependencies>
```

### Gradle Kotlin DSL

```kotlin
repositories {
    mavenCentral()
}

dependencies {
    implementation("io.github.lene:menger-common_3:0.2.0")
    implementation("io.github.lene:optix-jni:0.4.0")
}
```

### Runtime Requirements

- Linux x86_64.
- NVIDIA GPU with OptiX support.
- NVIDIA driver new enough for CUDA 13.x runtime and OptiX SDK 9.0 (driver ≥ 580.65).
- CUDA runtime libraries available to the dynamic linker. In local shells this is
  usually `LD_LIBRARY_PATH=/usr/local/cuda/lib64` unless the system linker cache
  already contains CUDA.
- For containerized execution, expose GPU devices and set
  `NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility`.

### JVM Flags and Native Library Loading

Published `optix-jni` artifacts bundle `liboptixjni.so` and `optix_shaders.ptx`
as classpath resources. In that case no `java.library.path` flag is normally
needed.

For local unpublished builds, point the JVM at the native build output:

```bash
java \
  -Djava.library.path=/path/to/optix-jni/target/native/x86_64-linux/bin \
  -cp your-app.jar your.Main
```

When running through sbt:

```bash
sbt -Djava.library.path=/path/to/optix-jni/target/native/x86_64-linux/bin run
```

(Here `/path/to/optix-jni` is your clone of this repo after `sbt nativeCompile`. To test an
unpublished build from a consumer such as menger, `sbt publishLocal` here and point the
consumer's version pin at the local version.)

If CUDA libraries are not in the system linker cache, also set:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Basic sphere render

```scala
import io.github.lene.optix.OptiXRenderer
import io.github.lene.optix.Material
import menger.common.Color
import menger.common.ImageSize
import menger.common.Vector

if !OptiXRenderer.isLibraryLoaded then
  sys.error("OptiX native library failed to load; check CUDA and OptiX setup")

val renderer = new OptiXRenderer()
try
  if !renderer.initialize() then
    sys.error("OptiX renderer failed to initialize")

  renderer.setSphere(Vector[3](0f, 0f, 0f), radius = 1f)
  renderer.setSphereColor(Color(1f, 0.5f, 0.2f, 1f))
  renderer.addCurveInstance(
    points = Array(
      -1.2f, -0.35f, 0f,
      -0.4f,  0.65f, 0f,
       0.4f,  0.65f, 0f,
       1.2f, -0.35f, 0f
    ),
    widths = Array(0.12f, 0.12f, 0.12f, 0.12f),
    material = Material(Color(0.1f, 0.9f, 0.3f, 1f), ior = 1.0f)
  )
  renderer.setCamera(
    eye = Vector[3](0f, 0f, 5f),
    lookAt = Vector[3](0f, 0f, 0f),
    up = Vector[3](0f, 1f, 0f),
    horizontalFovDegrees = 45f
  )

  val result = renderer.renderWithStats(ImageSize(800, 600))
  if result == null then
    sys.error("render failed")

  println(s"Rendered ${result.image.length} RGBA bytes")
finally
  renderer.dispose()
```

### Nested instances from a DAG

`addRecursiveIASSpongeInstance` points all 20 children of a level at one shared child.
`addNestedInstance` builds a nested instance acceleration structure (IAS) from a DAG of distinct
nodes and adds its root as one top-level instance. A node is a `Leaf` (a mesh from
`addTriangleMesh`; leaves may use different meshes) or an `Inner` node (one 12-float row-major
4x3 transform per child). Nodes come children first: a child's index is smaller than its parent's,
so the graph cannot have a cycle. Each distinct node is built once, bottom-up, however many parents
share it: a DAG with 42 nodes per level costs 42 sub-IASes per level, not 20^level.

```scala
import io.github.lene.optix.{Material, NestedChild, NestedNode}
import menger.common.Color

def at(x: Float) = Array(1f, 0f, 0f, x, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)

val full = renderer.addTriangleMesh(unitCube)           // two different leaf meshes
val topOnly = renderer.addTriangleMesh(unitCubeTopFace)
val nodes = Array[NestedNode](
  NestedNode.Leaf(full),                                // 0
  NestedNode.Leaf(topOnly),                             // 1
  NestedNode.Inner(Array(NestedChild(0, at(-1f)), NestedChild(1, at(1f))))  // 2
)
val id = renderer.addNestedInstance(nodes, root = 2, transform = at(0f),
  material = Material(Color(1f, 0.5f, 0.2f, 1f), ior = 1.0f))
```

The root must be an inner node at most 14 layers deep (the pipeline's traversal depth of 16 less
the top-level IAS and the mesh GAS: the limit of a recursive sponge's level). Invalid input
(a child that is not before its parent, an inner node without children, a transform that is not
12 finite floats, a mesh that was not uploaded) is an `IllegalArgumentException`. The whole DAG is
one instance with one `Material`: a hit on any leaf is shaded with it, and the vertices of the
hit leaf's own mesh. The sub-IASes are built during the next render. Leaves must be static meshes:
a projected 4D mesh (`setProjectedMesh`), which `updateMesh4DProjection` refits every frame, is
rejected, as the refit would leave the sub-IASes' bounds stale.

### Alpha convention

`alpha = 0.0` → fully transparent. `alpha = 1.0` → fully opaque.

### Triangle mesh vertex formats

A triangle mesh is interleaved floats per vertex; the native entry accepts these strides:

| Stride | Layout | Notes |
|---|---|---|
| 6 | `pos(3) normal(3)` | no texture coordinates |
| 8 | `pos(3) normal(3) uv(2)` | the usual format |
| 9 | `pos(3) normal(3) uv(2) alpha(1)` | per-vertex alpha, used for fractional-level coverage |
| 12 | `pos(3) normal(3) uv(2) r g b a` | per-vertex RGBA that multiplies the material |

With stride 12 the RGBA is interpolated barycentrically, like normals and uvs. It multiplies the
material colour (after the texture lookup) and the material alpha, so white opaque vertices render
as stride 8 does. Alpha 0 is transparent and 1 opaque. It tints and fades the shading and the
shadow the mesh casts. A caustic photon crossing a glass face is tinted by it and its absorption
scaled by the alpha; the photon is not faded. Stride 12 is for static and CPU meshes
(`setTriangleMesh`, `updateCpuTriangleMesh`, and a leaf of a nested instance); a 4D mesh projected
on the GPU (`setProjectedMesh`) stays stride 8. Any other stride is rejected with an
`IllegalArgumentException`. The public `addTriangleMesh(TriangleMeshData)` accepts stride 12 from
menger-common 0.4.2; `TriangleMeshData.withColours(mesh, rgba)` adds the per-vertex RGBA to a mesh.

`updateCpuTriangleMeshAttributes(slot, vertices, firstVertex, vertexCount, vertexStride)` changes
the attributes of a range of an uploaded CPU mesh (a per-vertex alpha or colour, normals, uvs)
without a rebuild: `vertices` holds exactly the `vertexCount` vertices of the range, and they are
copied into the slot's existing device buffer, so the acceleration structures and the device
pointers stay valid and nothing is allocated. The vertex positions and the indices must stay
unchanged, since the GAS is not refitted. A stride that is not the slot's, a range that leaves the
mesh, an array of another length, an invalid slot and a projected 4D mesh are an
`IllegalArgumentException`, with the mesh unchanged.

### OptiX denoiser

Denoising is opt-in. `OptiXRenderer.setDenoisingEnabled(true)` renders the
frame into float4 color and guide AOV buffers, invokes the OptiX HDR denoiser,
then converts the denoised float output back to RGBA8 bytes. Leaving denoising
disabled keeps the existing byte render path unchanged.

The low-level `NativeOptiXApi` denoiser methods and the `OptiXDenoiser` Scala
wrapper expect row-major linear HDR RGBA float arrays (`width * height * 4`).
Albedo and normal guides are optional at creation time; when enabled, the guide
arrays must use the same dense float4 layout. Guide AOVs improve edge stability,
especially around silhouettes and textured materials.

The denoiser allocates OptiX state, scratch, HDR intensity, and image buffers.
Expect roughly 100-400 MB of additional GPU memory depending on resolution and
guide usage.

### Texture files and untrusted input

`uploadTextureFromFile` (textures, and `.hdr` environment maps) parses the file with the vendored
`stb_image` C library, inside the JVM process. A malformed file is therefore a memory-safety risk
in the host process, not only a failed load. Mitigations in place:

- Images wider or taller than 8192 pixels are rejected for every format (HDR, PNG, JPEG, ...)
  before any pixel memory is allocated. 8192 is the width of an 8K environment map; an 8192x4096
  RGBA float image is 537 MB, an 8192x8192 one 1 GiB.
- Files with the `.hdr` extension (the loader is chosen by extension) are checked against their
  header before decoding: one too small to hold the pixels its header claims is rejected, so a
  few bytes cannot make the loader allocate gigabytes. A `.hdr` file that ends before the pixel
  data is complete is rejected too; `stb_image` alone would decode the missing bytes as zeros.
- A failed load returns an error (`TextureUploadException`) and leaves the renderer usable.

These reduce the exposure but do not make `stb_image` a sandbox: load only files you trust, or
have pinned by hash.

### Lighting with an environment map

With `setIBL(true, ...)` and an `.hdr` environment map the environment is the sky. Lighting is
physically scaled: a Lambertian surface of albedo `a` returns `a * E / pi`, `E` being the
irradiance of the map, so a matte surface under a uniform environment of radiance `L` returns
`a * L`, as bright as the background it faces. There is no constant ambient fill (`setAmbient` has
no effect, and no occlusion rays are traced for it) and no 0.7 blend factor on lights, IBL and
highlights; a surface neither the environment nor a light reaches is black. A directional light
keeps its convention, `intensity * cos`, so a light of intensity `I` and the environment's sun of
irradiance `E_sun` agree when `I = E_sun / pi`. Without IBL, or without an environment map,
lighting is the 0.3 ambient fill plus 0.7 times the direct light, as always.

An environment map with a sun lights the scene twice if the scene also has a directional light for
the sun: once as a few very bright texels, once as the light.
`setIBLSunExclusion(directionToSun, halfAngleDegrees)` makes the texels within the cone count as
black for the lighting (not for the background, reflections or refractions);
`clearIBLSunExclusion()` ends it. `envmap.EnvMapSun.measure(path)` measures the sun of an
equirectangular map without a GPU or the native library: its direction, the half-angle of the cone
that holds it, its irradiance, the intensity and colour of the directional light that replaces it,
and the share of the map's power it carries. `envmap.RadianceHdr` is the Radiance reader it uses,
which decodes bit for bit as the native loader does.

### Caustics intensity

`setCausticsIntensity(i)` scales the radiance of the caustics alone, for a scene that wants more
or less caustic than the physical one (`i` in (0, 100], default 1; an intensity of 2 adds twice the
radiance, 0.5 half of it). More photons make the caustic smoother, not brighter. The scale applies
to the radiance, before the tone map, and the image is clamped after it: without tone mapping (the
default) the displayed value is scaled too, and where the caustic is already past white a higher
intensity widens the saturated core instead of brightening it. Under Reinhard or ACES the displayed
value is not scaled by the factor, those curves compress it. It survives `setCaustics` and
`disableCaustics`, and is forgotten by `reinitialize` like every other setting.

---

## CI Configuration

### GPU runner setup

CI for this repo (and for menger and menger-common) runs on **GitHub Actions**: hosted
`ubuntu-latest` jobs for cppcheck/scalafix/doc checks, and a self-hosted NVIDIA runner (label
`nvidia`) for native build, GPU tests and publishing. GPU jobs run **bare on the runner host**,
which must provide CUDA 13.x and the OptiX SDK. Runner registration, hardening and host
dependencies are documented in the workspace repo: `../infra/ci-runners/README.md` and
`../infra/RUNNER_SETUP.md`. (`RUNNER_SETUP.md` in this repo is a pointer to those.)

### Docker Image (optional, not used by CI)

`Dockerfile` builds an image based on NVIDIA's official CUDA image with the OptiX SDK, Java 25
and sbt pre-installed. It was the job container of menger's former GitLab CI; no current
pipeline uses it. It remains useful for reproducible local containerized builds.

**Image Versioning:**

Images are tagged with version numbers of all pre-installed components:
- Format: `{CUDA}-{OptiX}-{Java}-{sbt}`
- Example: `13.2-9.0-25-1.12.0` = CUDA 13.2, OptiX 9.0, Java 25, sbt 1.12.0
- The `latest` tag always points to the newest stable version
- Scala version is NOT in the tag (managed by sbt from build.sbt at runtime)

### Building and Pushing the Docker Image

**Build the image locally** (from the root of this repo):

```bash
# Set version tag (update when upgrading CUDA/OptiX/Java/sbt)
export VERSION=13.2-9.0-25-1.12.0

# Build the image (uses NVIDIA CUDA base image, faster than manual install)
docker build -t registry.gitlab.com/lilacashes/menger/optix-cuda:$VERSION -f Dockerfile .

# Tag as 'latest'
docker tag registry.gitlab.com/lilacashes/menger/optix-cuda:$VERSION registry.gitlab.com/lilacashes/menger/optix-cuda:latest

# Login to GitLab container registry
docker login registry.gitlab.com
# Username: your GitLab username
# Password: use a Personal Access Token with 'write_registry' scope

# Push both tags
docker push registry.gitlab.com/lilacashes/menger/optix-cuda:$VERSION
docker push registry.gitlab.com/lilacashes/menger/optix-cuda:latest
```

(The registry path is historical — it is where menger's retired GitLab CI pulled the image
from. Push elsewhere if you need a shared copy.)

#### Building against a different CUDA version

The toolkit must be **13.x**: `src/main/native/CMakeLists.txt` pins
`find_package(CUDAToolkit 13.0 REQUIRED)`, and the artifacts published to Maven Central link
`libcudart.so.13`, so a 12.x build would not reproduce them. That is a project decision
(standardized in Sprint 27 — see menger arc42 TC-4), **not** an OptiX constraint: OptiX 9.0
runs fine against CUDA 12.x. The driver floor is separate again (R570+ for OptiX 9.0, R590+
for 9.1; CUDA 13.0 itself wants ≥580.65).

13.2 specifically is what the CI runners and dev machines have installed. To build against a
different 13.x toolkit, override the build arg and tag accordingly:

```bash
export VERSION_ALT=13.0-9.0-25-1.12.0

docker build --build-arg CUDA_VERSION=13.0.0 \
  -t registry.gitlab.com/lilacashes/menger/optix-cuda:$VERSION_ALT \
  -f Dockerfile .

docker push registry.gitlab.com/lilacashes/menger/optix-cuda:$VERSION_ALT
```

### Updating the Image

When you need to update components (e.g., new CUDA/Java/sbt version):

1. Edit `Dockerfile` (update FROM line, version numbers)
2. Update version tag in build commands above
3. Rebuild (and push, if you keep a shared copy)
4. Keep the CI runner hosts in step separately — they don't use this image (see
   "GPU runner setup" above)

**Layer optimization:** The image uses NVIDIA's official CUDA base image and separates components into distinct layers. When upgrading:
- Only Java: Only rebuild/push Java + sbt layers (~500MB)
- Only sbt: Only rebuild/push sbt layer (~100MB)
- CUDA from DockerHub is never pushed to our registry (saves 9GB)

### Image Contents

- Base: `nvidia/cuda:13.2.0-devel-ubuntu24.04` (~9GB, pulled from DockerHub)
- Layer 2: Build tools (cmake, g++, wget, ~200MB)
- Layer 3: OptiX SDK 9.0 (~500MB)
- Layer 4: Java 25 LTS from Eclipse Temurin (~400MB)
- Layer 5: sbt 1.11.7 and git (~100MB)

Total image size: ~11GB (but CUDA layer shared across all NVIDIA images)

## Architecture

### Two-Layer Design

**Low-Level (OptiXContext):**
- Pure OptiX API wrapper, stateless (only holds device context)
- Explicit resource management (create/destroy pairs)
- 1:1 mapping to OptiX operations
- 16 Google Test C++ unit tests

**High-Level (OptiXWrapper):**
- Scene state management (sphere, camera, light, plane, curves, material)
- Convenience methods for scene setup
- Performance: scene data in Params (not SBT) for fast parameter updates
- Uses OptiXContext via composition

### API boundary

The public API is everything in `io.github.lene.optix` and `io.github.lene.optix.api` that is
not `private[optix]`. The `private[optix]` members (the `*Native` methods the API traits call,
the native handle) are internal: they compile to public bytecode, so a class declared in the
package, or hand-written Java, can reach them, but they change without notice and MiMa does not
guard them. Declare no classes in `io.github.lene.optix` (optix-jni#76). A caller's test that
needs fault injection or the IAS update counters uses `io.github.lene.optix.testing.OptiXTestHooks`.

### Directory Structure

```
optix-jni/src/main/
  native/
    CMakeLists.txt          # CMake build config
    OptiXContext.cpp        # Low-level OptiX wrapper
    OptiXWrapper.cpp        # High-level scene renderer
    JNIBindings.cpp         # JNI interface
    include/
      OptiXContext.h
      OptiXWrapper.h
      OptiXData.h           # Shared data structures (Params, SBT)
      OptiXConstants.h      # Magic number constants
    shaders/
      optix_shaders.cu      # Aggregated CUDA shader entrypoint
      hit_curve.cu          # Built-in round cubic B-spline curve hit shaders
    tests/
      OptiXContextTest.cpp  # Google Test suite (16 tests)

  scala/io/github/lene/optix/
    OptiXRenderer.scala     # Main Scala API

target/native/x86_64-linux/
  bin/
    liboptixjni.so          # Compiled JNI shared library
    optix_shaders.ptx       # Compiled CUDA kernels
```

**IMPORTANT:** `optix_shaders.cu` is the compiled CUDA entrypoint. The files under
`native/shaders/` are included from that aggregate file; do not compile them
individually.

### Key Components

**OptiXContext** (`OptiXContext.h/.cpp`):
- `initialize()`/`destroy()` - Device context lifecycle
- `createModuleFromPTX()`/`destroyModule()` - Shader compilation
- `createRaygenProgramGroup()`, `createMissProgramGroup()`, `createHitgroupProgramGroup()`
- `createCurveHitgroupProgramGroup()` - Built-in round cubic B-spline curve hit groups
- `createPipeline()`/`destroyPipeline()` - Pipeline assembly
- `buildCustomPrimitiveGAS()`, `buildCurveGAS()`/`destroyGAS()` - Geometry acceleration
- `createRaygenSBTRecord()`, `createMissSBTRecord()`, `createHitgroupSBTRecord()`
- `launch()` - OptiX kernel execution

**OptiXWrapper** (`OptiXWrapper.h/.cpp`):
- `setSphere()`, `setSphereColor()`, `setIOR()`, `setScale()` - Scene config
- `setCamera()`, `setLight()`, `setPlane()` - Environment
- `addCurveInstance(points, widths, material)` - World-space cubic B-spline curves
- `render()` - High-level rendering (builds pipeline if needed, returns RGBA image)

**JNI Interface** (`JNIBindings.cpp`, `OptiXRenderer.scala`):
- Per-instance native handles (multiple renderer instances supported)
- Error propagation via return codes
- Functional-style library loading with Try monad

**Shaders** (`optix_shaders.cu` plus included shader files):
- Ray generation, miss, closest hit, custom primitive intersection, built-in curve hit groups
- Reads scene data from Params struct (not SBT) for performance
- Compiled to PTX at build time

### Build Process

1. sbt-jni plugin detects `CMakeLists.txt`
2. CMake compiles C++/CUDA to PTX
3. Google Test suite runs (16 C++ tests)
4. Artifacts copied to `target/native/*/bin/`
5. Scala loads native library via functional loader with Try monad

**Note:** sbt-jni runs CMake every compile, but CMake skips unchanged files. Minimal output via `-Wno-dev`, `--log-level=WARNING`, `CMAKE_INSTALL_MESSAGE LAZY`.

## Local Development

Setting up CUDA, OptiX, the driver, Java and sbt from scratch is documented once for the whole
workspace in `../docs/INSTALLATION_FROM_SCRATCH.md`.

Build and native-linkage troubleshooting — PTX-not-found, `libcudart.so.13` linkage, stale
`optix-jni/target/native`, OptiX/driver mismatches — is collected in
`../menger/docs/TROUBLESHOOTING.md`. It is written from a full workspace checkout (it refers to
`optix-jni/` as a sibling), so run those commands from the workspace root.

### Native tests and the sanitizers

`sbt test` builds and runs the C++ tests (`optixcontext_test`, Google Test) before the Scala ones.
The Radiance loader's tests (`HdrLoaderTest`) need no GPU and also have their own host-only target,
`hdr_loader_test`, which can be built with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake -S src/main/native -B build-asan -DOPTIX_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-asan --target hdr_loader_test
./build-asan/hdr_loader_test
```

CMake fetches Google Test and stb_image on the first configure (offline: point
`FETCHCONTENT_SOURCE_DIR_GOOGLETEST` and `FETCHCONTENT_SOURCE_DIR_STB` at existing checkouts and
set `FETCHCONTENT_FULLY_DISCONNECTED=ON`). With `OPTIX_SANITIZE` the test skips its timing
assertion. No CI job runs this yet.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MENGER_OPTIX_CACHE` | Custom OptiX cache directory path | `/var/tmp/OptixCache_<username>` |
| `MENGER_OPTIX_DEBUG` | `1` turns on launch diagnostics: OptiX validation mode, stack-overflow / trace-depth exceptions, and an exception program that prints the exception code and launch index. Slow; for debugging only | unset (off) |

### Cache Management

OptiX uses a disk cache to speed up pipeline compilation. The cache is stored in `/var/tmp/OptixCache_<username>/` by default.

**Cache Corruption Recovery:**
The renderer automatically detects cache corruption (SQLite database errors) and clears the corrupted cache. A fresh cache is rebuilt on the next render.

**Custom Cache Location:**
Set `MENGER_OPTIX_CACHE` to use a different cache directory:
```bash
export MENGER_OPTIX_CACHE=/path/to/cache
```

**Manual Cache Clearing:**
If you encounter persistent issues, manually clear the cache:
```bash
rm -rf /var/tmp/OptixCache_$(whoami)
```
