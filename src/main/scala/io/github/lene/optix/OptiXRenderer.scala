package io.github.lene.optix

import java.io.FileOutputStream
import java.io.InputStream

import scala.util.Try

import com.typesafe.scalalogging.LazyLogging
import menger.common.Color
import menger.common.ImageSize
import menger.common.Vector
import menger.common.toArray
import menger.common.{Light => CommonLight}

// Light source types (must match C++ LightType enum)
private object LightTypeJNI:
  val DIRECTIONAL: Int = 0  // Parallel rays from infinity (sun-like), no distance attenuation
  val POINT: Int = 1         // Radiate from position, inverse-square falloff
  val AREA: Int = 2          // Finite-size disk emitter, soft shadows via multi-sample

/** Area-light shape ids passed through JNI to the native renderer. */
object AreaLightShape:
  /** Circular disk emitter. This is the only supported area-light shape. */
  val DISK: Int = 0

/** JNI light payload consumed by native `OptiXRenderer.setLights`.
  *
  * The class must remain accessible to JNI as `io/github/lene/optix/Light`.
  * Direction arrays are used by directional lights; position arrays are used by
  * point and area lights. RGB color channels and intensity are linear values.
  */
case class Light(
  lightType: Int,
  direction: Array[Float],
  position: Array[Float],
  color: Array[Float],
  intensity: Float,
  shape: Int = AreaLightShape.DISK,
  normal: Array[Float] = Array(0f, -1f, 0f),
  radius: Float = 1.0f,
  shadowSamples: Int = 4
)

// Private helper to convert common.Light to JNI representation
private def toJNILight(light: CommonLight): Light =
  light match
    case CommonLight.Directional(dir, color, intensity) =>
      Light(
        lightType = LightTypeJNI.DIRECTIONAL,
        direction = dir.toArray,
        position = Array(0f, 0f, 0f),  // Unused for directional
        color = color.toRGBArray,
        intensity = intensity
      )
    case CommonLight.Point(pos, color, intensity) =>
      Light(
        lightType = LightTypeJNI.POINT,
        direction = Array(0f, 0f, 0f),  // Unused for point
        position = pos.toArray,
        color = color.toRGBArray,
        intensity = intensity
      )
    case CommonLight.Area(pos, norm, radius, shape, color, intensity, samples) =>
      Light(
        lightType = LightTypeJNI.AREA,
        direction = Array(0f, 0f, 0f),  // Unused for area
        position = pos.toArray,
        color = color.toRGBArray,
        intensity = intensity,
        shape = shape.id,
        normal = norm.toArray,
        radius = radius,
        shadowSamples = samples
      )

/** Per-frame ray counters returned by the native renderer.
  *
  * Counters are monotonically accumulated for a single render call. Depth fields
  * report the deepest and shallowest recursive ray depths reached in that frame.
  * `frameMs` is elapsed render time in milliseconds.
  */
case class RayStats(
  totalRays: Long,
  primaryRays: Long,
  reflectedRays: Long,
  refractedRays: Long,
  shadowRays: Long,
  aaRays: Long,
  aaStackOverflows: Long,
  spectralRays: Long,
  maxDepthReached: Int,
  minDepthReached: Int,
  frameMs: Float
):
  /** Milliseconds per million rays (0 if no rays traced). */
  def msPerMray: Float =
    if totalRays == 0L then 0.0f
    else frameMs / (totalRays.toFloat / 1_000_000f)

/** Progressive photon mapping caustics counters from native OptiX code.
  *
  * The field order matches `CausticsStats` in `OptiXData.h`. Flux fields are
  * linear energy estimates; timing fields are milliseconds for the corresponding
  * caustics stage.
  */
case class CausticsStats(
  // C1: Photon emission
  photonsEmitted: Long,
  photonsTowardSphere: Long,
  // C2: Sphere hit rate
  sphereHits: Long,
  sphereMisses: Long,
  // C3: Refraction events
  refractionEvents: Long,
  tirEvents: Long,
  // C4: Deposition
  photonsDeposited: Long,
  hitPointsWithFlux: Long,
  // C5: Energy conservation
  totalFluxEmitted: Double,
  totalFluxDeposited: Double,
  totalFluxAbsorbed: Double,
  totalFluxReflected: Double,
  // C6: Convergence metrics
  avgRadius: Float,
  minRadius: Float,
  maxRadius: Float,
  fluxVariance: Float,
  // C7: Brightness metrics
  maxCausticBrightness: Float,
  avgFloorBrightness: Float,
  // Timing
  hitPointGenerationMs: Float,
  photonTracingMs: Float,
  radianceComputationMs: Float
):
  // Derived metrics for validation
  def sphereHitRate: Double =
    if photonsTowardSphere > 0 then sphereHits.toDouble / photonsTowardSphere else 0.0

  def energyConservationError: Double =
    if totalFluxEmitted > 0 then
      val totalOutput = totalFluxDeposited + totalFluxAbsorbed + totalFluxReflected
      math.abs(totalOutput - totalFluxEmitted) / totalFluxEmitted
    else 0.0

  def fresnelTransmission: Double =
    if totalFluxEmitted > 0 then totalFluxDeposited / totalFluxEmitted else 0.0

/** How the caustics hit-point buffer was used by the last caustics render.
  *
  * The buffer holds one hit point per pixel, so `dropped` is 0 unless a pass takes more than one
  * slot per pixel.
  *
  * @param collected diffuse hits that got a slot in the hit-point buffer
  * @param dropped diffuse hits that found the buffer full and got no caustics
  */
case class HitPointStats(collected: Long, dropped: Long)

/** Image and ray-statistics result for one render.
  *
  * @param image row-major RGBA8 image bytes, length `width * height * 4`
  * @param totalRays total rays traced during the frame
  * @param primaryRays camera rays launched from the image plane
  * @param reflectedRays recursive reflection rays
  * @param refractedRays recursive transmission/refraction rays
  * @param shadowRays visibility rays used for direct-light shadow testing
  * @param aaRays extra adaptive antialiasing rays
  * @param aaStackOverflows adaptive antialiasing stack overflow count
  * @param maxDepthReached deepest recursive ray depth reached
  * @param minDepthReached shallowest recursive ray depth reached
  * @param frameMs elapsed frame time in milliseconds
  */
case class RenderResult(
  image: Array[Byte],
  totalRays: Long,
  primaryRays: Long,
  reflectedRays: Long,
  refractedRays: Long,
  shadowRays: Long,
  aaRays: Long,
  aaStackOverflows: Long,
  spectralRays: Long,
  maxDepthReached: Int,
  minDepthReached: Int,
  frameMs: Float
):
  def stats: RayStats = RayStats(
    totalRays,
    primaryRays,
    reflectedRays,
    refractedRays,
    shadowRays,
    aaRays,
    aaStackOverflows,
    spectralRays,
    maxDepthReached,
    minDepthReached,
    frameMs
  )

/** Axis-aligned clipping or ground plane description.
  *
  * `axis` uses native axis ids (`0 = x`, `1 = y`, `2 = z`). `positive` selects
  * the positive-facing side and `value` is the plane offset along that axis.
  */
case class PlaneSpec(axis: Int, positive: Boolean, value: Float)

/** Two-color checker pattern used by plane helpers. */
case class CheckerPattern(color1: Color, color2: Color)

/** High-level Scala facade for the native OptiX renderer.
  *
  * A renderer owns one native `OptiXWrapper` handle after [[initialize]] succeeds.
  * Call [[dispose]] when the renderer is no longer needed; calling [[initialize]]
  * more than once is idempotent, and calling [[reinitialize]] disposes the old
  * handle before creating a new one.
  *
  * Typical render flow: construct the renderer, call [[initialize]], upload scene
  * geometry and material state, configure camera/lights/render options, call
  * [[renderWithStats]] or [[render]], then call [[dispose]]. Scene units are
  * application-defined world units. Angles are degrees unless a method name
  * explicitly describes a 4D rotation parameter.
  *
  * Usage contract (optix-jni#72):
  *  - Initialized: [[ensureAvailable]] returns an initialized renderer or throws
  *    [[OptiXNotAvailableException]]. Any other call on a renderer that is not initialized, or
  *    was disposed, throws `IllegalStateException`; nothing is skipped silently.
  *  - Failures: a native failure throws [[OptiXException]]; after a sticky CUDA error every
  *    call, on every renderer in the process, throws [[OptiXContextLostException]]. Only a new
  *    process recovers.
  *  - Threads: one thread at a time per renderer. [[dispose]] may come from another thread; it
  *    waits for the calls in flight.
  *  - Ownership: the renderer owns its native state; dispose it (it is `AutoCloseable`). There is
  *    no GC safety net here, unlike the low-level [[api.OptiXHandle]]s: JNI finds the native state
  *    through this object's `nativeHandle` field, so a Cleaner, which must not reference the
  *    object, would need a second, handle-based dispose path in native code.
  */
class OptiXRenderer
  extends OptiXSphereApi
  with OptiXMeshApi
  with OptiXPlaneApi
  with OptiXTextureApi
  with OptiXRenderApi
  with AutoCloseable
  with LazyLogging:

  // Native handle to the C++ OptiXWrapper instance (0 = not initialized).
  // JNI reads/writes this field by name via GetFieldID/SetLongField, which bypasses Scala
  // access control — so `private[optix]` (CR-11) narrows write access to the package without
  // affecting the native handle lookup. `@volatile` keeps the handle visible across threads;
  // lifecycle transitions that swap it are serialized by `lifecycleLock`.
  // This var is required by the JNI handle pattern - no functional alternative exists.
  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  @volatile private[optix] var nativeHandle: Long = 0L

  // Derive initialization state from nativeHandle (0 = not initialized)
  private[optix] def isInitialized: Boolean = nativeHandle != 0L

  // ---- Lifecycle @native declarations ----
  // `ptxPath`: the extracted shader PTX, tried before the developer fallbacks ("" = none).
  @native private def initializeNative(maxInstances: Int, ptxPath: String): Boolean
  @native private def disposeNative(): Unit

  // ---- Single-sphere legacy @native declarations ----
  @native private[optix] def setSphere(x: Float, y: Float, z: Float, radius: Float): Unit
  @native private[optix] def setSphereColorNative(r: Float, g: Float, b: Float, a: Float): Unit

  // ---- Camera/scene @native declarations ----
  @native private def setCameraNative(eye: Array[Float], lookAt: Array[Float], up: Array[Float], horizontalFovDegrees: Float): Unit
  /** Sets native render target dimensions in pixels. */
  @native def updateImageDimensions(width: Int, height: Int): Unit

  /** Sets the legacy single-sphere index of refraction.
    *
    * @deprecated Use the IAS multi-object path with [[Material]] instead.
    */
  @deprecated("Use IAS multi-object path with Material", "0.1.5")
  @native def setIOR(ior: Float): Unit

  /** Sets the legacy single-sphere scale multiplier.
    *
    * @deprecated Use the IAS multi-object path instead.
    */
  @deprecated("Use IAS multi-object path", "0.1.5")
  @native def setScale(scale: Float): Unit

  // ---- Lights @native declarations ----
  @native private def setLight(direction: Array[Float], intensity: Float): Unit
  @native private def setLights(lights: Array[Light]): Unit
  /** Enables or disables direct-light shadow rays. */
  @native def setShadows(enabled: Boolean): Unit
  @native private def setTransparentShadowsNative(enabled: Boolean): Unit
  @native private def setBackgroundColorNative(r: Float, g: Float, b: Float): Unit
  @native private def setFogNative(density: Float, r: Float, g: Float, b: Float): Unit
  @native private[optix] def setToneMappingNative(operatorId: Int, exposure: Float): Unit
  @native private[optix] def setIBLNative(enabled: Boolean, strength: Float, samples: Int): Unit
  @native private[optix] def setIBLSunExclusionNative(
    enabled: Boolean, x: Float, y: Float, z: Float, halfAngleDegrees: Float): Unit
  @native private[optix] def setAmbientNative(occlusion: Boolean, samples: Int, radius: Float): Unit
  @native private[optix] def setAccumulationFramesNative(n: Int): Unit
  @native private def setDenoisingEnabledNative(enabled: Boolean): Unit

  /** Enables or disables the integrated OptiX HDR denoiser.
    *
    * When enabled the renderer routes the accumulated frame through the OptiX denoiser.
    * With tone mapping on, the frame was tone mapped where it was shaded (surfaces,
    * background and caustics alike), so the denoiser sees display values; the final
    * conversion to bytes does not map them again. Disabled by default; existing render
    * output is unchanged when off.
    *
    * @throws IllegalStateException before [[initialize]] or after [[dispose]] (optix-jni#72:
    *         this used to be skipped silently)
    */
  def setDenoisingEnabled(enabled: Boolean): Unit =
    setDenoisingEnabledNative(enabled)

  @native private def isDenoisingEnabledNative: Boolean

  /** Returns `true` when the integrated denoiser is currently enabled.
    *
    * @throws IllegalStateException before [[initialize]] or after [[dispose]]
    */
  def isDenoisingEnabled: Boolean =
    isDenoisingEnabledNative

  // ---- Custom-geometry SPI (Task 1.1d) ----
  // Register an external primitive (compiled to PTX) as a runtime geometry type,
  // then instance it. This is the optix-jni side of the seam that will let
  // menger-geometry supply its 4D fractal shaders without optix-jni knowing them.
  // Requires initialize() first (the module is built in the renderer's context).
  // Optional shadow/photon entries use "" for "none". The published io.github.lene.optix
  // API stays Java-interoperable (no scala.Option) — enforced by menger's ArchUnit rule.
  def registerCustomGeometry(
      ptx: Array[Byte],
      intersectionEntry: String,
      closestHitEntry: String,
      shadowClosestHitEntry: String = "",
      shadowAnyHitEntry: String = "",
      photonClosestHitEntry: String = ""): Int =
    registerCustomGeometryNative(
      ptx, intersectionEntry, closestHitEntry,
      blankToNull(shadowClosestHitEntry), blankToNull(shadowAnyHitEntry), blankToNull(photonClosestHitEntry))

  private def blankToNull(s: String): String = if s.isEmpty then null else s

  // customData: an optional per-instance blob the registrant's IS reads back
  // (Task 1.1c). Empty = none. The registered shader casts it to its own struct.
  def addCustomGeometryInstance(
      typeId: Int,
      aabbMin: Array[Float],
      aabbMax: Array[Float],
      transform: Array[Float],
      customData: Array[Byte] = Array.emptyByteArray): InstanceId =
    instanceOf("addCustomGeometryInstance",
      addCustomGeometryInstanceNative(typeId, aabbMin, aabbMax, transform, customData))

  // Set PBR material on any instance (built-in or custom). Custom instances start
  // white; a registrant calls this so its shader reads colour/PBR via
  // getInstanceMaterialPBR exactly like built-ins. Throws IllegalArgumentException for an
  // instance that does not exist.
  def setInstanceMaterial(
      instanceId: InstanceId,
      r: Float, g: Float, b: Float, a: Float, ior: Float,
      roughness: Float = 0.5f, metallic: Float = 0.0f, specular: Float = 0.5f,
      emission: Float = 0.0f, filmThickness: Float = 0.0f,
      cauchyA: Float = 0.0f, cauchyB: Float = 0.0f): Unit =
    requireKnown("setInstanceMaterial", instanceId, setInstanceMaterialNative(
      instanceId.value,
      MaterialPayload.of(r, g, b, a, ior, roughness, metallic, specular, emission,
        filmThickness, cauchyA, cauchyB)))

  // Replace an instance's 4x3 row-major transform (same layout as add*Instance).
  // Cheap: the next render copies the instance records into the existing buffers and refits the
  // top-level IAS -- no rebuild, no reallocation, no GAS (optix-jni#66). Use it to
  // move/rotate an existing object per frame instead of re-adding it. Throws
  // IllegalArgumentException for an unknown instance id, or unless the length is 12.
  def setInstanceTransform(instanceId: InstanceId, transform: Array[Float]): Unit =
    requireKnown("setInstanceTransform", instanceId, setInstanceTransformNative(instanceId.value, transform))

  // Set how much of a triangle instance is present, 0..1 (default 1), separate from its
  // material's alpha: coverage c renders c * the instance + (1 - c) * what lies behind it, for
  // every material. Fades an instance in or out; for a refractive material alpha is absorption
  // and can't do that. Cheap like setInstanceTransform. Throws IllegalArgumentException for an
  // unknown instance id, or outside [0, 1].
  def setInstanceCoverage(instanceId: InstanceId, coverage: Float): Unit =
    require(coverage >= 0f && coverage <= 1f, s"coverage must be in [0, 1], got $coverage")
    requireKnown("setInstanceCoverage", instanceId, setInstanceCoverageNative(instanceId.value, coverage))

  // Show or hide an instance (default visible). A hidden instance stays in the scene but no ray
  // hits it -- camera, shadow or caustics photon -- and no photon is aimed at it; it can be
  // shown again, and other instances keep their ids (unlike removeInstance). Cheap like
  // setInstanceTransform. Renders a scene in alternative versions without rebuilding it, e.g.
  // the two levels of a fractional sponge, mixed afterwards. Throws IllegalArgumentException for
  // an unknown instance id.
  def setInstanceVisible(instanceId: InstanceId, visible: Boolean): Unit =
    requireKnown("setInstanceVisible", instanceId, setInstanceVisibleNative(instanceId.value, visible))

  // Overwrite a custom instance's per-instance blob in place (Task 1.1c update path).
  // Cheap: no GAS/IAS rebuild when the blob size is unchanged. Used for per-frame
  // updates such as a 4D fractal's projection (eye/screen/rotation). Throws
  // IllegalArgumentException for an unknown instance or a blob of another size.
  def updateCustomGeometryInstanceData(instanceId: InstanceId, customData: Array[Byte]): Unit =
    requireKnown("updateCustomGeometryInstanceData", instanceId,
      updateCustomGeometryInstanceDataNative(instanceId.value, customData))

  // An add*Instance call's native result: the new instance, or -1 on a native failure that
  // threw nothing itself (menger#110: callers passed -1 on as an id).
  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  private[optix] def instanceOf(what: String, raw: Int): InstanceId =
    if raw < 0 then throw new OptiXException(s"$what failed with code $raw")
    InstanceId(raw)

  // A per-instance update's native result: -1 means the instance does not exist (removed, or
  // from another renderer). It was returned and ignored (menger#103).
  private def requireKnown(what: String, instanceId: InstanceId, rc: Int): Unit =
    require(rc >= 0, s"$what: no such instance ${instanceId.value} (code $rc)")

  @native private def registerCustomGeometryNative(
      ptxBytes: Array[Byte], isEntry: String, chEntry: String,
      shadowChEntry: String, shadowAhEntry: String, photonChEntry: String): Int
  @native private def addCustomGeometryInstanceNative(
      typeId: Int, aabbMin: Array[Float], aabbMax: Array[Float], transform: Array[Float],
      customData: Array[Byte]): Int
  @native private def setInstanceMaterialNative(
      instanceId: Int, material: Array[Float]): Int
  @native private def setInstanceTransformNative(
      instanceId: Int, transform: Array[Float]): Int
  @native private def setInstanceCoverageNative(instanceId: Int, coverage: Float): Int
  @native private def setInstanceVisibleNative(instanceId: Int, visible: Boolean): Int
  @native private def updateCustomGeometryInstanceDataNative(
      instanceId: Int, customData: Array[Byte]): Int

  // ---- Texture @native declarations (called from OptiXTextureApi) ----
  @native private[optix] def setEnvironmentMapNative(textureIndex: Int): Unit
  @native private[optix] def setProceduralTextureNative(instanceId: Int, proceduralType: Int, proceduralScale: Float): Unit
  @native private[optix] def setObjectFrameNative(instanceId: Int, worldToLocal: Array[Float]): Unit
  @native private[optix] def setMapTexturesNative(instanceId: Int, normalTextureIndex: Int, roughnessTextureIndex: Int,
    metallicTextureIndex: Int, aoTextureIndex: Int, heightTextureIndex: Int): Unit
  @native private[optix] def setImageTextureNative(instanceId: Int, imageTextureIndex: Int): Unit
  @native private[optix] def uploadTextureNative(name: String, imageData: Array[Byte], width: Int, height: Int): Int
  @native private[optix] def updateTextureNative(
      textureIndex: Int,
      imageData: Array[Byte],
      width: Int,
      height: Int
  ): Int
  @native private[optix] def uploadTextureFromFileNative(path: String): Int
  @native private[optix] def releaseTexturesNative(): Unit

  // ---- Render @native declarations ----
  /** Configures adaptive antialiasing.
    *
    * @param maxDepth maximum adaptive subdivision depth
    * @param threshold color-difference threshold that triggers extra samples
    */
  @native def setAntialiasing(enabled: Boolean, maxDepth: Int, threshold: Float): Unit

  /** Sets the maximum recursive reflection/refraction ray depth. */
  @native def setMaxRayDepth(depth: Int): Unit

  /** Sets the smallest weight a radiance ray may have and still be traced.
    *
    * A ray's weight is the product of the blend factors of all branches above it: the share of a
    * coverage-blended face that its pass-through ray carries, a reflection's metallic share, the
    * Fresnel share of a reflected or refracted ray. A branch that would fall below `weight` is
    * not traced; its colour is taken as zero (or, for a pass-through, the face's own colour). The
    * default is 1/256: such a branch changes an 8-bit pixel by less than one step, and a stack of
    * semi-transparent metallic layers otherwise costs rays in the order of layers to the power
    * of the ray depth (optix-jni#118).
    *
    * @param weight cutoff in [0, 1]; 0 switches the cutoff off (every branch is traced)
    * @throws IllegalArgumentException when `weight` is outside [0, 1] or NaN
    */
  @native def setMinRayWeight(weight: Float): Unit

  /** Configures progressive photon-mapping caustics.
    *
    * @param photonsPerIter photons emitted per iteration
    * @param iterations number of photon-map iterations
    * @param initialRadius initial photon gather radius in world units
    * @param alpha progressive radius reduction coefficient
    */
  @native def setCaustics(
    enabled: Boolean,
    photonsPerIter: Int,
    iterations: Int,
    initialRadius: Float,
    alpha: Float
  ): Unit
  /** Scales the radiance of the caustics, leaving everything else as it is: 2 doubles the radiance a
    * caustic adds to the image, 0.5 halves it. The default 1 is the physical caustic and renders
    * bit-identically to a renderer that never called this. A setting of its own: it survives
    * [[setCaustics]], [[disableCaustics]] and the rest of the caustics configuration, and is
    * forgotten, like every setting, when the renderer is [[reinitialize]]d.
    *
    * The scale applies to the radiance, before the tone map, and the image is clamped after it.
    * With no tone mapping (the default) the displayed value is therefore scaled too, up to white;
    * past white a higher intensity widens the saturated core instead of brightening it. Under
    * Reinhard or ACES the displayed value is not scaled by the factor: those curves compress it.
    *
    * @param intensity radiance factor in (0, 100]; use [[disableCaustics]] for none
    * @throws IllegalArgumentException when `intensity` is NaN, below the smallest normal float
    *         (zero, negative and subnormal included), or above 100
    */
  def setCausticsIntensity(intensity: Float): Unit =
    require(
      intensity >= java.lang.Float.MIN_NORMAL && intensity <= OptiXRenderer.MaxCausticsIntensity,
      s"caustics intensity must be in (0, ${OptiXRenderer.MaxCausticsIntensity.toInt}], got $intensity")
    setCausticsIntensityNative(intensity)

  @native private def setCausticsIntensityNative(intensity: Float): Unit
  @native private[optix] def getCausticsStatsNative(): CausticsStats
  @native private[optix] def getHitPointStatsNative(): HitPointStats

  /** Renders an RGBA8 frame and native ray statistics for the given dimensions.
    *
    * Current native error paths may return `null`; Task 26.4 tracks replacing
    * that contract with `Option[RenderResult]`.
    */
  @native def renderWithStats(width: Int, height: Int): RenderResult

  // optix-jni#85: `visible` is passes x instances, row-major; see renderMix.
  @native private[optix] def renderMixNative(
      width: Int, height: Int, instanceIds: Array[Int], visible: Array[Boolean],
      weights: Array[Double]): RenderResult

  // ---- Diagnostics ----
  /** Free device memory in bytes (`cudaMemGetInfo`). For leak-assertion tests: a create/render/
    * dispose or clear→re-add loop should return this to ~baseline. Device-global, but exposed as an
    * instance method so a live CUDA context is guaranteed. */
  @native def freeGpuMemoryBytes(): Long

  // ---- Plane @native declarations (called from OptiXPlaneApi) ----
  @native private[optix] def clearPlanesNative(): Unit
  @native private[optix] def addPlaneNative(axis: Int, positive: Boolean, value: Float): Unit
  @native private[optix] def addPlaneSolidColorNative(
    axis: Int, positive: Boolean, value: Float, r: Float, g: Float, b: Float): Unit
  @native private[optix] def addPlaneCheckerColorsNative(
    axis: Int, positive: Boolean, value: Float,
    r1: Float, g1: Float, b1: Float, r2: Float, g2: Float, b2: Float): Unit
  @native private[optix] def addPlaneSolidColorWithMaterialNative(
    axis: Int, positive: Boolean, value: Float,
    r: Float, g: Float, b: Float,
    roughness: Float, metallic: Float, specular: Float, emission: Float,
    textureIndex: Int): Unit
  @native private[optix] def addPlaneCheckerColorsWithMaterialNative(
    axis: Int, positive: Boolean, value: Float,
    r1: Float, g1: Float, b1: Float, r2: Float, g2: Float, b2: Float,
    roughness: Float, metallic: Float, specular: Float, emission: Float,
    textureIndex: Int): Unit

  // ---- Triangle mesh @native declarations (called from OptiXMeshApi) ----
  // Appends a mesh; returns its index (>= 0), or -1 on native failure.
  @native private[optix] def setTriangleMeshNative(
    vertices: Array[Float],
    numVertices: Int,
    indices: Array[Int],
    numTriangles: Int,
    vertexStride: Int
  ): Int

  @native private[optix] def setProjectedMeshNative(
    facesData: Array[Float],
    numFaces: Int,
    vertsPerFace: Int,
    uvs: Array[Float],         // null permitted
    eyeW: Float,
    screenW: Float,
    rotXW: Float,
    rotYW: Float,
    rotZW: Float,
    centerX: Float,
    centerY: Float,
    centerZ: Float
  ): Int

  // Test hook (#41): the next setProjectedMesh fails as if its readback had (-2).
  @native private[optix] def failNextProjectionReadbackNative(): Unit

  // Test hook (optix-jni#63): the caustics photon targets, (x, y, z, radius) per target.
  @native private[optix] def causticTargetsNative(): Array[Float]

  // Test hook: the n-th device allocation from now on fails (process-wide; 0 disarms).
  @native private[optix] def failNextDeviceAllocationsNative(n: Int): Unit

  // Test hooks for the process-wide CUDA context-lost latch (optix-jni#73).
  @native private[optix] def simulateContextLostNative(reason: String): Unit
  @native private[optix] def clearContextLostNative(): Unit

  @native private[optix] def updateMesh4DProjectionNative(
    meshIndex: Int,
    eyeW: Float,
    screenW: Float,
    rotXW: Float,
    rotYW: Float,
    rotZW: Float,
    centerX: Float,
    centerY: Float,
    centerZ: Float
  ): Int

  @native private[optix] def setTriangleMeshColorNative(r: Float, g: Float, b: Float, a: Float): Unit
  /** Sets the legacy single triangle-mesh index of refraction.
    *
    * @deprecated Use [[addTriangleMeshInstance]] with [[Material]] instead.
    */
  @deprecated("Use addTriangleMeshInstance with Material", "0.1.5")
  @native def setTriangleMeshIOR(ior: Float): Unit

  /** Removes the legacy single triangle mesh from native scene state.
    *
    * @deprecated Use [[clearAllInstances]] for IAS-mode scenes instead.
    */
  @deprecated("Use clearAllInstances for IAS-mode scenes", "0.1.5")
  @native def clearTriangleMesh(): Unit

  /** Returns whether legacy single triangle-mesh state is present.
    *
    * @deprecated Legacy single-mesh API. No IAS-mode equivalent needed.
    */
  @deprecated("Legacy single-mesh API", "0.1.5")
  @native def hasTriangleMesh(): Boolean

  @native private[optix] def updateCpuTriangleMeshNative(
    meshIndex: Int,
    vertices: Array[Float], numVertices: Int,
    indices: Array[Int], numTriangles: Int,
    vertexStride: Int
  ): Int

  @native private[optix] def updateCpuTriangleMeshAttributesNative(
    meshIndex: Int,
    vertices: Array[Float], firstVertex: Int, vertexCount: Int,
    vertexStride: Int
  ): Int

  // ---- IAS instance @native declarations (called from OptiXMeshApi / OptiXPlaneApi) ----
  // Material crosses as a single packed float[] (see MaterialPayload) — one length-checked
  // array per entry instead of ~12 positional floats (Sprint 35 Task 3.1 / F2).
  @native private[optix] def addSphereInstanceNative(
    transform: Array[Float],
    material: Array[Float]
  ): Int

  @native private[optix] def addTriangleMeshInstanceNative(
    transform: Array[Float],
    material: Array[Float],
    textureIndex: Int
  ): Int

  @native private[optix] def updateCylinderInstancesNative(
    ids: Array[Int],
    p0s: Array[Float],
    p1s: Array[Float],
    radii: Array[Float]
  ): Int

  @native private[optix] def addCylinderInstanceNative(
    p0_x: Float, p0_y: Float, p0_z: Float,
    p1_x: Float, p1_y: Float, p1_z: Float,
    radius: Float,
    material: Array[Float]
  ): Int

  @native private[optix] def addConeInstanceNative(
    apex_x: Float, apex_y: Float, apex_z: Float,
    base_x: Float, base_y: Float, base_z: Float,
    radius: Float,
    material: Array[Float]
  ): Int

  @native private[optix] def addCurveInstanceNative(
    points: Array[Float],
    widths: Array[Float],
    numPoints: Int,
    material: Array[Float]
  ): Int

  @native private[optix] def addRecursiveIASSpongeInstanceNative(
    level: Int,
    transform: Array[Float],
    material: Array[Float],
    textureIndex: Int
  ): Int

  @native private[optix] def addNestedInstanceNative(
    leafMesh: Array[Int],
    childOffsets: Array[Int],
    children: Array[Int],
    transforms: Array[Float],
    root: Int,
    transform: Array[Float],
    material: Array[Float],
    textureIndex: Int
  ): Int

  /** Removes one IAS instance by id. Invalid ids are ignored by native code. */
  @native def removeInstance(instanceId: InstanceId): Unit

  /** Removes all IAS instances from native scene state. A plain method around the native call,
    * so a subclass that keeps per-instance state of its own can override it and call `super`
    * (Scala 3 does not allow `super` calls to a native method). */
  def clearAllInstances(): Unit = clearAllInstancesNative()
  @native private def clearAllInstancesNative(): Unit

  /** Returns the number of currently active IAS instances. */
  @native def getInstanceCount(): Int

  /** `[full IAS builds, in-place IAS updates]` since initialization, or `null` when not
    * initialized: a test can tell an instance change that refits from one that rebuilds
    * (optix-jni#66). */
  @native private[optix] def iasUpdateCountsNative(): Array[Long]

  /** `[sub-IASes of nested instances built so far, live, retired (replaced, kept until the next
    * IAS build), device bytes held by live and retired]`, or `null` when not initialized: lets a
    * test tell a rebuild from a reuse, and a leak from a clean free (lene/menger#210). */
  @native private[optix] def nestedSubIASStatsNative(): Array[Long]

  /** Returns whether native rendering uses IAS instance mode. */
  @native def isIASMode(): Boolean

  /** Enables or disables native IAS instance mode. */
  @native def setIASMode(enabled: Boolean): Unit

  @native private[optix] def addPlaneInstanceNative(
    normal_x: Float, normal_y: Float, normal_z: Float,
    distance: Float,
    material: Array[Float],
    r2: Float, g2: Float, b2: Float,
    solidColor: Int, checkerSize: Float
  ): Int

  // ---- Camera ----
  /** Sets the camera in world space.
    *
    * @param eye camera position
    * @param lookAt target point
    * @param up camera up vector
    * @param horizontalFovDegrees horizontal field of view in `(0, 180)` degrees
    */
  def setCamera(eye: Vector[3], lookAt: Vector[3], up: Vector[3], horizontalFovDegrees: Float): Unit =
    require(
      horizontalFovDegrees > 0 && horizontalFovDegrees < 180,
      s"Horizontal FOV must be in range (0, 180), got $horizontalFovDegrees"
    )
    setCameraNative(eye.toArray, lookAt.toArray, up.toArray, horizontalFovDegrees)

  /** Sets native render target dimensions from an [[menger.common.ImageSize]]. */
  def updateImageDimensions(size: ImageSize): Unit =
    updateImageDimensions(size.width, size.height)

  // ---- Lights ----
  /** Sets one directional light for backward-compatible callers.
    *
    * @param direction direction the light travels, in world space ((0, -1, 0) shines down)
    * @param intensity linear light intensity multiplier
    */
  def setLight(direction: Vector[3], intensity: Float): Unit =
    setLight(direction.toArray, intensity)

  /** Replaces the native light list.
    *
    * Supports directional, point, and disk-area lights from `menger.common.Light`.
    */
  def setLights(lights: Array[CommonLight]): Unit =
    val jniLights = lights.map(toJNILight)
    setLights(jniLights)

  /** Enables Beer-Lambert attenuation for transparent shadow rays. */
  def setTransparentShadows(enabled: Boolean): Unit =
    setTransparentShadowsNative(enabled)

  /** Sets linear RGB background color used by miss shaders. */
  def setBackgroundColor(r: Float, g: Float, b: Float): Unit =
    setBackgroundColorNative(r, g, b)

  /** Sets exponential fog density and linear RGB fog color. */
  def setFog(density: Float, r: Float, g: Float, b: Float): Unit =
    setFogNative(density, r, g, b)

  // ---- Lifecycle ----
  // Serializes lifecycle transitions (initialize/dispose/reinitialize) so a handle swap is
  // atomic with respect to other lifecycle calls: no window where a concurrent caller observes
  // or frees a half-swapped handle (CR-6). A dispose from another thread waits for native calls
  // in flight: the JNI layer holds a read/write lock, shared by every call and exclusive for
  // initialize/dispose (optix-jni#71). Rendering itself is thread-confined — use one renderer per
  // thread; OptiX contexts are not safe for concurrent launches on a shared handle.
  private val lifecycleLock = new Object

  private val instanceCapacity = new java.util.concurrent.atomic.AtomicInteger(0)

  /** IAS instance capacity of the current native handle (the `maxInstances` it was last
    * initialized or reinitialized with); 0 while uninitialized. Lets callers skip a
    * [[reinitialize]] -- a full native teardown and rebuild -- when capacity already suffices.
    */
  def maxInstances: Int = instanceCapacity.get

  /** Initializes the native OptiX wrapper if it is not already initialized.
    *
    * The method is idempotent: after a successful initialization, later calls
    * return `true` without creating another native handle. `maxInstances` sets
    * the initial IAS instance capacity.
    */
  def initialize(maxInstances: Int = 64): Boolean =
    lifecycleLock.synchronized:
      if isInitialized then
        true  // Already initialized, return success
      else
        val result = initializeNative(maxInstances, OptiXRenderer.extractedPtxPath)
        instanceCapacity.set(if result then maxInstances else 0)
        if !result then
          logger.error("Failed to initialize OptiX renderer")
        result

  /** Reinitializes the renderer with a new IAS instance capacity.
    *
    * Disposes the current native handle, if one exists, and creates a new one. The
    * dispose-then-create swap runs under [[lifecycleLock]] as one critical section, so no
    * other lifecycle caller sees the intermediate uninitialized state. Use this when scene
    * analysis determines a higher instance limit is needed.
    */
  def reinitialize(newMaxInstances: Int): Boolean =
    lifecycleLock.synchronized:
      if isInitialized then
        disposeNative()
      val result = initializeNative(newMaxInstances, OptiXRenderer.extractedPtxPath)
      instanceCapacity.set(if result then newMaxInstances else 0)
      if !result then
        logger.error("Failed to re-initialize OptiX renderer")
      result

  /** Releases native resources owned by this renderer.
    *
    * The renderer can be initialized again after disposal. Calling `dispose` on
    * an uninitialized renderer is a no-op, and concurrent `dispose` calls are safe
    * (serialized by [[lifecycleLock]]); the second sees the handle already cleared.
    */
  def dispose(): Unit =
    lifecycleLock.synchronized:
      if isInitialized then
        disposeNative()
      instanceCapacity.set(0)

  /** Releases native resources; [[AutoCloseable]] alias for [[dispose]] so a renderer can be
    * used with `scala.util.Using` or Java try-with-resources (CR-6). */
  override def close(): Unit = dispose()

  /** Returns whether the native library loads and OptiX initialization succeeds. */
  def isAvailable: Boolean =
    Try(initialize()).recover:
      case e: UnsatisfiedLinkError =>
        logger.warn("OptiX native library not available", e)
        false
      case e: Exception =>
        logger.error("Error checking OptiX availability", e)
        false
    .getOrElse(false)

  /** Ensures OptiX is available and returns this renderer. Throws [[OptiXNotAvailableException]] on failure. */
  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  def ensureAvailable(): OptiXRenderer =
    if !OptiXRenderer.isLibraryLoaded then
      throw OptiXNotAvailableException(
        "OptiX native library failed to load - ensure CUDA and OptiX are available"
      )
    else if !initialize() then
      throw OptiXNotAvailableException("Failed to initialize OptiX renderer")
    else
      this

/** Native-library loader and availability helpers for [[OptiXRenderer]]. */
object OptiXRenderer extends LazyLogging:
  private val libraryName = "optixjni"

  /** Upper bound of [[OptiXRenderer.setCausticsIntensity]]; `kMaxCausticsIntensity` in JniChecks.h. */
  private[optix] val MaxCausticsIntensity: Float = 100f

  // liboptixjni.so via the shared NativeLibrary loader, then extract the bundled
  // PTX (optix-jni-specific); both must succeed for the renderer to be usable.
  private val extractedPtx: Try[Option[String]] = extractPTX(NativeLibrary.platform())
  private val libraryLoaded: Boolean = NativeLibrary.load(libraryName) && extractedPtx.isSuccess

  /** Absolute path of the bundled PTX, extracted into a temp directory (optix-jni#55: it used to
    * go into `target/` under the JVM's working directory). Empty when the jar carries no PTX.
    * A String, not an Option: `private[optix]` is public in bytecode, and the JVM-facing API
    * exposes no Scala types (#59). */
  private[optix] def extractedPtxPath: String = extractedPtx.toOption.flatten.getOrElse("")

  /** Returns whether `liboptixjni.so` was loaded from `java.library.path` or the classpath. */
  def isLibraryLoaded: Boolean = libraryLoaded

  private def copyStreamToFile(stream: InputStream, out: FileOutputStream): Try[Unit] = Try:
    val buffer = new Array[Byte](8192)
    @scala.annotation.tailrec
    def copyLoop(): Unit =
      stream.read(buffer) match
        case -1 => // done
        case bytesRead =>
          out.write(buffer, 0, bytesRead)
          copyLoop()
    copyLoop()

  private def extractPTX(platform: String): Try[Option[String]] = Try:
    val ptxResourcePath = s"/native/$platform/optix_shaders.ptx"
    Option(getClass.getResourceAsStream(ptxResourcePath)) match
      case Some(ptxStream) =>
        val ptxDir = java.nio.file.Files.createTempDirectory("optix-jni-ptx").toFile
        ptxDir.deleteOnExit()
        val ptxFile = new java.io.File(ptxDir, "optix_shaders.ptx")
        ptxFile.deleteOnExit()
        val ptxOut = new FileOutputStream(ptxFile)
        try
          copyStreamToFile(ptxStream, ptxOut).get
          logger.debug(s"Extracted PTX file to: ${ptxFile.getAbsolutePath}")
          Some(ptxFile.getAbsolutePath)
        finally
          ptxOut.close()
          ptxStream.close()
      case None =>
        logger.debug(s"PTX resource not found: $ptxResourcePath")
        None

/** Raised by [[OptiXRenderer.ensureAvailable]] when native OptiX cannot be used. */
case class OptiXNotAvailableException(message: String) extends Exception(message)

/** Procedural texture ids passed to [[OptiXTextureApi.setProceduralTexture]]. */
object ProceduralType:
  val None         = 0
  val ValueNoise   = 1
  val FBM          = 2
  val Worley       = 3
  val Gradient     = 4
  val Wood         = 5
  val Marble       = 6
  val LayeredNoise = 7
  val XYZToRGB     = 8
  val HeatMap      = 9
  val Triplanar    = 10
  /** Like [[XYZToRGB]], in the instance's object frame ([[OptiXTextureApi.setObjectFrame]]):
    * each colour once over the object at scale 1, following its rotation, no mirroring. */
  val XYZToRGBLocal = 11
/** Raised when [[OptiXTextureApi.uploadTexture]] receives a negative native result code. */
case class TextureUploadException(message: String, cause: Throwable = null) extends Exception(message, cause) // scalafix:ok DisableSyntax.null
