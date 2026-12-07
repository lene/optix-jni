package io.github.lene.optix.caustics

import io.github.lene.optix.ImageValidation
import io.github.lene.optix.OptiXRenderer
import io.github.lene.optix.RendererFixture
import menger.common.Const
import menger.common.ImageSize
import menger.common.Material
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** `setCausticsIntensity` (lene/menger#66, F69): a scale of the caustic radiance alone.
  *
  * The scene is the proven-visible framing of CausticsReferenceSuite (a radius-1 glass sphere over
  * the floor, a directional light straight down, the camera at (0, 4, 8)), with the light dimmed
  * to 3 as in CausticsCoverageSuite.causticRelativeChroma: at the reference light 500 the caustic
  * is 350 times past white, every pixel clips, and a scale cannot be seen in the image. The
  * photon trace is deterministic, so two renders of one scene differ only by the intensity.
  */
class CausticsIntensitySuite extends AnyFlatSpec with Matchers with RendererFixture:

  private val imageSize: ImageSize = ImageSize(200, 150)
  private val photonsPerIter = 100000
  private val causticIterations = 4
  private val dimLight = 3.0f
  // Pixels at this level or above may have clipped; they say nothing about a scale.
  private val clipThreshold = 250
  // Below this many levels of added light the 8-bit quantization is as large as the signal.
  private val minAddedLevels = 6
  // So small that the caustic adds well under one level anywhere: the image without its light.
  private val negligibleIntensity = 0.0001f

  private val sphereTransform: Array[Float] =
    Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)

  private def setupGlassScene(): Unit =
    renderer.clearAllInstances()
    renderer.addSphereInstance(sphereTransform, Material.Glass)
    renderer.clearPlanes()
    renderer.addPlane(1, positive = true, Const.defaultFloorPlaneY)
    renderer.setCamera(
      Vector[3](0.0f, 4.0f, 8.0f),
      Vector[3](0.0f, 0.0f, 0.0f),
      Vector[3](0.0f, -1.0f, 0.0f),
      45.0f
    )
    renderer.setLight(Vector[3](0.0f, -1.0f, 0.0f), dimLight)

  private def render(): Array[Byte] = renderer.renderWithStats(imageSize).get.image

  /** The scene with caustics on, at the renderer's current intensity setting. */
  private def renderWithCaustics(): Array[Byte] =
    setupGlassScene()
    renderer.enableCaustics(photonsPerIter, causticIterations)
    render()

  private def renderWithoutCaustics(): Array[Byte] =
    setupGlassScene()
    renderer.disableCaustics()
    render()

  /** Per pixel: the levels (r + g + b) of the image. */
  private def levels(image: Array[Byte]): IndexedSeq[Int] =
    for
      y <- 0 until imageSize.height
      x <- 0 until imageSize.width
    yield
      val rgb = ImageValidation.getRGBAt(image, imageSize, x, y)
      rgb.r + rgb.g + rgb.b

  private def brightestChannel(image: Array[Byte], index: Int): Int =
    val rgb = ImageValidation.getRGBAt(image, imageSize, index % imageSize.width, index / imageSize.width)
    math.max(rgb.r, math.max(rgb.g, rgb.b))

  behavior of "setCausticsIntensity"

  it should "render bit-identically to the default at intensity 1" in:
    val byDefault = renderWithCaustics()
    withClue("two renders of one scene differ, so the scene is not deterministic and the " +
      "comparison below would prove nothing. ") {
      renderWithCaustics() shouldEqual byDefault
    }
    renderer.setCausticsIntensity(1.0f)
    renderWithCaustics() shouldEqual byDefault

  /** The scene with caustics at `intensity`, and at an intensity too small to show: what lies
    * between them is the caustic's own light, free of the shadow that glass casts when caustics
    * are on (which a comparison with caustics off would count in). */
  private def renderAt(intensity: Float): Array[Byte] =
    renderer.setCausticsIntensity(intensity)
    renderWithCaustics()

  /** How much more light the caustic adds at `intensity` than at `reference`, over the pixels
    * where it shows (at least `minAddedLevels` at the reference) and neither render is clipped. */
  private def addedLightRatio(intensity: Float, reference: Float): Double =
    val none = levels(renderAt(negligibleIntensity))
    val referenceImage = renderAt(reference)
    val image = renderAt(intensity)
    val referenceLevels = levels(referenceImage)
    val imageLevels = levels(image)
    val measured = none.indices.filter(i =>
      brightestChannel(referenceImage, i) < clipThreshold &&
        brightestChannel(image, i) < clipThreshold &&
        referenceLevels(i) - none(i) >= minAddedLevels)
    withClue("too few visible, unclipped caustic pixels to measure a ratio. ") {
      measured.length should be > 50
    }
    val ratio = measured.map(i => imageLevels(i) - none(i)).sum.toDouble /
      measured.map(i => referenceLevels(i) - none(i)).sum
    info(f"intensity $intensity adds $ratio%.3f times the light of intensity $reference over ${measured.length} pixels")
    ratio

  it should "double the light the caustic adds at intensity 2" in:
    addedLightRatio(2.0f, 1.0f) should (be >= 1.95 and be <= 2.05)

  it should "scale down as well: intensity 0.5 adds about half the light" in:
    addedLightRatio(0.5f, 1.0f) should (be >= 0.475 and be <= 0.525)

  /** The light the caustic adds, summed over the image: |image at intensity 5 - image at a
    * negligible one|, in 8-bit levels. */
  private def causticLevels(): Long =
    val strong = renderAt(5.0f)
    val none = renderAt(negligibleIntensity)
    strong.indices.map(i => math.abs((strong(i) & 0xff) - (none(i) & 0xff)).toLong).sum

  // Bounds of the denoised caustic's light against the same render without the denoiser
  // (optix-jni#140). The denoiser smooths a caustic's bright core into its surroundings, so the
  // sum over the image is not exactly the same; measured 1.081 (1,279,316
  // against 1,183,362 levels), so the band is 0.8 to 1.25.
  private val denoisedShareBand = (0.8, 1.25)

  private def differingBytes(a: Array[Byte], b: Array[Byte]): Int =
    a.indices.count(i => a(i) != b(i))

  /** The caustic's light with denoising on and `frames` accumulated frames, as a share of the
    * light without the denoiser, after proving that the denoiser ran: with it on, the image
    * without caustic light (intensity at the negligible value, so no caustic is in it to be
    * compared) differs from the one without it. If the denoiser cannot be created the renderer
    * falls back to the plain path silently, and a share of 1 would prove nothing. */
  private def denoisedShare(frames: Int): Double =
    val plainNone = renderAt(negligibleIntensity)
    val plain = causticLevels()
    renderer.setAccumulationFrames(frames)
    renderer.setDenoisingEnabled(true)
    renderer.isDenoisingEnabled shouldBe true
    val denoisedNone = renderAt(negligibleIntensity)
    val changed = differingBytes(plainNone, denoisedNone)
    withClue("the denoiser did not run: the render with denoising on equals the one without. ") {
      changed should be > 1000
    }
    val denoised = causticLevels()
    withClue("the denoised render shows no caustic: the denoise path dropped what the caustic pass added. ") {
      denoised should be > 0L
    }
    val share = denoised.toDouble / plain
    info(f"$frames frame(s): caustic light $plain levels without the denoiser, $denoised with it, " +
      f"share $share%.3f; the denoiser changed $changed bytes elsewhere")
    share

  it should "keep the caustic, and its intensity, when denoising is on (optix-jni#140)" in:
    denoisedShare(frames = 1) should (be >= denoisedShareBand._1 and be <= denoisedShareBand._2)

  it should "keep the caustic when denoising accumulated frames (optix-jni#140)" in:
    denoisedShare(frames = 4) should (be >= denoisedShareBand._1 and be <= denoisedShareBand._2)

  it should "survive every change of the caustics configuration" in:
    renderer.setCausticsIntensity(2.0f)
    val reference = renderWithCaustics()
    // Switch caustics off and on again, and re-apply the configuration, as menger does per scene.
    renderWithoutCaustics()
    renderer.setCaustics(true, photonsPerIter / 2, causticIterations + 1, 0.5f, 0.6f)
    renderer.setCaustics(false, 0, 0, 0.0f, 0.0f)
    renderWithCaustics() shouldEqual reference

  it should "return to the default 1 when the renderer is reinitialized, like every setting" in:
    renderer.setCausticsIntensity(2.0f)
    renderer.reinitialize(renderer.maxInstances) shouldBe true
    val afterReinitialize = renderWithCaustics()
    renderer.reinitialize(renderer.maxInstances) shouldBe true
    withClue("two renders after a reinitialize differ, or the intensity survived it. ") {
      renderWithCaustics() shouldEqual afterReinitialize
    }
    renderer.setCausticsIntensity(1.0f)
    val explicitOne = renderWithCaustics()
    val differing = afterReinitialize.indices.count(i => afterReinitialize(i) != explicitOne(i))
    withClue(s"$differing bytes differ between the default after reinitialize and an explicit 1. ") {
      afterReinitialize shouldEqual explicitOne
    }

  it should "reject an intensity that is not a positive normal float, or above 100" in:
    val subnormal = java.lang.Float.MIN_NORMAL / 2
    val bad = Seq(0f, -1f, Float.NaN, Float.PositiveInfinity, Float.NegativeInfinity, 100.5f,
      subnormal, java.lang.Float.MIN_VALUE)
    bad.foreach: intensity =>
      withClue(s"intensity $intensity: ") {
        an[IllegalArgumentException] should be thrownBy renderer.setCausticsIntensity(intensity)
      }

  it should "accept the ends of its range" in:
    noException should be thrownBy renderer.setCausticsIntensity(java.lang.Float.MIN_NORMAL)
    noException should be thrownBy renderer.setCausticsIntensity(OptiXRenderer.MaxCausticsIntensity)

  it should "reject a bad intensity without a native renderer, before it reaches native code" in:
    val uninitialized = new OptiXRenderer()
    an[IllegalArgumentException] should be thrownBy uninitialized.setCausticsIntensity(-1f)
    an[IllegalArgumentException] should be thrownBy uninitialized.setCausticsIntensity(Float.NaN)
