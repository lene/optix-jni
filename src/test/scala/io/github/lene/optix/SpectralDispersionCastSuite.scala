package io.github.lene.optix

import menger.common.Color
import menger.common.ImageSize
import menger.common.Material
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** optix-jni#126: a dispersive material must not tint the picture. Each ray carries one
  * wavelength and is multiplied by that wavelength's colour; accumulated over frames the
  * multipliers have to average to white. Before the fix they averaged to about (1.76, 0.95,
  * 0.70), and a ray that entered and left a solid was multiplied twice, so a dispersive glass
  * sphere settled to an orange-brown.
  *
  * The same sphere is rendered in plain and in dispersive glass against a neutral grey
  * background, 32 accumulated frames each. Every ray the glass refracts or reflects ends at the
  * background or at the sphere's own surface, so a cast in the sphere's region can only come from
  * the wavelength tint.
  *
  * The mean can only be white where the renderer's 8-bit clamp does not cut the tint. The tint
  * of a single wavelength peaks at about 8 times its mean, and the clamp sits on the tinted value,
  * so the share of the mean that survives falls with the brightness of what the glass refracts
  * (computed for the refracted component, over the continuous wavelength range):
  *
  * {{{
  *   background (linear grey)   0.12   0.30   0.60   0.90   1.00
  *   red survives               1.00   0.93   0.61   0.45   0.42
  *   green survives             1.00   0.89   0.57   0.41   0.38
  *   blue survives              1.00   0.70   0.43   0.31   0.28
  * }}}
  *
  * so against a bright background a dispersive sphere is still 40 to 60 % too dark and shifted
  * towards orange. This suite therefore renders on a dim background, where the clamp never bites
  * (0.12 times the peak tint of 7.75 stays below 1), and does not cover the bright case.
  */
class SpectralDispersionCastSuite extends AnyFlatSpec with Matchers with RendererFixture:

  private val imageSize = ImageSize(200, 200)
  private val accumulatedFrames = 32
  private val backgroundGrey = 0.12f
  /** The sphere has radius 1 at distance 5: it covers about 11 degrees of a 60 degree view, a disc
    * of roughly 38 px radius in the 200 px image. The region measured stays well inside it. */
  private val regionRadiusPx = 30
  /** What the dispersive sphere may differ from plain glass in the mean of any channel. Both
    * renderings are deterministic (the wavelengths come from a pixel hash), so this is no noise
    * margin. The residue is quantisation, at most one level of a mean of 29 (3.4 %, in
    * practice 0.6 %): the tint is rounded to whole levels, and the 32 wavelengths of a pixel
    * sample the range coarsely. The defect was a factor of 1.3 to 2.7. */
  private val relativeTolerance = 0.03
  /** Standard deviation of the sphere region's colour over its pixels, in 8-bit levels, that a
    * single dispersive frame must show in some channel: every pixel has its own wavelength, so
    * the tints scatter the pixels. Plain glass over a uniform background has none. */
  private val minSpreadOfDispersion = 20.0
  private val maxSpreadOfPlainGlass = 1.0

  private def regionPixels(image: Array[Byte]): Seq[ImageValidation.RGB] =
    val centre = imageSize.width / 2
    for
      y <- 0 until imageSize.height
      x <- 0 until imageSize.width
      if (x - centre) * (x - centre) + (y - centre) * (y - centre) <= regionRadiusPx * regionRadiusPx
    yield ImageValidation.getRGBAt(image, imageSize, x, y)

  private def channels(image: Array[Byte]): Seq[Seq[Int]] =
    val pixels = regionPixels(image)
    Seq(pixels.map(_.r), pixels.map(_.g), pixels.map(_.b))

  private def meanColour(image: Array[Byte]): Seq[Double] =
    channels(image).map(c => c.sum.toDouble / c.size)

  /** Largest standard deviation over the three channels. */
  private def spread(image: Array[Byte]): Double =
    channels(image).map: c =>
      val mean = c.sum.toDouble / c.size
      math.sqrt(c.map(v => (v - mean) * (v - mean)).sum / c.size)
    .max

  private def setUpScene(material: Material, antialiasing: Boolean, frames: Int): Unit =
    renderer.clearAllInstances()
    renderer.clearPlanes()
    renderer.setBackgroundColor(backgroundGrey, backgroundGrey, backgroundGrey)
    renderer.setCamera(
      Vector[3](0f, 0f, 5f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 60f
    )
    renderer.setLight(Vector[3](0f, 0f, -1f), 1.0f)
    renderer.addSphereInstance(Vector[3](0f, 0f, 0f), material)
    renderer.setAntialiasing(enabled = antialiasing, maxDepth = 2, threshold = 0.1f)
    renderer.setAccumulationFrames(frames)

  private def render(
    material: Material, frames: Int = accumulatedFrames, antialiasing: Boolean = false
  ): Array[Byte] =
    setUpScene(material, antialiasing, frames)
    renderImage(imageSize)

  "A dispersive glass sphere" should "show no colour cast against plain glass after 32 frames" in:
    val plain = meanColour(render(Material.Glass))
    val dispersive = meanColour(render(Material.GlassDispersive))
    info(f"plain glass mean RGB      (${plain(0)}%.2f, ${plain(1)}%.2f, ${plain(2)}%.2f)")
    info(f"dispersive glass mean RGB (${dispersive(0)}%.2f, ${dispersive(1)}%.2f, ${dispersive(2)}%.2f)")
    plain.zip(dispersive).foreach: (p, d) =>
      d should (be >= p * (1 - relativeTolerance) and be <= p * (1 + relativeTolerance))

  it should "scatter the colours of a single frame, so the tint is applied at all" in:
    setUpScene(Material.GlassDispersive, antialiasing = false, frames = 1)
    val stats = renderer.renderWithStats(imageSize).get
    stats.spectralRays should be > 0L
    val dispersiveSpread = spread(stats.image)
    val plainSpread = spread(render(Material.Glass, frames = 1))
    info(f"1 frame, colour spread in the sphere region: dispersive $dispersiveSpread%.2f, plain $plainSpread%.2f")
    dispersiveSpread should be > minSpreadOfDispersion
    plainSpread should be < maxSpreadOfPlainGlass

  it should "scatter the colours of a single frame under antialiasing too" in:
    // Every antialiasing sample ray of a pixel carries the pixel's wavelength; if they lose it,
    // the sphere shows no fringes at all with antialiasing on.
    val dispersiveSpread = spread(render(Material.GlassDispersive, frames = 1, antialiasing = true))
    info(f"1 frame, antialiasing on, colour spread in the sphere region: dispersive $dispersiveSpread%.2f")
    dispersiveSpread should be > minSpreadOfDispersion

  it should "scatter the colours of a single frame behind a fully transparent sphere" in:
    // The fully transparent sphere's continuation rays carry the wavelength on to the glass.
    setUpScene(Material.GlassDispersive, antialiasing = false, frames = 1)
    renderer.addSphereInstance(Vector[3](0f, 0f, 2f), Material(Color(1f, 1f, 1f, 0f), 1.0f))
    val dispersiveSpread = spread(renderImage(imageSize))
    info(f"1 frame, behind a transparent sphere, colour spread in the sphere region: $dispersiveSpread%.2f")
    dispersiveSpread should be > minSpreadOfDispersion
