package io.github.lene.optix

import menger.common.ImageSize
import menger.common.Material
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** optix-jni#126: a dispersive material must not tint the picture. Each ray carries one
  * wavelength and is multiplied by that wavelength's colour; accumulated over frames the
  * multipliers have to average to white. Before the fix they averaged to about (1.76, 0.95,
  * 0.70), so a dispersive glass sphere settled to an orange-brown.
  *
  * The same sphere is rendered in plain and in dispersive glass against a neutral grey
  * background, 32 accumulated frames each. Every ray the glass refracts or reflects ends at the
  * background or at the sphere's own surface, so a cast in the sphere's region can only come from
  * the wavelength tint.
  */
class SpectralDispersionCastSuite extends AnyFlatSpec with Matchers with RendererFixture:

  private val imageSize = ImageSize(200, 200)
  private val accumulatedFrames = 32
  /** Dim on purpose: the renderer clamps every colour to 8 bits, and the wavelength tints peak
    * at about 8 times their mean. At 0.12 (31 of 255) no tinted channel reaches 255, so the mean
    * is the tint's own mean, not what the clamp leaves of it. */
  private val backgroundGrey = 0.12f
  /** The sphere has radius 1 at distance 5: it covers about 11 degrees of a 60 degree view, a disc
    * of roughly 38 px radius in the 200 px image. The region measured stays well inside it. */
  private val regionRadiusPx = 30
  /** A mean over 32 wavelengths per pixel and thousands of pixels is not exact: the 32 wavelengths
    * are a coarse sample of the range, and the glass bends rays by wavelength, so the sphere is not
    * a uniform tint of the background. 5 % of the plain glass's channel mean separates that from
    * the cast of the defect: against plain glass the sphere came out at 2.7 times the red, 2.0 times the
    * green and 1.3 times the blue. */
  private val relativeTolerance = 0.05

  private def meanColour(image: Array[Byte]): Seq[Double] =
    val centre = imageSize.width / 2
    val pixels = for
      y <- 0 until imageSize.height
      x <- 0 until imageSize.width
      if (x - centre) * (x - centre) + (y - centre) * (y - centre) <= regionRadiusPx * regionRadiusPx
    yield ImageValidation.getRGBAt(image, imageSize, x, y)
    Seq(pixels.map(_.r), pixels.map(_.g), pixels.map(_.b)).map(c => c.sum.toDouble / pixels.size)

  private def render(material: Material): Seq[Double] =
    renderer.clearAllInstances()
    renderer.clearPlanes()
    renderer.setBackgroundColor(backgroundGrey, backgroundGrey, backgroundGrey)
    renderer.setCamera(
      Vector[3](0f, 0f, 5f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 60f
    )
    renderer.setLight(Vector[3](0f, 0f, -1f), 1.0f)
    renderer.addSphereInstance(Vector[3](0f, 0f, 0f), material)
    renderer.setAntialiasing(enabled = false, maxDepth = 2, threshold = 0.1f)
    renderer.setAccumulationFrames(accumulatedFrames)
    meanColour(renderImage(imageSize))

  "A dispersive glass sphere" should "show no colour cast against plain glass after 32 frames" in:
    val plain = render(Material.Glass)
    val dispersive = render(Material.GlassDispersive)
    info(f"plain glass mean RGB      (${plain(0)}%.2f, ${plain(1)}%.2f, ${plain(2)}%.2f)")
    info(f"dispersive glass mean RGB (${dispersive(0)}%.2f, ${dispersive(1)}%.2f, ${dispersive(2)}%.2f)")
    plain.zip(dispersive).foreach: (p, d) =>
      d should (be >= p * (1 - relativeTolerance) and be <= p * (1 + relativeTolerance))
