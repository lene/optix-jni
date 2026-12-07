package io.github.lene.optix

import java.security.MessageDigest

import io.github.lene.optix.ImageValidation.RGB
import menger.common.Color
import menger.common.ImageSize
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import scala.util.Using

/** Vertex stride 12 carries a per-vertex RGBA that multiplies the material's colour and alpha
  * (lene/menger#192). It goes in through the raw `setTriangleMeshNative` because menger-common's
  * `TriangleMeshData` accepts strides up to 9 until the pin moves past 0.4.1.
  */
class VertexColourSuite extends AnyFlatSpec with Matchers:

  private val Size = ImageSize(200, 200)
  private val QuadHalfExtent = 1.2f
  /** Where to look at a corner: this fraction of the way from the centre to it. */
  private val CornerFraction = 0.85
  /** Half the image height in world units at the quad's distance (camera 4 away, fov 45). */
  private val HalfViewHeight = 4.0 * math.tan(math.toRadians(22.5))
  private val Stride8 = 8
  private val Stride12 = 12
  /** SHA-256 prefix of the stride-8 quad's render, taken before the stride-12 change. */
  private val Stride8QuadDigest = "b34d6c61e42e832a"
  private val Red = Array(1f, 0f, 0f, 1f)
  private val Green = Array(0f, 1f, 0f, 1f)
  private val Blue = Array(0f, 0f, 1f, 1f)
  private val White = Array(1f, 1f, 1f, 1f)

  // Counter-clockwise from the bottom left: the quad's corners and their uvs.
  private val corners = Seq((-1f, -1f, 0f, 0f), (1f, -1f, 1f, 0f), (1f, 1f, 1f, 1f), (-1f, 1f, 0f, 1f))
  private val quadIndices = Array(0, 1, 2, 0, 2, 3)

  private def quadVertices(colours: Seq[Array[Float]]): Array[Float] =
    corners.zip(colours).flatMap { case ((cx, cy, u, v), rgba) =>
      Seq(cx * QuadHalfExtent, cy * QuadHalfExtent, 0f, 0f, 0f, 1f, u, v) ++ rgba
    }.toArray

  private def quadVerticesStride8: Array[Float] = quadVertices(Seq.fill(4)(Array.empty[Float]))

  private def render(
    vertices: Array[Float], stride: Int, material: Material = Material(Color(1f, 1f, 1f, 1f), 1.0f),
    texture: Option[(Array[Byte], Int)] = None, floorY: Option[Float] = None
  ): Array[Byte] =
    Using.resource(new OptiXRenderer()): r =>
      r.initialize() shouldBe true
      r.setCamera(Vector[3](0f, 0f, 4f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 45f)
      // Straight at the quad, or, over a floor, down and in so that the quad shades it
      r.setLight(if floorY.isDefined then Vector[3](0f, -0.6f, -0.8f) else Vector[3](0f, 0f, -1f), 1f)
      r.setBackgroundColor(0f, 0f, 0f)
      floorY.foreach(y => r.addPlaneSolidColor(1, true, y, 0.8f, 0.8f, 0.8f))
      r.setTriangleMeshNative(vertices, 4, quadIndices, 2, stride) shouldBe 0
      val textureIndex = texture.map((data, size) => r.uploadTexture("vertex-colour", data, size, size))
        .getOrElse(TextureIndex.NoTexture)
      val _ = r.addTriangleMeshInstance(
        Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f), material, textureIndex)
      r.render(Size)

  /** The pixel `fraction` of the way from the quad's centre to the corner `(cx, cy)`. The camera's
    * right is `up x view`, so looking down -z world +x is on the image's left. */
  private def pixelAt(image: Array[Byte], cx: Int, cy: Int, fraction: Double = CornerFraction): RGB =
    def toPixel(c: Int, flip: Int): Int =
      (Size.width / 2 + flip * c * fraction * QuadHalfExtent / HalfViewHeight * Size.width / 2).round.toInt
    ImageValidation.getRGBAt(image, Size, toPixel(cx, -1), toPixel(cy, -1))

  private def digest(image: Array[Byte]): String =
    MessageDigest.getInstance("SHA-256").digest(image).map(b => f"${b & 0xFF}%02x").mkString.take(16)

  private def withGpu(body: => Unit): Unit =
    assume(OptiXRenderer.isLibraryLoaded, "OptiX native library not loaded")
    body

  "A stride-12 quad with red, green, blue and white corners" should "render each corner in its colour" in:
    withGpu:
      val image = render(quadVertices(Seq(Red, Green, White, Blue)), Stride12)
      val (red, green, white, blue) = (pixelAt(image, -1, -1), pixelAt(image, 1, -1), pixelAt(image, 1, 1),
        pixelAt(image, -1, 1))
      info(s"corners red $red green $green white $white blue $blue")
      red.r should be > 100
      red.g should be < red.r / 3
      red.b should be < red.r / 3
      green.g should be > 100
      green.r should be < green.g / 3
      green.b should be < green.g / 3
      blue.b should be > 100
      blue.r should be < blue.b / 3
      blue.g should be < blue.b / 3
      white.min should be > 100
      white.max - white.min should be < 30

  it should "interpolate between the corners" in:
    withGpu:
      val image = render(quadVertices(Seq(Red, Green, White, Blue)), Stride12)
      val halfway = ImageValidation.getRGBAt(image, Size, 100, 100 + ((1.0 * QuadHalfExtent / HalfViewHeight) * 100 * 0.85).toInt)
      info(s"halfway between red and green (bottom edge): $halfway")
      halfway.r should be > 60
      halfway.g should be > 60
      halfway.b should be < 40

  it should "render a vertex with alpha 0.2 see-through, background showing" in:
    withGpu:
      val seeThrough = Array(1f, 1f, 1f, 0.2f)
      val image = render(quadVertices(Seq(White, White, seeThrough, White)), Stride12)
      val (opaque, faded) = (pixelAt(image, -1, -1), pixelAt(image, 1, 1))
      info(s"opaque corner $opaque, alpha 0.2 corner $faded, background 0")
      opaque.min should be > 100
      faded.max should be < opaque.min / 2

  it should "render the same as stride 8 when every vertex is opaque white" in:
    withGpu:
      val plain = render(quadVerticesStride8, Stride8)
      val white = render(quadVertices(Seq.fill(4)(White)), Stride12)
      info(s"stride 8 digest ${digest(plain)}, stride 12 white digest ${digest(white)}")
      white shouldBe plain

  it should "act as the material alpha for the shading and the shadow it casts" in:
    withGpu:
      val (alpha, floor) = (0.15f, Some(-1.5f))
      def uniform(a: Float) = quadVertices(Seq.fill(4)(Array(1f, 1f, 1f, a)))
      val vertexAlpha = render(uniform(alpha), Stride12, floorY = floor)
      val materialAlpha = render(quadVerticesStride8, Stride8, Material(Color(1f, 1f, 1f, alpha), 1.0f),
        floorY = floor)
      val opaque = render(quadVerticesStride8, Stride8, floorY = floor)
      val maxDifference = vertexAlpha.indices.map(i => math.abs((vertexAlpha(i) & 0xFF) - (materialAlpha(i) & 0xFF))).max
      val againstOpaque = vertexAlpha.indices.map(i => math.abs((vertexAlpha(i) & 0xFF) - (opaque(i) & 0xFF))).max
      info(s"max channel difference vertex alpha vs material alpha: $maxDifference; vs opaque: $againstOpaque")
      againstOpaque should be > 50
      maxDifference should be <= 2

  it should "tint a coloured material" in:
    withGpu:
      val yellow = Material(Color(1f, 1f, 0f, 1f), 1.0f)
      val image = render(quadVertices(Seq.fill(4)(Array(0f, 1f, 1f, 1f))), Stride12, yellow)
      val centre = ImageValidation.getRGBAt(image, Size, 100, 100)
      info(s"yellow material, cyan vertices: $centre")
      centre.g should be > 100
      centre.r should be < centre.g / 3
      centre.b should be < centre.g / 3

  it should "multiply the colour after the texture lookup" in:
    withGpu:
      val size = 4
      val greenTexture = Array.tabulate[Byte](size * size * 4)(i => if i % 4 == 1 || i % 4 == 3 then 0xFF.toByte else 0.toByte)
      val untinted = render(quadVertices(Seq.fill(4)(White)), Stride12, texture = Some((greenTexture, size)))
      val redTinted = render(quadVertices(Seq.fill(4)(Red)), Stride12, texture = Some((greenTexture, size)))
      val (before, after) = (ImageValidation.getRGBAt(untinted, Size, 100, 100), ImageValidation.getRGBAt(redTinted, Size, 100, 100))
      info(s"green texture, white vertices $before, red vertices $after")
      before.g should be > 100
      after.max should be < before.g / 4

  "A stride-8 quad" should "render as it did before stride 12 existed" in:
    withGpu:
      digest(render(quadVerticesStride8, Stride8)) shouldBe Stride8QuadDigest
