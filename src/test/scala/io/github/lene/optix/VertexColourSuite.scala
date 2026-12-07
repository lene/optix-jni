package io.github.lene.optix

import io.github.lene.optix.ImageValidation.RGB
import io.github.lene.optix.NestedNode.Inner
import io.github.lene.optix.NestedNode.Leaf
import menger.common.Color
import menger.common.Const
import menger.common.ImageSize
import menger.common.TriangleMeshData
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import scala.util.Using

/** Vertex stride 12 carries a per-vertex RGBA that multiplies the material's colour and alpha
  * (lene/menger#192). Most tests go in through the raw `setTriangleMeshNative`; the last ones
  * through the public `addTriangleMesh` with a `TriangleMeshData` that menger-common 0.4.2
  * builds with `withColours`.
  *
  * That a stride-8 mesh renders as before was verified once, by the SHA of its render against the
  * build without stride 12; what is checked here is that a stride-12 mesh of opaque white
  * vertices renders exactly as a stride-8 one, and that vertex colour and alpha act as a
  * material's would.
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
  /** A stride-12 render of the same look as a stride-8 one agrees to this many levels per channel. */
  private val SameLookTolerance = 2
  private val FloorY = -1.5f
  private val Red = Array(1f, 0f, 0f, 1f)
  private val Green = Array(0f, 1f, 0f, 1f)
  private val Blue = Array(0f, 0f, 1f, 1f)
  private val White = Array(1f, 1f, 1f, 1f)
  private val Identity = Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)
  private val whiteMaterial = Material(Color(1f, 1f, 1f, 1f), 1.0f)

  // Counter-clockwise from the bottom left: the quad's corners and their uvs.
  private val corners = Seq((-1f, -1f, 0f, 0f), (1f, -1f, 1f, 0f), (1f, 1f, 1f, 1f), (-1f, 1f, 0f, 1f))
  private val quadIndices = Array(0, 1, 2, 0, 2, 3)
  private val rgbwCorners = Seq(Red, Green, White, Blue)

  private def quadVertices(colours: Seq[Array[Float]]): Array[Float] =
    corners.zip(colours).flatMap { case ((cx, cy, u, v), rgba) =>
      Seq(cx * QuadHalfExtent, cy * QuadHalfExtent, 0f, 0f, 0f, 1f, u, v) ++ rgba
    }.toArray

  private def quadVerticesStride8: Array[Float] = quadVertices(Seq.fill(4)(Array.empty[Float]))
  private def uniform(rgba: Array[Float]): Array[Float] = quadVertices(Seq.fill(4)(rgba))

  /** What a scene holds besides the quad: a floor under it (the quad then casts a shadow on it),
    * coloured transparent shadows, a plane behind it. */
  private case class Setting(floor: Boolean = false, colouredShadows: Boolean = false, backdrop: Boolean = false)

  /** The quad as a plain instance, or, with `nested`, as the leaf of a nested instance. */
  private def render(
    vertices: Array[Float], stride: Int, material: Material = whiteMaterial,
    texture: Option[(Array[Byte], Int)] = None, setting: Setting = Setting(), nested: Boolean = false,
    beforeRender: (OptiXRenderer, MeshSlot) => Unit = (_, _) => ()
  ): Array[Byte] =
    renderUploaded(_.setTriangleMeshNative(vertices, 4, quadIndices, 2, stride), material, texture, setting,
      nested, beforeRender)

  /** Like [[render]], with the mesh given as menger-common's `TriangleMeshData`, through the public
    * `addTriangleMesh`. */
  private def renderMesh(
    mesh: TriangleMeshData, material: Material = whiteMaterial, setting: Setting = Setting(),
    nested: Boolean = false
  ): Array[Byte] =
    renderUploaded(_.addTriangleMesh(mesh).value, material, None, setting, nested, (_, _) => ())

  private def renderUploaded(
    upload: OptiXRenderer => Int, material: Material, texture: Option[(Array[Byte], Int)], setting: Setting,
    nested: Boolean, beforeRender: (OptiXRenderer, MeshSlot) => Unit
  ): Array[Byte] =
    Using.resource(new OptiXRenderer()): r =>
      r.initialize() shouldBe true
      // Over a floor the camera looks down on it and the light comes towards the camera, so that
      // the quad's shadow falls on the floor in front of it, in view
      r.setCamera(if setting.floor then Vector[3](0f, 3f, 5f) else Vector[3](0f, 0f, 4f),
        Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 45f)
      r.setLight(if setting.floor then Vector[3](0f, -0.6f, 0.8f) else Vector[3](0f, 0f, -1f), 1f)
      r.setBackgroundColor(0f, 0f, 0f)
      r.setTransparentShadows(setting.colouredShadows)
      if setting.floor then r.addPlaneSolidColor(1, true, FloorY, 0.8f, 0.8f, 0.8f)
      if setting.backdrop then r.addPlaneSolidColor(2, true, -2f, 0.8f, 0.8f, 0.8f)
      val slot = upload(r)
      slot shouldBe 0
      val textureIndex = texture.map((data, size) => r.uploadTexture("vertex-colour", data, size, size))
        .getOrElse(TextureIndex.NoTexture)
      val _ =
        if nested then
          r.addNestedInstance(
            Array[NestedNode](Leaf(MeshSlot(slot)), Inner(Array(NestedChild(0, Identity)))), 1, Identity,
            material, textureIndex)
        else r.addTriangleMeshInstance(Identity, material, textureIndex)
      beforeRender(r, MeshSlot(slot))
      r.render(Size)

  /** The pixel `fraction` of the way from the quad's centre to the corner `(cx, cy)`. The camera's
    * right is `up x view`, so looking down -z world +x is on the image's left. */
  private def pixelAt(image: Array[Byte], cx: Int, cy: Int, fraction: Double = CornerFraction): RGB =
    def toPixel(c: Int, flip: Int): Int =
      (Size.width / 2 + flip * c * fraction * QuadHalfExtent / HalfViewHeight * Size.width / 2).round.toInt
    ImageValidation.getRGBAt(image, Size, toPixel(cx, -1), toPixel(cy, -1))

  /** The largest per-channel difference between two images, over the rows `rows`. */
  private def maxDifference(a: Array[Byte], b: Array[Byte], rows: Range = 0 until Size.height): Int =
    val width = Size.width * 4
    (for row <- rows; i <- row * width until (row + 1) * width yield math.abs((a(i) & 0xFF) - (b(i) & 0xFF))).max

  private def withGpu(body: => Unit): Unit =
    assume(OptiXRenderer.isLibraryLoaded, "OptiX native library not loaded")
    body

  /** The red, green, blue and white corners of [[rgbwCorners]], seen mirrored in x. */
  private def shouldShowRgbwCorners(image: Array[Byte]): Unit =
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

  "A stride-12 quad with red, green, blue and white corners" should "render each corner in its colour" in:
    withGpu:
      shouldShowRgbwCorners(render(quadVertices(rgbwCorners), Stride12))

  it should "interpolate between the corners" in:
    withGpu:
      val image = render(quadVertices(rgbwCorners), Stride12)
      val halfway = ImageValidation.getRGBAt(image, Size, 100, 100 + ((1.0 * QuadHalfExtent / HalfViewHeight) * 100 * 0.85).toInt)
      info(s"halfway between red and green (bottom edge): $halfway")
      halfway.r should be > 60
      halfway.g should be > 60
      halfway.b should be < 40

  it should "show its colours as the leaf of a nested instance" in:
    withGpu:
      shouldShowRgbwCorners(render(quadVertices(rgbwCorners), Stride12, nested = true))

  it should "show its colours after the mesh was updated in place from stride 8" in:
    withGpu:
      val update: (OptiXRenderer, MeshSlot) => Unit = (r, slot) =>
        r.updateCpuTriangleMeshNative(slot.value, quadVertices(rgbwCorners), 4, quadIndices, 2, Stride12) shouldBe 0
      shouldShowRgbwCorners(render(quadVerticesStride8, Stride8, beforeRender = update))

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
      render(uniform(White), Stride12) shouldBe render(quadVerticesStride8, Stride8)

  "A stride-12 quad over a floor" should "act as the material alpha for the shading and the shadow it casts" in:
    withGpu:
      val alpha = 0.15f
      val vertexAlpha = render(uniform(Array(1f, 1f, 1f, alpha)), Stride12, setting = Setting(floor = true))
      val materialAlpha = render(quadVerticesStride8, Stride8, Material(Color(1f, 1f, 1f, alpha), 1.0f),
        setting = Setting(floor = true))
      val opaque = render(quadVerticesStride8, Stride8, setting = Setting(floor = true))
      info(s"vertex alpha vs material alpha: ${maxDifference(vertexAlpha, materialAlpha)}; vs opaque: ${maxDifference(vertexAlpha, opaque)}")
      maxDifference(vertexAlpha, opaque) should be > 50
      maxDifference(vertexAlpha, materialAlpha) should be <= SameLookTolerance

  it should "multiply the vertex alpha into the material alpha" in:
    withGpu:
      val floor = Setting(floor = true)
      // material alpha x vertex alpha: 0.5 x 1 = 0.5, and 0.5 x 0.5 = 0.25, as a stride-8 material
      Seq((0.5f, 1.0f, 0.5f), (0.5f, 0.5f, 0.25f)).foreach: (material, vertex, product) =>
        val stride12 = render(uniform(Array(1f, 1f, 1f, vertex)), Stride12, Material(Color(1f, 1f, 1f, material), 1.0f),
          setting = floor)
        val stride8 = render(quadVerticesStride8, Stride8, Material(Color(1f, 1f, 1f, product), 1.0f), setting = floor)
        info(s"material alpha $material x vertex alpha $vertex vs stride 8 at $product: ${maxDifference(stride12, stride8)}")
        maxDifference(stride12, stride8) should be <= SameLookTolerance

  it should "tint the shadow it casts, as a coloured stride-8 material would" in:
    withGpu:
      val shadowed = Setting(floor = true, colouredShadows = true)
      val redGlassy = Array(1f, 0f, 0f, 0.5f)
      val tinted = render(uniform(redGlassy), Stride12, setting = shadowed)
      val reference = render(quadVerticesStride8, Stride8, Material(Color(1f, 0f, 0f, 0.5f), 1.0f), setting = shadowed)
      val untintedShadow = render(quadVerticesStride8, Stride8, Material(Color(1f, 1f, 1f, 0.5f), 1.0f), setting = shadowed)
      // The shadow falls in front of the quad, on the floor, in the image's lower half
      val floorRows = 130 until 200
      info(s"shadow rows, tinted vs red stride 8: ${maxDifference(tinted, reference, floorRows)}; " +
        s"red vs white stride 8: ${maxDifference(reference, untintedShadow, floorRows)}")
      maxDifference(reference, untintedShadow, floorRows) should be > 10
      maxDifference(tinted, reference, floorRows) should be <= SameLookTolerance

  "A stride-12 glass quad" should "render as a stride-8 one with white vertices, and differently with coloured ones" in:
    withGpu:
      val glass = Material(Color(1f, 1f, 1f, 0.5f), Const.iorGlass)
      val backdrop = Setting(backdrop = true)
      val plain = render(quadVerticesStride8, Stride8, glass, setting = backdrop)
      val white = render(uniform(White), Stride12, glass, setting = backdrop)
      val tinted = render(quadVertices(Seq(Red, Green, White, Blue).map(_.updated(3, 0.6f))), Stride12, glass,
        setting = backdrop)
      val centre = ImageValidation.getRGBAt(tinted, Size, 100, 100)
      info(s"glass, white vertices vs stride 8: ${maxDifference(white, plain)}; coloured vs white: ${maxDifference(tinted, white)}; centre $centre")
      maxDifference(white, plain) should be <= SameLookTolerance
      maxDifference(tinted, white) should be > 10
      centre.max should be > 20
      ImageValidation.getRGBAt(plain, Size, 100, 100).max should be > 20

  "A stride-12 quad" should "tint a coloured material" in:
    withGpu:
      val yellow = Material(Color(1f, 1f, 0f, 1f), 1.0f)
      val image = render(uniform(Array(0f, 1f, 1f, 1f)), Stride12, yellow)
      val centre = ImageValidation.getRGBAt(image, Size, 100, 100)
      info(s"yellow material, cyan vertices: $centre")
      centre.g should be > 100
      centre.r should be < centre.g / 3
      centre.b should be < centre.g / 3

  it should "multiply the colour after the texture lookup" in:
    withGpu:
      val size = 4
      val greenTexture = Array.tabulate[Byte](size * size * 4)(i => if i % 4 == 1 || i % 4 == 3 then 0xFF.toByte else 0.toByte)
      val untinted = render(uniform(White), Stride12, texture = Some((greenTexture, size)))
      val redTinted = render(uniform(Red), Stride12, texture = Some((greenTexture, size)))
      val (before, after) = (ImageValidation.getRGBAt(untinted, Size, 100, 100), ImageValidation.getRGBAt(redTinted, Size, 100, 100))
      info(s"green texture, white vertices $before, red vertices $after")
      before.g should be > 100
      after.max should be < before.g / 4

  private def coloured(colours: Seq[Array[Float]]): TriangleMeshData =
    TriangleMeshData.withColours(TriangleMeshData(quadVerticesStride8, quadIndices, Stride8), colours.flatten.toArray)

  "A stride-12 TriangleMeshData built with withColours" should "render its vertex colours through addTriangleMesh" in:
    withGpu:
      val mesh = coloured(rgbwCorners)
      mesh.vertexStride shouldBe Stride12
      shouldShowRgbwCorners(renderMesh(mesh))

  it should "render exactly as the same vertices through the native entry" in:
    withGpu:
      renderMesh(coloured(rgbwCorners)) shouldBe render(quadVertices(rgbwCorners), Stride12)

  it should "show its colours as the leaf of a nested instance" in:
    withGpu:
      shouldShowRgbwCorners(renderMesh(coloured(rgbwCorners), nested = true))

  it should "fade a vertex with alpha 0.2, background showing" in:
    withGpu:
      val image = renderMesh(coloured(Seq(White, White, Array(1f, 1f, 1f, 0.2f), White)))
      val (opaque, faded) = (pixelAt(image, -1, -1), pixelAt(image, 1, 1))
      info(s"opaque corner $opaque, alpha 0.2 corner $faded, background 0")
      opaque.min should be > 100
      faded.max should be < opaque.min / 2
