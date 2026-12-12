package io.github.lene.optix

import java.nio.file.Files
import java.nio.file.Paths

import menger.common.Color
import menger.common.ImageSize
import menger.common.TriangleMeshData
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** optix-jni#145: an occlusion ray ends at the first hit it meets (OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT)
  * when no instance in the scene can be charged less than full shadow, and at the nearest hit
  * otherwise (the deterministic path of optix-jni#121).
  *
  * The flags of a ray cannot be read from an image, so the scene holds a probe: a custom primitive
  * (spi_test_stub.ptx, `__intersection__spi_flag_probe`) that a ray with TERMINATE_ON_FIRST_HIT
  * passes through and every other ray hits. It hovers beside a floor patch. Camera rays and the
  * direct-light shadow rays do not carry the flag, so the probe is there for them; the patch is dark
  * where it shades the floor from the occlusion rays and as bright as an open floor where it does
  * not. The direct light is off, so the patch is its ambient fill alone.
  */
class AmbientOcclusionRayFlagsSuite extends AnyFlatSpec with Matchers with RendererFixture:

  OptiXRenderer.isLibraryLoaded shouldBe true

  private val imageSize = ImageSize(400, 300)
  private val patchHalfWidth = 6
  private val noticeableDarkening = 8.0
  private val floorAlbedo = 0.7f
  private val identity = Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)

  private def loadStubPtx(): Array[Byte] =
    Option(getClass.getResourceAsStream("/native/x86_64-linux/spi_test_stub.ptx")) match
      case Some(stream) => try stream.readAllBytes() finally stream.close()
      case None => Files.readAllBytes(Paths.get("target/native/x86_64-linux/bin/spi_test_stub.ptx"))

  /** A ball of radius 0.5 beside the point of the floor the camera looks at. */
  private def addProbe(): Unit =
    val typeId = renderer.registerCustomGeometry(
      loadStubPtx(), "__intersection__spi_flag_probe", "__closesthit__spi_stub",
      shadowClosestHitEntry = "__closesthit__spi_shadow", shadowAnyHitEntry = "__anyhit__spi_shadow")
    val toBall = Array(1f, 0f, 0f, 1f, 0f, 1f, 0f, 0.55f, 0f, 0f, 1f, 0.6f)
    val _ = renderer.addCustomGeometryInstance(
      typeId, Array(-0.6f, -0.6f, -0.6f), Array(0.6f, 0.6f, 0.6f), toBall)

  /** The camera looks at the floor point (1, 0, 0), which is the centre of the image. */
  private def floorScene(withProbe: Boolean): Unit =
    renderer.clearPlanes()
    renderer.updateImageDimensions(imageSize)
    renderer.setCamera(Vector[3](-3f, 1f, 0f), Vector[3](1f, 0f, 0f), Vector[3](0f, 1f, 0f), 60f)
    renderer.setLight(Vector[3](0f, -1f, 0f), 0.0f)
    renderer.setAmbient(AmbientModel.Occlusion())
    val _ = renderer.addPlaneInstance(
      Vector[3](0f, 1f, 0f), 0f, Material.matte(Color(floorAlbedo, floorAlbedo, floorAlbedo)))
    if withProbe then addProbe()

  /** Below the floor, where neither a camera ray nor an occlusion ray reaches it. */
  private val belowTheFloor = Vector[3](0f, -3f, 0f)

  private val translucent = Material(Color(0.3f, 0.3f, 0.3f, 0.5f), 1.0f)
  private val opaque = Material.matte(Color(0.5f, 0.5f, 0.5f))

  // A quad in the xy plane, stride 12: position, normal, uv, rgba. One corner is half transparent.
  private def quadVertices(cornerAlpha: Float): Array[Float] =
    def corner(x: Float, y: Float, alpha: Float) =
      Array(x, y, 0f, 0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f, alpha)
    corner(-1f, -1f, 1f) ++ corner(1f, -1f, 1f) ++ corner(1f, 1f, cornerAlpha) ++ corner(-1f, 1f, 1f)

  private def quadWithVertexAlpha: TriangleMeshData =
    TriangleMeshData(quadVertices(0.5f), Array(0, 1, 2, 0, 2, 3), 12)

  private val belowTheFloorTransform = Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, -3f, 0f, 0f, 1f, 0f)

  private def render(): Array[Byte] = renderer.renderWithStats(imageSize).get().image

  private def patchMean(image: Array[Byte]): Double =
    val (cx, cy) = (imageSize.width / 2, imageSize.height / 2)
    val levels = for
      y <- (cy - patchHalfWidth).until(cy + patchHalfWidth)
      x <- (cx - patchHalfWidth).until(cx + patchHalfWidth)
      channel <- 0 to 2
    yield image((y * imageSize.width + x) * 4 + channel) & 0xff
    levels.sum.toDouble / levels.size

  /** The patch of the floor without a probe: the ambient fill of a floor nothing is above. */
  private def openFloor(): Double =
    floorScene(withProbe = false)
    patchMean(render())

  "The occlusion rays of an opaque scene" should "end at the first hit, so a probe that ignores that flag does not shade the floor" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val _ = renderer.addSphereInstance(belowTheFloor, opaque)
    val shaded = patchMean(render())
    info(f"floor patch: open $open%.1f, with the probe in an opaque scene $shaded%.1f")
    shaded shouldBe open +- 0.5

  they should "ignore a transparent instance nothing can see, as a ray does" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val hidden = renderer.addSphereInstance(belowTheFloor, translucent)
    renderer.setInstanceVisible(hidden, false)
    patchMean(render()) shouldBe open +- 0.5

  "The occlusion rays of a scene with a transparent instance" should "find the nearest hit, so the probe shades the floor" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val _ = renderer.addSphereInstance(belowTheFloor, translucent)
    val shaded = patchMean(render())
    info(f"floor patch: open $open%.1f, with the probe in a scene with a transparent sphere $shaded%.1f")
    shaded should be < open - noticeableDarkening

  they should "find the nearest hit in a scene with a glass sphere" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val _ = renderer.addSphereInstance(belowTheFloor, Material.Glass)
    patchMean(render()) should be < open - noticeableDarkening

  they should "find the nearest hit in a scene with a curve, whose intersector reports other hits under the flag" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val below = (_: Float) - 3f
    val _ = renderer.addCurveInstance(
      Array(-1f, below(0f), 0f, -0.3f, below(0.5f), 0f, 0.3f, below(0.5f), 0f, 1f, below(0f), 0f),
      Array.fill(4)(0.1f), opaque)
    patchMean(render()) should be < open - noticeableDarkening

  they should "find the nearest hit in a scene with a partly covered instance" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val faded = renderer.addSphereInstance(belowTheFloor, opaque)
    renderer.setInstanceCoverage(faded, 0.5f)
    patchMean(render()) should be < open - noticeableDarkening

  they should "find the nearest hit in a scene with a mesh whose vertices are partly transparent" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val _ = renderer.addTriangleMesh(quadWithVertexAlpha)
    val _ = renderer.addTriangleMeshInstance(belowTheFloorTransform, opaque)
    patchMean(render()) should be < open - noticeableDarkening

  they should "return to the first hit once a whole-mesh attribute update leaves no vertex partly transparent" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val slot = renderer.addTriangleMesh(quadWithVertexAlpha)
    val _ = renderer.addTriangleMeshInstance(belowTheFloorTransform, opaque)
    patchMean(render()) should be < open - noticeableDarkening
    renderer.updateCpuTriangleMeshAttributes(slot, quadVertices(1f), 0, 4, 12)
    patchMean(render()) shouldBe open +- 0.5

  they should "keep the nearest hit after an attribute update of a range that leaves the translucent vertex" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val slot = renderer.addTriangleMesh(quadWithVertexAlpha)
    val _ = renderer.addTriangleMeshInstance(belowTheFloorTransform, opaque)
    renderer.updateCpuTriangleMeshAttributes(slot, quadVertices(0.5f).take(2 * 12), 0, 2, 12)
    patchMean(render()) should be < open - noticeableDarkening

  they should "return to the first hit once the transparent instance is removed" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val sphere = renderer.addSphereInstance(belowTheFloor, translucent)
    patchMean(render()) should be < open - noticeableDarkening
    renderer.removeInstance(sphere)
    patchMean(render()) shouldBe open +- 0.5

  "The occlusion rays after a transparent instance is made opaque" should "end at the first hit again" in:
    val open = openFloor()
    renderer.clearAllInstances()
    floorScene(withProbe = true)
    val sphere = renderer.addSphereInstance(belowTheFloor, translucent)
    patchMean(render()) should be < open - noticeableDarkening
    renderer.setInstanceMaterial(sphere, 0.5f, 0.5f, 0.5f, 1.0f, 1.0f)
    patchMean(render()) shouldBe open +- 0.5
