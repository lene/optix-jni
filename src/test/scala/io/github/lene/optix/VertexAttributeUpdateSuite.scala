package io.github.lene.optix

import io.github.lene.optix.testing.OptiXTestHooks
import menger.common.Color
import menger.common.ImageSize
import menger.common.TriangleMeshData
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import scala.util.Using

/** optix-jni#143: `updateCpuTriangleMeshAttributes` copies new vertex attributes (here the
  * per-vertex alpha of a stride-12 mesh) for a range of vertices into the slot's existing device
  * buffer. A render after it must equal a fresh build with the new data, for the whole mesh and
  * for a range in the middle; a range or stride that does not fit the slot must be refused and
  * leave the mesh as it was; and it must allocate nothing: the GAS and the IAS stay as they are.
  *
  * "Allocate nothing" is checked with the allocation-failure hook, because a rebuild frees its old
  * buffers again and so shows no difference in free memory afterwards.
  */
class VertexAttributeUpdateSuite extends AnyFlatSpec with Matchers:

  private val Size = ImageSize(200, 200)
  private val Stride8 = 8
  private val Stride12 = 12
  private val QuadCount = 3
  private val VerticesPerQuad = 4
  private val VertexCount = QuadCount * VerticesPerQuad
  private val MiddleQuadFirstVertex = VerticesPerQuad
  private val QuadWidth = 1.0f
  private val QuadHalfHeight = 1.0f
  private val FloorY = -1.5f
  private val FloorGrey = 0.8f
  private val Identity = Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)
  private val material = Material(Color(1f, 1f, 1f, 1f), 1.0f)
  // Corners of a unit quad from its left edge: x, y, u, v.
  private val QuadCorners =
    Seq((0f, -1f, 0f, 0f), (1f, -1f, 1f, 0f), (1f, 1f, 1f, 1f), (0f, 1f, 0f, 1f))
  private val Indices = (0 until QuadCount).flatMap(q =>
    Seq(0, 1, 2, 0, 2, 3).map(_ + q * VerticesPerQuad)).toArray

  // The alphas the tests write: the middle quad faded, the last two vertices faded, a ramp.
  private val MiddleQuadAlphas = Seq(0.6f, 0.3f, 0.1f, 0.4f)
  private val LastVerticesCount = 2
  private val LastVerticesAlphas = Seq(0.2f, 0.5f)
  private val RampStep = 0.07f
  // A change of alpha this large must show in the image.
  private val VisibleDifference = 20
  // The allocation-failure hook: the next device allocation fails, and 0 disarms it.
  private val FailNextAllocation = 1
  private val NoFailure = 0
  // Out-of-range and mismatching sizes of the refusal tests.
  private val FiveVertices = 5
  private val TooShort = Stride12 * 3
  private val TooLong = Stride12 * 5
  private val NoSuchSlot = 7
  private val FourVertices = 4
  // A projected 4D quad: x, y, z, w per corner.
  private val ProjectedQuad =
    Array(-0.5f, -0.5f, 0f, 0f, 0.5f, -0.5f, 0f, 0f, 0.5f, 0.5f, 0f, 0f, -0.5f, 0.5f, 0f, 0f)
  private val EyeW = 3f
  private val ScreenW = 1.5f

  /** Three white stride-12 quads side by side, with the given alpha per vertex, 12 in all. */
  private def strip(alphas: Seq[Float]): Array[Float] =
    (for
      quad <- 0 until QuadCount
      ((cx, cy, u, v), corner) <- QuadCorners.zipWithIndex
    yield Seq(
      (quad + cx - QuadCount / 2.0f) * QuadWidth, cy * QuadHalfHeight, 0f, 0f, 0f, 1f, u, v,
      1f, 1f, 1f, alphas(quad * VerticesPerQuad + corner)
    )).flatten.toArray

  private val opaque = strip(Seq.fill(VertexCount)(1f))
  private val middleFaded = strip(
    Seq.fill(VerticesPerQuad)(1f) ++ MiddleQuadAlphas ++ Seq.fill(VerticesPerQuad)(1f))
  private val allFaded = strip((0 until VertexCount).map(i => 1f - RampStep * i))
  private val lastFaded = strip(
    Seq.fill(VertexCount - LastVerticesCount)(1f) ++ LastVerticesAlphas)

  private def withGpu(body: => Unit): Unit =
    assume(OptiXRenderer.isLibraryLoaded, "OptiX native library not loaded")
    body

  /** A renderer with the strip over a floor, so that its shadow is part of the image. */
  private def withScene[A](vertices: Array[Float])(body: (OptiXRenderer, MeshSlot) => A): A =
    Using.resource(new OptiXRenderer()): r =>
      r.initialize() shouldBe true
      r.setCamera(Vector[3](0f, 3f, 5f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 45f)
      r.setLight(Vector[3](0f, -0.6f, 0.8f), 1f)
      r.setBackgroundColor(0f, 0f, 0f)
      r.setTransparentShadows(true)
      r.addPlaneSolidColor(1, true, FloorY, FloorGrey, FloorGrey, FloorGrey)
      val slot = r.addTriangleMesh(TriangleMeshData(vertices, Indices, Stride12))
      val _ = r.addTriangleMeshInstance(Identity, material)
      body(r, slot)

  private def freshRender(vertices: Array[Float]): Array[Byte] =
    withScene(vertices)((r, _) => r.render(Size))

  private def maxDifference(a: Array[Byte], b: Array[Byte]): Int =
    a.length shouldBe b.length
    a.indices.map(i => math.abs((a(i) & 0xFF) - (b(i) & 0xFF))).max

  /** The vertices from `first` on, `count` of them, as the update takes them. */
  private def range(vertices: Array[Float], first: Int, count: Int): Array[Float] =
    vertices.slice(first * Stride12, (first + count) * Stride12)

  private def updateRange(
    r: OptiXRenderer, slot: MeshSlot, vertices: Array[Float], first: Int, count: Int
  ): Unit =
    r.updateCpuTriangleMeshAttributes(slot, range(vertices, first, count), first, count, Stride12)

  private def updateMiddleQuad(r: OptiXRenderer, slot: MeshSlot, vertices: Array[Float]): Unit =
    updateRange(r, slot, vertices, MiddleQuadFirstVertex, VerticesPerQuad)

  /** An update of `count` zero vertices of `stride` floats, in the range from `first`. */
  private def updateZeros(
    r: OptiXRenderer, slot: MeshSlot, first: Int, count: Int, stride: Int = Stride12
  ): Unit =
    r.updateCpuTriangleMeshAttributes(slot, new Array[Float](count * stride), first, count, stride)

  "A mesh whose alpha was updated over its whole range before its first render" should
    "render as a fresh build with that alpha" in:
    withGpu:
      val updated = withScene(opaque): (r, slot) =>
        updateRange(r, slot, allFaded, 0, VertexCount)
        r.render(Size)
      info(s"updated vs fresh: ${maxDifference(updated, freshRender(allFaded))}")
      maxDifference(updated, freshRender(allFaded)) shouldBe 0
      withClue("the new alpha must show: "):
        maxDifference(updated, freshRender(opaque)) should be > VisibleDifference

  "A mesh whose alpha was updated in a range in its middle" should
    "render as a fresh build with that alpha, the vertices outside the range unchanged" in:
    withGpu:
      val (before, after) = withScene(opaque): (r, slot) =>
        val first = r.render(Size)
        updateMiddleQuad(r, slot, middleFaded)
        (first, r.render(Size))
      maxDifference(before, freshRender(opaque)) shouldBe 0
      maxDifference(after, freshRender(middleFaded)) shouldBe 0
      withClue("the new alpha must show: "):
        maxDifference(before, after) should be > VisibleDifference

  it should "render as the first build again once the alpha is restored after repeated updates" in:
    withGpu:
      val images = withScene(opaque): (r, slot) =>
        val first = r.render(Size)
        Seq(middleFaded, opaque, middleFaded, opaque).foreach: vertices =>
          updateMiddleQuad(r, slot, vertices)
          val _ = r.render(Size)
        (first, r.render(Size))
      maxDifference(images._1, images._2) shouldBe 0

  it should "render as a fresh build when the range runs to the last vertex" in:
    withGpu:
      val updated = withScene(opaque): (r, slot) =>
        updateRange(r, slot, lastFaded, VertexCount - LastVerticesCount, LastVerticesCount)
        r.render(Size)
      maxDifference(updated, freshRender(lastFaded)) shouldBe 0

  "An update" should "allocate nothing, where a full update allocates" in:
    withGpu:
      withScene(opaque): (r, slot) =>
        val _ = r.render(Size)
        try
          OptiXTestHooks.failNextDeviceAllocations(r, FailNextAllocation)
          updateMiddleQuad(r, slot, middleFaded)  // throws on any allocation
          a[OptiXException] should be thrownBy
            r.updateCpuTriangleMesh(slot, TriangleMeshData(middleFaded, Indices, Stride12))
        finally OptiXTestHooks.failNextDeviceAllocations(r, NoFailure)
        maxDifference(r.render(Size), freshRender(middleFaded)) shouldBe 0

  /** `update` is refused with a message naming `code`, and leaves the mesh as it was. */
  private def refused(update: (OptiXRenderer, MeshSlot) => Unit, code: String): Unit =
    withGpu:
      withScene(opaque): (r, slot) =>
        val before = r.render(Size)
        val e = the[IllegalArgumentException] thrownBy update(r, slot)
        e.getMessage should include(code)
        maxDifference(r.render(Size), before) shouldBe 0

  "An update of a range beyond the last vertex" should
    "be refused and leave the mesh as it was" in:
    refused((r, slot) => updateZeros(r, slot, VertexCount - FourVertices, FiveVertices), "-2")
    refused((r, slot) => updateZeros(r, slot, VertexCount, 1), "-2")
    refused((r, slot) => updateZeros(r, slot, Int.MaxValue, 1), "-2")

  "An update with a negative first vertex or no vertices" should
    "be refused and leave the mesh as it was" in:
    withGpu:
      withScene(opaque): (r, slot) =>
        val before = r.render(Size)
        an[IllegalArgumentException] should be thrownBy updateZeros(r, slot, -1, 1)
        an[IllegalArgumentException] should be thrownBy updateZeros(r, slot, 0, 0)
        maxDifference(r.render(Size), before) shouldBe 0

  "An update with another stride" should "be refused and leave the mesh as it was" in:
    refused((r, slot) => updateZeros(r, slot, 0, FourVertices, Stride8), "-2")

  "An update with an array of another length" should
    "be refused and leave the mesh as it was" in:
    withGpu:
      withScene(opaque): (r, slot) =>
        val before = r.render(Size)
        Seq(TooShort, TooLong, 0).foreach: length =>
          an[IllegalArgumentException] should be thrownBy
            r.updateCpuTriangleMeshAttributes(
              slot, new Array[Float](length), 0, FourVertices, Stride12)
        maxDifference(r.render(Size), before) shouldBe 0

  "An update of a slot that does not exist" should "be refused" in:
    refused((r, _) => updateZeros(r, MeshSlot(NoSuchSlot), 0, 1), "-1")

  "An update of a mesh projected from 4D on the GPU" should
    "be refused and leave the scene as it was" in:
    withGpu:
      withScene(opaque): (r, _) =>
        val projected = r.setProjectedMesh(
          ProjectedQuad, 4, null, EyeW, ScreenW, 0f, 0f, 0f) // scalafix:ok DisableSyntax.null
        val _ = r.addTriangleMeshInstance(Identity, material)
        val before = r.render(Size)
        val e = the[IllegalArgumentException] thrownBy
          updateZeros(r, projected, 0, FourVertices, Stride8)
        e.getMessage should include("-1")
        maxDifference(r.render(Size), before) shouldBe 0

  "The native entry" should "reject a null array" in:
    withGpu:
      withScene(opaque): (r, slot) =>
        a[NullPointerException] should be thrownBy r.updateCpuTriangleMeshAttributesNative(
          slot.value, null, 0, FourVertices, Stride12) // scalafix:ok DisableSyntax.null
