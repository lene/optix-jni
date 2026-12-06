package io.github.lene.optix

import scala.util.chaining.*

import com.typesafe.scalalogging.LazyLogging
import io.github.lene.optix.ColorConstants.OPAQUE_RED
import io.github.lene.optix.NestedNode.Inner
import io.github.lene.optix.NestedNode.Leaf
import io.github.lene.optix.ThresholdConstants.TEST_IMAGE_SIZE
import menger.common.ImageSize
import menger.common.TriangleMeshData
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import org.scalatest.tagobjects.Slow

/** Nested IAS built from a DAG of distinct nodes (lene/menger#210), on the GPU.
  *
  * The DAG instance must agree with what it replaces: with one mesh and the Menger generators it
  * is the recursive sponge; with two different meshes each half of the image is what a plain
  * instance of that mesh renders (the hit shader finds a hit's vertices through the instance id,
  * so a leaf resolved to the wrong mesh shades with the wrong normal).
  */
class NestedInstanceSuite extends AnyFlatSpec
    with Matchers
    with LazyLogging
    with RendererFixture:

  OptiXRenderer.isLibraryLoaded shouldBe true

  private val Identity: Array[Float] = Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)
  private val material = Material(OPAQUE_RED, 1.0f)
  private val Size = TEST_IMAGE_SIZE

  /** A unit cube with only the given faces (indices into [[TestUtilities.createUnitCubeMesh]]'s
    * faces: 0 front +Z, 1 back, 2 top +Y, 3 bottom, 4 right, 5 left).
    */
  private def cubeFaces(faces: Seq[Int]): TriangleMeshData =
    val cube = TestUtilities.createUnitCubeMesh()
    val stride = cube.vertexStride
    val vertices = faces.flatMap(f => cube.vertices.slice(f * 4 * stride, (f + 1) * 4 * stride)).toArray
    val indices = faces.indices.flatMap: slot =>
      Seq(0, 1, 2, 0, 2, 3).map(_ + 4 * slot)
    TriangleMeshData(vertices, indices.toArray, stride)

  private def translation(x: Float, y: Float = 0f, z: Float = 0f): Array[Float] =
    Identity.clone().tap(t => { t(3) = x; t(7) = y; t(11) = z })

  /** The 20 Menger generators, in the order the recursive sponge builds them. */
  private val mengerGenerators: Seq[Array[Float]] =
    val s = 1f / 3f
    for
      x <- -1 to 1
      y <- -1 to 1
      z <- -1 to 1
      if math.abs(x) + math.abs(y) + math.abs(z) > 1
    yield Array(s, 0f, 0f, x * s, 0f, s, 0f, y * s, 0f, 0f, s, z * s)

  /** A leaf, then `level` inner nodes, each over the one before it with the 20 generators. */
  private def uniformSponge(mesh: MeshSlot, level: Int): Array[NestedNode] =
    (Leaf(mesh) +: (1 to level).map: i =>
      Inner(mengerGenerators.map(NestedChild(i - 1, _)).toArray)).toArray

  /** Four half-size children in the corners of a cube: they do not overlap, so a ray meets few. */
  private val cornerChildren: Seq[Array[Float]] =
    for x <- Seq(-0.25f, 0.25f); y <- Seq(-0.25f, 0.25f) yield
      Array(0.5f, 0f, 0f, x, 0f, 0.5f, 0f, y, 0f, 0f, 0.5f, 0f)

  /** `layers` layers of `width` distinct inner nodes of four children each over the leaves, topped
    * by one root: every node takes its children from the layer below, in its own rotation.
    */
  private def layeredDag(meshes: Seq[MeshSlot], layers: Int, width: Int): (Array[NestedNode], Int) =
    val leaves = meshes.map(Leaf(_))
    def layerOver(below: Range, count: Int): Seq[NestedNode] =
      (0 until count).map: n =>
        Inner(cornerChildren.zipWithIndex.map((g, k) =>
          NestedChild(below.start + (n + k) % below.length, g)).toArray)
    val (nodes, top) = (1 to layers).foldLeft((leaves: Seq[NestedNode], 0 until leaves.length)): (acc, _) =>
      val (soFar, below) = acc
      (soFar ++ layerOver(below, width), soFar.length until soFar.length + width)
    ((nodes :+ layerOver(top, 1).head).toArray, nodes.length)

  /** The default scene without a floor, seen from above, so that the leaves of the two-mesh DAG
    * cast no shadow on each other's pixels or on a floor.
    */
  private def viewFromAboveWithoutFloor(): Unit =
    renderer.clearPlanes()
    renderer.setCamera(Vector[3](0f, 2f, 3f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 60f)

  private def pixel(img: Array[Byte], x: Int, y: Int): Seq[Int] =
    (0 until 4).map(c => img((y * Size.width + x) * 4 + c) & 0xFF)

  private def half(img: Array[Byte], right: Boolean): Seq[Int] =
    val xs = if right then Size.width / 2 until Size.width else 0 until Size.width / 2
    for y <- 0 until Size.height; x <- xs; c <- pixel(img, x, y) yield c

  /** How many pixels (4 bytes each) differ between two equally long byte sequences. */
  private def differingPixels(a: Seq[Int], b: Seq[Int]): Int =
    a.grouped(4).zip(b.grouped(4)).count(_ != _)

  private def renderMesh(mesh: TriangleMeshData, x: Float): Array[Byte] =
    renderer.clearAllInstances()
    renderer.addTriangleMesh(mesh)
    renderer.addTriangleMeshInstance(translation(x), material)
    renderer.render(Size)

  /** The pixels that are not the background, which the corner pixel shows. */
  private def coveredPixels(img: Array[Byte]): Int =
    val background = pixel(img, 0, 0)
    (for y <- 0 until Size.height; x <- 0 until Size.width yield pixel(img, x, y)).count(_ != background)

  "addNestedInstance" should "reject a leaf mesh that was not uploaded" in:
    renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    an[IllegalArgumentException] should be thrownBy renderer.addNestedInstance(
      Array[NestedNode](Leaf(MeshSlot(3)), Inner(Array(NestedChild(0, Identity)))), 1, Identity, material)
    renderer.getInstanceCount() shouldBe 0

  it should "reject a DAG the native side finds invalid, naming the problem" in:
    renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    val flat = FlatNestedDag(Array[NestedNode](Leaf(MeshSlot(0)), Inner(Array(NestedChild(0, Identity)))), 1)
    def add(leafMesh: Array[Int] = flat.leafMesh, offsets: Array[Int] = flat.childOffsets,
        children: Array[Int] = flat.children, transforms: Array[Float] = flat.transforms, root: Int = 1) =
      renderer.addNestedInstanceNative(leafMesh, offsets, children, transforms, root, Identity,
        MaterialPayload.pack(material), -1)
    val cyclic = the[IllegalArgumentException] thrownBy add(children = Array(1))
    cyclic.getMessage should include("before it")
    (the[IllegalArgumentException] thrownBy add(root = 0)).getMessage should include("inner node")
    (the[IllegalArgumentException] thrownBy add(offsets = Array(0, 0, 5))).getMessage should include("childOffsets")
    (the[IllegalArgumentException] thrownBy add(transforms = new Array[Float](11))).getMessage should include("transforms")
    (the[IllegalArgumentException] thrownBy add(transforms = flat.transforms.updated(4, Float.NaN)))
      .getMessage should include("non-finite")
    a[NullPointerException] should be thrownBy renderer.addNestedInstanceNative(
      null, flat.childOffsets, flat.children, flat.transforms, 1, Identity, // scalafix:ok DisableSyntax.null
      MaterialPayload.pack(material), -1)
    renderer.getInstanceCount() shouldBe 0

  it should "register one instance for a whole DAG" taggedAs (Slow) in:
    val cube = renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    val id = renderer.addNestedInstance(uniformSponge(cube, 2), 2, Identity, material)
    id.value shouldBe 0
    renderer.getInstanceCount() shouldBe 1
    renderer.isIASMode() shouldBe true

  it should "render a uniform DAG exactly as addRecursiveIASSpongeInstance renders the same level" taggedAs (Slow) in:
    for level <- Seq(1, 2, 3) do
      renderer.clearAllInstances()
      val cube = renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
      renderer.addNestedInstance(uniformSponge(cube, level), level, Identity, material)
      val nested = renderer.render(Size)

      renderer.clearAllInstances()
      renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
      renderer.addRecursiveIASSpongeInstance(level, Identity, material)
      val recursive = renderer.render(Size)

      withClue(s"level $level: "):
        coveredPixels(nested) should be > 0
        nested.toSeq shouldBe recursive.toSeq

  it should "render a DAG at the deepest allowed level, 14 layers below the instance" taggedAs (Slow) in:
    val cube = renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    // a chain: one child per layer, so the render stays cheap while the traversal is as deep as allowed
    val chain = (Leaf(cube) +: (1 to FlatNestedDag.MaxHeight).map(i => Inner(Array(NestedChild(i - 1, Identity))))).toArray
    renderer.addNestedInstance(chain, FlatNestedDag.MaxHeight, Identity, material)
    val deep = renderer.render(Size)
    coveredPixels(deep) should be > 0
    // the same cube, instanced directly
    renderer.clearAllInstances()
    renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    renderer.addTriangleMeshInstance(Identity, material)
    deep.toSeq shouldBe renderer.render(Size).toSeq

  it should "render leaves of different meshes, each as a plain instance of its mesh renders" taggedAs (Slow) in:
    viewFromAboveWithoutFloor()
    val front = cubeFaces(Seq(0))  // +Z face, turned away from the light
    val top = cubeFaces(Seq(2))    // +Y face, lit
    val a = renderer.addTriangleMesh(front)
    val b = renderer.addTriangleMesh(top)
    val nodes = Array[NestedNode](
      Leaf(a), Leaf(b),
      Inner(Array(NestedChild(0, translation(-0.75f)), NestedChild(1, translation(0.75f)))))
    renderer.addNestedInstance(nodes, 2, Identity, material)
    val nested = renderer.render(Size)

    val leftOnly = renderMesh(front, -0.75f)
    val rightOnly = renderMesh(top, 0.75f)
    coveredPixels(nested) should be > 0
    // the camera looks down -Z, so the mesh at world x = -0.75 is on the right of the image
    coveredPixels(leftOnly) + coveredPixels(rightOnly) shouldBe coveredPixels(nested)
    pixel(leftOnly, 230, 140) should not be pixel(rightOnly, 90, 95)  // turned from the light, lit
    differingPixels(half(nested, right = true), half(leftOnly, right = true)) shouldBe 0
    differingPixels(half(nested, right = false), half(rightOnly, right = false)) shouldBe 0

  it should "render leaves of different meshes at two levels, sharing the inner node" taggedAs (Slow) in:
    viewFromAboveWithoutFloor()
    val a = renderer.addTriangleMesh(cubeFaces(Seq(0)))
    val b = renderer.addTriangleMesh(cubeFaces(Seq(2)))
    val c = renderer.addTriangleMesh(cubeFaces(Seq(0, 2)))
    val pair = Array[NestedNode](
      Leaf(a), Leaf(b), Leaf(c),
      Inner(Array(NestedChild(0, translation(-0.25f)), NestedChild(1, translation(0.25f)))),
      Inner(Array(NestedChild(3, translation(-0.5f)), NestedChild(3, translation(0.5f)), NestedChild(2, translation(0f, 0f, -1.5f)))))
    renderer.addNestedInstance(pair, 4, Identity, material)
    val img = renderer.render(Size)
    coveredPixels(img) should be > 0
    val flat = renderer.render(Size)
    flat.toSeq shouldBe img.toSeq  // a second render reuses the built sub-IASes

  it should "keep the DAG right when an instance before it is removed" taggedAs (Slow) in:
    viewFromAboveWithoutFloor()
    val cube = renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    val first = renderer.addTriangleMeshInstance(translation(0f, 0f, -3f), material)
    renderer.addNestedInstance(uniformSponge(cube, 2), 2, Identity, material)
    val before = renderer.render(Size)
    renderer.removeInstance(first)
    val after = renderer.render(Size)
    // The nested instance's id shifted from 1 to 0; its sub-IASes follow, so it still renders,
    // unshaded by a cube 3 units behind it.
    coveredPixels(after) should be > 0
    coveredPixels(before) should be >= coveredPixels(after)
    renderer.clearAllInstances()
    renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    renderer.addRecursiveIASSpongeInstance(2, Identity, material)
    after.toSeq shouldBe renderer.render(Size).toSeq

  it should "build and free repeatedly without growing GPU memory" taggedAs (Slow) in:
    assume(processGpuMemoryBytes().isDefined, "nvidia-smi does not report this process")
    val small = ImageSize(32, 32)
    def cycle(): Unit =
      renderer.clearAllInstances()
      val cube = renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
      val other = renderer.addTriangleMesh(cubeFaces(Seq(0, 2)))
      val (nodes, root) = layeredDag(Seq(cube, other), layers = FlatNestedDag.MaxHeight - 1, width = 7)
      val id = renderer.addNestedInstance(nodes, root, Identity, material)
      renderer.render(small)
      renderer.removeInstance(id)  // retires the sub-IASes
      renderer.addNestedInstance(nodes, root, Identity, material)
      renderer.render(small)
    cycle()
    val baseline = processGpuMemoryBytes().getOrElse(0L)
    (1 to 100).foreach(_ => cycle())
    renderer.clearAllInstances()
    val after = processGpuMemoryBytes().getOrElse(0L)
    logger.info(s"GPU memory of this process: baseline $baseline B, after $after B")
    after - baseline should be < 16L * 1024 * 1024

  private def processGpuMemoryBytes(): Option[Long] =
    val pid = ProcessHandle.current().pid().toString
    scala.util.Try(scala.sys.process.Process(Seq(
      "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")).!!).toOption
      .flatMap(_.linesIterator.map(_.split(",").map(_.trim)).collectFirst:
        case Array(p, mib) if p == pid => mib.toLong * 1024 * 1024)
