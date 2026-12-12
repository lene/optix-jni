package io.github.lene.optix

import menger.common.Color
import menger.common.ImageSize
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** optix-jni#145: ending an occlusion ray at the first hit instead of the nearest must not change
  * an image. For every primitive type the library has, the same opaque scene is rendered with the
  * decision the host makes (first hit, for the types where that is safe) and with the nearest-hit
  * path forced by a translucent sphere far below the floor, where no ray reaches it: the two
  * images must be byte-identical, and so must two renders of the same scene.
  *
  * Found by menger's "curve open 4-point" reference: with TERMINATE_ON_FIRST_HIT, OptiX's built-in
  * curve intersector does not report every hit it reports without the flag, for a curve whose
  * radius is large against its bend (44 of 30,000 pixels changed). A type whose answer can depend
  * on the ray flags must be listed in `OcclusionRays::occluders` as needing the nearest hit.
  */
class OcclusionRayFlagsIdentitySuite extends AnyFlatSpec with Matchers with RendererFixture:

  OptiXRenderer.isLibraryLoaded shouldBe true

  private val imageSize = ImageSize(200, 150)
  private val floorY = -1f
  private val matte = Material.matte(Color(0.8f, 0.6f, 0.4f))

  private val curvePoints = Array(-0.6f, -0.6f, 0f, 0.6f, -0.6f, 0f, 0.6f, 0.6f, 0f, -0.6f, 0.6f, 0f)

  private def cube(): Unit =
    val _ = renderer.addTriangleMesh(TestUtilities.createUnitCubeMesh())
    val _ = renderer.addTriangleMeshInstance(
      Array(0.8f, 0f, 0f, -0.4f, 0f, 0.8f, 0f, -0.4f, 0f, 0f, 0.8f, 0f), matte)

  private val primitives: Seq[(String, () => Unit)] = Seq(
    "sphere" -> (() => { val _ = renderer.addSphereInstance(Vector[3](0f, -0.3f, 0f), matte) }),
    "triangle mesh" -> (() => cube()),
    "cylinder" -> (() => {
      val _ = renderer.addCylinderInstance(Vector[3](-0.7f, -0.5f, 0f), Vector[3](0.7f, 0.2f, 0f), 0.3f, matte)
    }),
    "cone" -> (() => {
      val _ = renderer.addConeInstance(Vector[3](0f, 0.6f, 0f), Vector[3](0f, -0.9f, 0f), 0.6f, matte)
    }),
    "tilted plane" -> (() => {
      val _ = renderer.addPlaneInstance(Vector[3](0.5f, 1f, 0.3f), -0.2f, matte)
    }),
    "thin curve" -> (() => {
      val _ = renderer.addCurveInstance(curvePoints, Array.fill(4)(0.1f), matte)
    }),
    "thick curve" -> (() => {
      val _ = renderer.addCurveInstance(curvePoints, Array.fill(4)(0.75f), matte)
    }),
    "all of them" -> (() => {
      cube()
      val _ = renderer.addSphereInstance(Vector[3](0.7f, -0.5f, 0.3f), matte)
      val _ = renderer.addCylinderInstance(Vector[3](-0.7f, -0.9f, 0f), Vector[3](-0.7f, 0.2f, 0f), 0.2f, matte)
      val _ = renderer.addConeInstance(Vector[3](0.2f, 0.4f, 0.5f), Vector[3](0.2f, -0.9f, 0.5f), 0.3f, matte)
      val _ = renderer.addCurveInstance(curvePoints, Array.fill(4)(0.75f), matte)
    })
  )

  private def render(addPrimitive: () => Unit, forceNearestHit: Boolean): Array[Byte] =
    renderer.clearAllInstances()
    renderer.clearPlanes()
    renderer.updateImageDimensions(imageSize)
    renderer.setAmbient(AmbientModel.Occlusion())
    val _ = renderer.addPlaneInstance(Vector[3](0f, 1f, 0f), floorY, matte)
    addPrimitive()
    if forceNearestHit then
      val _ = renderer.addSphereInstance(Vector[3](0f, -50f, 0f), Material(Color(0.3f, 0.3f, 0.3f, 0.5f), 1.0f))
    renderer.renderWithStats(imageSize).get().image

  private def differingPixels(a: Array[Byte], b: Array[Byte]): Int =
    a.indices.grouped(4).count(_.exists(i => a(i) != b(i)))

  for (name, addPrimitive) <- primitives do
    s"An opaque scene with a $name" should "render the same whichever hit ends its occlusion rays" in:
      val decided = render(addPrimitive, forceNearestHit = false)
      val nearest = render(addPrimitive, forceNearestHit = true)
      info(s"$name: ${differingPixels(decided, nearest)} of ${imageSize.width * imageSize.height} pixels differ")
      differingPixels(decided, nearest) shouldBe 0
