package io.github.lene.optix

import io.github.lene.optix.NestedNode.Inner
import io.github.lene.optix.NestedNode.Leaf
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The checks and the flat encoding of a nested-IAS DAG (lene/menger#210); no GPU needed. */
class FlatNestedDagSuite extends AnyFlatSpec with Matchers:

  private val identity: Array[Float] = Array(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)
  private def at(x: Float): Array[Float] = identity.updated(3, x)
  private def child(node: Int, transform: Array[Float] = identity) = NestedChild(node, transform)

  private val leafA = Leaf(MeshSlot(0))
  private val leafB = Leaf(MeshSlot(1))

  "FlatNestedDag" should "flatten leaves and inner nodes to offsets, children and transforms" in:
    val dag = FlatNestedDag(
      Array[NestedNode](leafA, leafB, Inner(Array(child(0, at(1f)), child(1, at(2f)))), Inner(Array(child(2)))), root = 3)
    dag.leafMesh shouldBe Array(0, 1, FlatNestedDag.InnerNode, FlatNestedDag.InnerNode)
    dag.childOffsets shouldBe Array(0, 0, 0, 2, 3)
    dag.children shouldBe Array(0, 1, 2)
    dag.transforms should have length 36
    dag.transforms(3) shouldBe 1f
    dag.transforms(12 + 3) shouldBe 2f

  it should "accept a node shared by several parents" in:
    val nodes = Array[NestedNode](leafA, Inner(Array(child(0), child(0))), Inner(Array(child(1), child(1), child(1))))
    FlatNestedDag(nodes, root = 2).children shouldBe Array(0, 0, 1, 1, 1)

  it should "accept a root as deep as the limit and reject one a layer deeper" in:
    def chain(layers: Int): Array[NestedNode] =
      (leafA +: (1 to layers).map(i => Inner(Array(child(i - 1))))).toArray
    noException should be thrownBy FlatNestedDag(chain(FlatNestedDag.MaxHeight), FlatNestedDag.MaxHeight)
    an[IllegalArgumentException] should be thrownBy
      FlatNestedDag(chain(FlatNestedDag.MaxHeight + 1), FlatNestedDag.MaxHeight + 1)

  it should "reject an empty node list and a root outside it" in:
    an[IllegalArgumentException] should be thrownBy FlatNestedDag(Array.empty[NestedNode], 0)
    an[IllegalArgumentException] should be thrownBy FlatNestedDag(Array[NestedNode](leafA, Inner(Array(child(0)))), 2)
    an[IllegalArgumentException] should be thrownBy FlatNestedDag(Array[NestedNode](leafA, Inner(Array(child(0)))), -1)

  it should "reject a leaf as root" in:
    an[IllegalArgumentException] should be thrownBy FlatNestedDag(Array[NestedNode](leafA, Inner(Array(child(0)))), 0)

  it should "reject an inner node without children" in:
    an[IllegalArgumentException] should be thrownBy FlatNestedDag(Array[NestedNode](leafA, Inner(Array.empty[NestedChild])), 1)

  it should "reject a child that is not before its parent, which also rules out cycles" in:
    val selfLoop = Array[NestedNode](leafA, Inner(Array(child(1))))
    val forward = Array[NestedNode](leafA, Inner(Array(child(2))), Inner(Array(child(0))))
    val negative = Array[NestedNode](leafA, Inner(Array(child(-1))))
    for nodes <- Seq(selfLoop, forward, negative) do
      an[IllegalArgumentException] should be thrownBy FlatNestedDag(nodes, root = 1)

  it should "reject a transform that is not 12 finite floats" in:
    for bad <- Seq(new Array[Float](11), new Array[Float](13), identity.updated(5, Float.NaN),
        identity.updated(5, Float.PositiveInfinity)) do
      an[IllegalArgumentException] should be thrownBy
        FlatNestedDag(Array[NestedNode](leafA, Inner(Array(child(0, bad)))), root = 1)

  it should "reject a leaf with a negative mesh slot" in:
    // MeshSlot.apply refuses it, so only a cast can make one
    @SuppressWarnings(Array("org.wartremover.warts.AsInstanceOf"))
    val negative = (-1).asInstanceOf[MeshSlot]
    an[IllegalArgumentException] should be thrownBy
      FlatNestedDag(Array[NestedNode](Leaf(negative), Inner(Array(child(0)))), root = 1)
