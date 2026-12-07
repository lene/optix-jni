package io.github.lene.optix

import menger.common.Const

/** A node of the DAG [[OptiXMeshApi.addNestedInstance]] builds a nested instance acceleration
  * structure from (lene/menger#210).
  *
  * A node is a [[NestedNode.Leaf]] (an uploaded triangle mesh) or a [[NestedNode.Inner]] node (an
  * IAS with one transformed instance per child). Nodes sit in an array, children before parents:
  * a child's index is smaller than its parent's. Every distinct node is built once however many
  * parents share it, so a DAG with 42 nodes per level costs 42 sub-IASes per level, not 20^level.
  */
enum NestedNode:
  /** A mesh uploaded with `addTriangleMesh`; leaves of one DAG may use different meshes. */
  case Leaf(mesh: MeshSlot)

  /** An IAS over `children`, which must not be empty. */
  case Inner(children: Array[NestedChild])

/** An instance of the node at index `node` of the DAG array, placed by a row-major 4x3 `transform`
  * (12 floats, all finite) in the space of the parent.
  */
final case class NestedChild(node: Int, transform: Array[Float])

/** The flat form of a DAG that crosses the JNI boundary, and the checks done before it does. */
private[optix] final case class FlatNestedDag(
  leafMesh: Array[Int],
  childOffsets: Array[Int],
  children: Array[Int],
  transforms: Array[Float]
)

private[optix] object FlatNestedDag:

  /** The inner layers of a DAG below the top-level instance: the traversal path is the top IAS,
    * these, and the mesh GAS, and the pipeline allows 16. Same limit as a recursive sponge.
    * Mirrors `nested_ias::kMaxHeight` in NestedDag.h, the one native source of the limit.
    */
  val MaxHeight: Int = 14

  /** Marks an inner node in `leafMesh`. */
  val InnerNode: Int = -1

  /** Flattens `nodes`.
    *
    * @throws IllegalArgumentException if `root` is not an inner node, a child index is not
    *   smaller than its parent's (also rules out cycles), an inner node has no child, a transform
    *   is not 12 finite floats, or the root is more than [[MaxHeight]] layers deep
    */
  def apply(nodes: Array[NestedNode], root: Int): FlatNestedDag =
    require(nodes.nonEmpty, "a nested instance needs at least one node")
    require(root >= 0 && root < nodes.length, s"root $root is outside [0, ${nodes.length})")
    require(isInner(nodes(root)), s"root $root must be an inner node, not a leaf")
    nodes.zipWithIndex.foreach(checkNode.tupled)
    val height = heights(nodes)(root)
    require(height <= MaxHeight, s"root is $height IAS layers deep, the limit is $MaxHeight")

    val childLists = nodes.toSeq.map:
      case NestedNode.Inner(children) => children.toSeq
      case NestedNode.Leaf(_) => Seq.empty
    FlatNestedDag(
      leafMesh = nodes.map:
        case NestedNode.Leaf(mesh) => mesh.value
        case NestedNode.Inner(_) => InnerNode,
      childOffsets = childLists.scanLeft(0)(_ + _.length).toArray,
      children = childLists.flatMap(_.map(_.node)).toArray,
      transforms = childLists.flatMap(_.flatMap(_.transform)).toArray
    )

  private def isInner(node: NestedNode): Boolean = node match
    case NestedNode.Inner(_) => true
    case NestedNode.Leaf(_) => false

  private val checkNode: (NestedNode, Int) => Unit =
    case (NestedNode.Leaf(mesh), index) =>
      require(mesh.value >= 0, s"node $index: leaf mesh slot must be >= 0, got ${mesh.value}")
    case (NestedNode.Inner(children), index) =>
      require(children.nonEmpty, s"node $index: an inner node needs at least one child")
      children.foreach: child =>
        require(child.node >= 0 && child.node < index,
          s"node $index: child ${child.node} must be a node before it (children come before parents)")
        require(child.transform.length == Const.Renderer.transformMatrixSize,
          s"node $index: child ${child.node} transform must have " +
            s"${Const.Renderer.transformMatrixSize} elements (4x3 matrix), got ${child.transform.length}")
        require(child.transform.forall(java.lang.Float.isFinite),
          s"node $index: child ${child.node} transform has a non-finite entry")

  /** IAS layers between each node and its deepest mesh; 0 for a leaf. */
  private def heights(nodes: Array[NestedNode]): Vector[Int] =
    nodes.toSeq.foldLeft(Vector.empty[Int]): (done, node) =>
      done :+ (node match
        case NestedNode.Leaf(_) => 0
        case NestedNode.Inner(children) => 1 + children.map(child => done(child.node)).max)
