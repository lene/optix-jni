#pragma once

// The description of a nested instance acceleration structure (IAS) as a DAG of distinct nodes
// (lene/menger#210). Host-only, no CUDA or OptiX: validation and the traversals the builder needs
// are plain functions, tested without a GPU.
//
// A node is a leaf (an uploaded triangle mesh, built as its own GAS) or an inner node (an IAS
// holding one instance per child, each with its own 4x3 transform). Nodes are listed children
// first: a child's index is smaller than its parent's, which makes the graph acyclic by
// construction. Every distinct node is built once, however many parents share it, so a DAG with
// 42 nodes per level costs 42 sub-IASes per level, not 20^level.
//
// Flat encoding (what crosses the JNI boundary), n nodes, m child references in all:
//   leafMesh[n]       mesh index of a leaf, kInnerNode for an inner node
//   childOffsets[n+1] node i's children are children[childOffsets[i] .. childOffsets[i+1])
//   children[m]       the child node indices
//   transforms[12*m]  the transform of children[j] at transforms[12*j .. 12*j+12), row-major 4x3

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace nested_ias {

constexpr int kInnerNode = -1;

// Instance layers below the top-level IAS. The traversal path is top IAS + inner layers + the mesh
// GAS and the pipeline allows 16 (OptiXContext, maxTraversableGraphDepth), so 14 inner layers --
// the same limit as the recursive sponge's level.
constexpr int kMaxHeight = 14;
// Generous caps against a corrupt or hostile description; far above what a scene needs.
constexpr size_t kMaxNodes = 1u << 16;
constexpr size_t kMaxChildrenPerNode = 1u << 16;

struct Dag {
    std::vector<int> leaf_mesh;
    std::vector<int> child_offsets;
    std::vector<int> children;
    std::vector<float> transforms;
    int root = 0;

    size_t nodeCount() const { return leaf_mesh.size(); }
    bool isLeaf(size_t node) const { return leaf_mesh[node] != kInnerNode; }
    size_t childBegin(size_t node) const { return static_cast<size_t>(child_offsets[node]); }
    size_t childEnd(size_t node) const { return static_cast<size_t>(child_offsets[node + 1]); }
};

namespace detail {

inline std::string checkShape(const Dag& dag) {
    const size_t n = dag.nodeCount();
    if (n == 0 || n > kMaxNodes) {
        return "nodes: need 1 to " + std::to_string(kMaxNodes) + " nodes, got " + std::to_string(n);
    }
    if (dag.child_offsets.size() != n + 1) {
        return "childOffsets must have nodes + 1 = " + std::to_string(n + 1) + " entries, got " +
               std::to_string(dag.child_offsets.size());
    }
    if (dag.child_offsets.front() != 0 ||
        static_cast<size_t>(dag.child_offsets.back()) != dag.children.size()) {
        return "childOffsets must start at 0 and end at the number of child references (" +
               std::to_string(dag.children.size()) + ")";
    }
    for (size_t i = 0; i < n; ++i) {
        if (dag.child_offsets[i] > dag.child_offsets[i + 1]) {
            return "childOffsets decrease at node " + std::to_string(i);
        }
    }
    if (dag.transforms.size() != 12 * dag.children.size()) {
        return "transforms must have 12 floats per child reference (" +
               std::to_string(12 * dag.children.size()) + "), got " +
               std::to_string(dag.transforms.size());
    }
    if (dag.root < 0 || static_cast<size_t>(dag.root) >= n) {
        return "root " + std::to_string(dag.root) + " is outside [0, " + std::to_string(n) + ")";
    }
    return "";
}

inline std::string checkNode(const Dag& dag, size_t node, size_t mesh_count) {
    const std::string name = "node " + std::to_string(node);
    const size_t count = dag.childEnd(node) - dag.childBegin(node);
    if (dag.isLeaf(node)) {
        if (dag.leaf_mesh[node] < 0 || static_cast<size_t>(dag.leaf_mesh[node]) >= mesh_count) {
            return name + ": leaf mesh " + std::to_string(dag.leaf_mesh[node]) +
                   " is not an uploaded mesh (have " + std::to_string(mesh_count) + ")";
        }
        return count == 0 ? "" : name + ": a leaf has no children";
    }
    if (dag.leaf_mesh[node] != kInnerNode) return name + ": leafMesh must be a mesh index or -1";
    if (count == 0) return name + ": an inner node needs at least one child";
    if (count > kMaxChildrenPerNode) {
        return name + ": " + std::to_string(count) + " children exceed " +
               std::to_string(kMaxChildrenPerNode);
    }
    for (size_t j = dag.childBegin(node); j < dag.childEnd(node); ++j) {
        if (dag.children[j] < 0 || static_cast<size_t>(dag.children[j]) >= node) {
            return name + ": child " + std::to_string(dag.children[j]) +
                   " must be a node before it (children come before parents)";
        }
    }
    return "";
}

inline std::string checkTransforms(const Dag& dag) {
    for (size_t i = 0; i < dag.transforms.size(); ++i) {
        if (!std::isfinite(dag.transforms[i])) {
            return "transform of child reference " + std::to_string(i / 12) + " has a non-finite entry";
        }
    }
    return "";
}

}  // namespace detail

// Layers of IAS between the node and its deepest mesh: 0 for a leaf. Only meaningful for a DAG
// whose children precede their parents.
inline std::vector<int> heights(const Dag& dag) {
    std::vector<int> h(dag.nodeCount(), 0);
    for (size_t node = 0; node < dag.nodeCount(); ++node) {
        if (dag.isLeaf(node)) continue;
        int tallest = 0;
        for (size_t j = dag.childBegin(node); j < dag.childEnd(node); ++j) {
            tallest = std::max(tallest, h[static_cast<size_t>(dag.children[j])]);
        }
        h[node] = tallest + 1;
    }
    return h;
}

// Why `dag` cannot be built, or "" if it can. `mesh_count` is the number of uploaded meshes.
inline std::string validate(const Dag& dag, size_t mesh_count) {
    std::string error = detail::checkShape(dag);
    for (size_t node = 0; error.empty() && node < dag.nodeCount(); ++node) {
        error = detail::checkNode(dag, node, mesh_count);
    }
    if (error.empty()) error = detail::checkTransforms(dag);
    if (!error.empty()) return error;

    const auto root = static_cast<size_t>(dag.root);
    if (dag.isLeaf(root)) return "the root must be an inner node, not a leaf";
    const int height = heights(dag)[root];
    if (height > kMaxHeight) {
        return "the root is " + std::to_string(height) + " IAS layers deep, the limit is " +
               std::to_string(kMaxHeight) + " (pipeline maxTraversableGraphDepth 16)";
    }
    return "";
}

// The nodes the root reaches, in ascending order (children before parents): the only ones built.
inline std::vector<size_t> reachableFromRoot(const Dag& dag) {
    std::vector<bool> reached(dag.nodeCount(), false);
    reached[static_cast<size_t>(dag.root)] = true;
    for (size_t node = static_cast<size_t>(dag.root) + 1; node-- > 0;) {
        if (!reached[node]) continue;
        for (size_t j = dag.childBegin(node); j < dag.childEnd(node); ++j) {
            reached[static_cast<size_t>(dag.children[j])] = true;
        }
    }
    std::vector<size_t> order;
    for (size_t node = 0; node < reached.size(); ++node) {
        if (reached[node]) order.push_back(node);
    }
    return order;
}

// The distinct meshes of the leaves reachable from the root, ascending.
inline std::vector<int> leafMeshes(const Dag& dag) {
    std::vector<int> meshes;
    for (size_t node : reachableFromRoot(dag)) {
        if (dag.isLeaf(node)) meshes.push_back(dag.leaf_mesh[node]);
    }
    std::sort(meshes.begin(), meshes.end());
    meshes.erase(std::unique(meshes.begin(), meshes.end()), meshes.end());
    return meshes;
}

}  // namespace nested_ias
