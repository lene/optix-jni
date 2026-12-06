#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include "../include/NestedDag.h"

// Validation and traversals of a nested-IAS DAG (lene/menger#210). Host-only; no GPU call.

namespace {

constexpr float kIdentity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

// Appends a node: a leaf of `mesh`, or an inner node of `kids` (each placed by the identity).
void addNode(nested_ias::Dag& dag, int mesh, const std::vector<int>& kids = {}) {
    if (dag.child_offsets.empty()) dag.child_offsets.push_back(0);
    dag.leaf_mesh.push_back(mesh);
    for (int kid : kids) {
        dag.children.push_back(kid);
        dag.transforms.insert(dag.transforms.end(), kIdentity, kIdentity + 12);
    }
    dag.child_offsets.push_back(static_cast<int>(dag.children.size()));
}

// leaf 0 (mesh 0), leaf 1 (mesh 1), inner 2 over both, inner 3 over 2 twice; root 3.
nested_ias::Dag smallDag() {
    nested_ias::Dag dag;
    addNode(dag, 0);
    addNode(dag, 1);
    addNode(dag, nested_ias::kInnerNode, {0, 1});
    addNode(dag, nested_ias::kInnerNode, {2, 2});
    dag.root = 3;
    return dag;
}

}  // namespace

TEST(NestedDagTest, AValidDagHasNoError) {
    EXPECT_EQ(nested_ias::validate(smallDag(), 2), "");
}

TEST(NestedDagTest, ALeafMeshMustBeUploaded) {
    EXPECT_NE(nested_ias::validate(smallDag(), 1), "");
}

TEST(NestedDagTest, TheRootMustBeInRangeAndInner) {
    nested_ias::Dag dag = smallDag();
    dag.root = 4;
    EXPECT_NE(nested_ias::validate(dag, 2), "");
    dag.root = -1;
    EXPECT_NE(nested_ias::validate(dag, 2), "");
    dag.root = 0;
    EXPECT_NE(nested_ias::validate(dag, 2), "");
}

TEST(NestedDagTest, AnInnerNodeNeedsAChild) {
    nested_ias::Dag dag;
    addNode(dag, 0);
    addNode(dag, nested_ias::kInnerNode, {});
    dag.root = 1;
    EXPECT_NE(nested_ias::validate(dag, 1), "");
}

TEST(NestedDagTest, AChildMustComeBeforeItsParent) {
    nested_ias::Dag dag;
    addNode(dag, 0);
    addNode(dag, nested_ias::kInnerNode, {1});  // itself
    dag.root = 1;
    EXPECT_NE(nested_ias::validate(dag, 1), "");

    nested_ias::Dag forward;
    addNode(forward, 0);
    addNode(forward, nested_ias::kInnerNode, {2});  // a later node
    addNode(forward, nested_ias::kInnerNode, {0});
    forward.root = 1;
    EXPECT_NE(nested_ias::validate(forward, 1), "");

    nested_ias::Dag negative;
    addNode(negative, 0);
    addNode(negative, nested_ias::kInnerNode, {-1});
    negative.root = 1;
    EXPECT_NE(nested_ias::validate(negative, 1), "");
}

TEST(NestedDagTest, ALeafHasNoChildrenAndAnInnerNodeNoMesh) {
    nested_ias::Dag leafWithChild = smallDag();
    leafWithChild.leaf_mesh[2] = 0;  // node 2 has children but names a mesh
    EXPECT_NE(nested_ias::validate(leafWithChild, 2), "");

    nested_ias::Dag badMarker = smallDag();
    badMarker.leaf_mesh[2] = -2;
    EXPECT_NE(nested_ias::validate(badMarker, 2), "");
}

TEST(NestedDagTest, TheOffsetsMustFitTheChildren) {
    nested_ias::Dag shortOffsets = smallDag();
    shortOffsets.child_offsets.pop_back();
    EXPECT_NE(nested_ias::validate(shortOffsets, 2), "");

    nested_ias::Dag pastEnd = smallDag();
    pastEnd.child_offsets[2] = 100;  // later offsets go back below it
    EXPECT_NE(nested_ias::validate(pastEnd, 2), "");

    nested_ias::Dag notFromZero = smallDag();
    notFromZero.child_offsets[0] = 1;
    EXPECT_NE(nested_ias::validate(notFromZero, 2), "");
}

TEST(NestedDagTest, TransformsMustBeTwelveFiniteFloatsPerChild) {
    nested_ias::Dag shortTransforms = smallDag();
    shortTransforms.transforms.pop_back();
    EXPECT_NE(nested_ias::validate(shortTransforms, 2), "");

    nested_ias::Dag nan = smallDag();
    nan.transforms[5] = std::nanf("");
    EXPECT_NE(nested_ias::validate(nan, 2), "");

    nested_ias::Dag inf = smallDag();
    inf.transforms[5] = std::numeric_limits<float>::infinity();
    EXPECT_NE(nested_ias::validate(inf, 2), "");
}

TEST(NestedDagTest, TheDepthIsLimited) {
    auto chain = [](int layers) {
        nested_ias::Dag dag;
        addNode(dag, 0);
        for (int i = 1; i <= layers; ++i) addNode(dag, nested_ias::kInnerNode, {i - 1});
        dag.root = layers;
        return dag;
    };
    EXPECT_EQ(nested_ias::validate(chain(nested_ias::kMaxHeight), 1), "");
    EXPECT_NE(nested_ias::validate(chain(nested_ias::kMaxHeight + 1), 1), "");
}

TEST(NestedDagTest, HeightsCountIasLayers) {
    const std::vector<int> h = nested_ias::heights(smallDag());
    EXPECT_EQ(h, (std::vector<int>{0, 0, 1, 2}));
}

TEST(NestedDagTest, OnlyNodesTheRootReachesAreListed) {
    nested_ias::Dag dag;
    addNode(dag, 0);                                // 0: leaf, reached
    addNode(dag, 1);                                // 1: leaf, not reached
    addNode(dag, nested_ias::kInnerNode, {1});      // 2: not reached
    addNode(dag, nested_ias::kInnerNode, {0});      // 3: root
    dag.root = 3;
    EXPECT_EQ(nested_ias::reachableFromRoot(dag), (std::vector<size_t>{0, 3}));
    EXPECT_EQ(nested_ias::leafMeshes(dag), (std::vector<int>{0}));
}

TEST(NestedDagTest, LeafMeshesAreDistinctAndAscending) {
    nested_ias::Dag dag;
    addNode(dag, 5);
    addNode(dag, 2);
    addNode(dag, 5);
    addNode(dag, nested_ias::kInnerNode, {0, 1, 2});
    dag.root = 3;
    EXPECT_EQ(nested_ias::leafMeshes(dag), (std::vector<int>{2, 5}));
}
