#include <gtest/gtest.h>
#include <cstddef>
#include <limits>
#include <vector>
#include "../include/OcclusionRays.h"

// Which scenes may trace their ambient-occlusion rays with TERMINATE_ON_FIRST_HIT (optix-jni#145),
// and which must keep the nearest-hit path of optix-jni#121. Host-only; no GPU call.

using OcclusionRays::Occluder;
using OcclusionRays::needsNearestHit;

namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr unsigned int kRgbaStride = VERTEX_STRIDE_WITH_RGBA;

Occluder opaque() { return Occluder{}; }
Occluder withAlpha(float alpha) { Occluder o; o.alpha = alpha; return o; }
Occluder withCoverage(float coverage) { Occluder o; o.coverage = coverage; return o; }
Occluder withVertexAlpha() { Occluder o; o.vertex_alpha_below_one = true; return o; }
}  // namespace

TEST(OcclusionRaysTest, AnEmptySceneNeedsNoNearestHit) {
    EXPECT_FALSE(needsNearestHit({}));
}

TEST(OcclusionRaysTest, AnOpaqueSceneMayTerminateOnTheFirstHit) {
    EXPECT_FALSE(needsNearestHit({opaque(), opaque(), opaque()}));
}

TEST(OcclusionRaysTest, ATransparentInstanceKeepsTheNearestHit) {
    EXPECT_TRUE(needsNearestHit({opaque(), withAlpha(0.5f), opaque()}));
}

TEST(OcclusionRaysTest, GlassAndFilmAlphasKeepTheNearestHit) {
    EXPECT_TRUE(needsNearestHit({withAlpha(0.02f)}));
    EXPECT_TRUE(needsNearestHit({withAlpha(0.0f)}));
}

TEST(OcclusionRaysTest, AnAlphaJustBelowOneKeepsTheNearestHit) {
    EXPECT_TRUE(needsNearestHit({withAlpha(0.9999f)}));
}

TEST(OcclusionRaysTest, APartlyCoveredInstanceKeepsTheNearestHit) {
    EXPECT_TRUE(needsNearestHit({opaque(), withCoverage(0.5f)}));
}

TEST(OcclusionRaysTest, AMeshWithAVertexAlphaBelowOneKeepsTheNearestHit) {
    EXPECT_TRUE(needsNearestHit({opaque(), withVertexAlpha()}));
}

TEST(OcclusionRaysTest, AnAlphaThatIsNotANumberKeepsTheNearestHit) {
    EXPECT_TRUE(needsNearestHit({withAlpha(kNaN)}));
    EXPECT_TRUE(needsNearestHit({withCoverage(kNaN)}));
}

TEST(OcclusionRaysTest, OnlyAStrideTwelveMeshCarriesAVertexAlphaTheShadowProgramsRead) {
    std::vector<float> vertices(2 * kRgbaStride, 1.0f);
    EXPECT_FALSE(OcclusionRays::hasVertexAlphaBelowOne(vertices.data(), 2, kRgbaStride));

    vertices[kRgbaStride + VERTEX_OFFSET_RGBA + 3] = 0.5f;  // second vertex, rgba.w
    EXPECT_TRUE(OcclusionRays::hasVertexAlphaBelowOne(vertices.data(), 2, kRgbaStride));

    // The colour channels do not matter, only the alpha.
    std::vector<float> tinted(kRgbaStride, 1.0f);
    tinted[VERTEX_OFFSET_RGBA] = 0.2f;
    EXPECT_FALSE(OcclusionRays::hasVertexAlphaBelowOne(tinted.data(), 1, kRgbaStride));

    // Stride 9 has an alpha at offset 8, but the shadow programs do not read it.
    std::vector<float> stride9(VERTEX_STRIDE_WITH_ALPHA, 1.0f);
    stride9[VERTEX_OFFSET_ALPHA] = 0.5f;
    EXPECT_FALSE(OcclusionRays::hasVertexAlphaBelowOne(stride9.data(), 1, VERTEX_STRIDE_WITH_ALPHA));
}

TEST(OcclusionRaysTest, AMeshWithoutVerticesHasNoVertexAlpha) {
    EXPECT_FALSE(OcclusionRays::hasVertexAlphaBelowOne(nullptr, 0, kRgbaStride));
}

// ---- the scene state the decision reads (OcclusionRays::occluders) ----

namespace {
OcclusionRays::InstanceInfo instance(float alpha = 1.0f, float coverage = 1.0f, int mesh = -1) {
    OcclusionRays::InstanceInfo info;
    info.alpha = alpha;
    info.coverage = coverage;
    info.mesh = mesh;
    return info;
}

bool sceneNeedsNearestHit(const OcclusionRays::SceneInfo& scene) {
    return needsNearestHit(OcclusionRays::occluders(scene));
}

OcclusionRays::SceneInfo iasScene(std::vector<OcclusionRays::InstanceInfo> instances) {
    OcclusionRays::SceneInfo scene;
    scene.instances = std::move(instances);
    return scene;
}
}  // namespace

TEST(OcclusionRaysTest, AnIasSceneOfOpaqueInstancesMayTerminateOnTheFirstHit) {
    EXPECT_FALSE(sceneNeedsNearestHit(iasScene({instance(), instance()})));
}

TEST(OcclusionRaysTest, ACurveInstanceKeepsTheNearestHit) {
    OcclusionRays::InstanceInfo curve = instance();
    curve.geometry_type = GEOMETRY_TYPE_CURVE;
    EXPECT_TRUE(sceneNeedsNearestHit(iasScene({instance(), curve})));
}

TEST(OcclusionRaysTest, OnlyTheCurveIntersectorReportsOtherHitsUnderTheFlag) {
    // The built-in types other than curves, checked on the GPU by OcclusionRayFlagsIdentitySuite.
    for (int type : {GEOMETRY_TYPE_SPHERE, GEOMETRY_TYPE_TRIANGLE, GEOMETRY_TYPE_CYLINDER,
                     GEOMETRY_TYPE_CONE, GEOMETRY_TYPE_PLANE}) {
        EXPECT_FALSE(OcclusionRays::hitsDependOnRayFlags(type)) << "geometry type " << type;
    }
    EXPECT_TRUE(OcclusionRays::hitsDependOnRayFlags(GEOMETRY_TYPE_CURVE));
}

TEST(OcclusionRaysTest, ARemovedCurveDoesNotCount) {
    OcclusionRays::InstanceInfo curve = instance();
    curve.geometry_type = GEOMETRY_TYPE_CURVE;
    curve.active = false;
    EXPECT_FALSE(sceneNeedsNearestHit(iasScene({instance(), curve})));
}

TEST(OcclusionRaysTest, ARemovedTransparentInstanceDoesNotCount) {
    OcclusionRays::InstanceInfo removed = instance(0.5f);
    removed.active = false;
    EXPECT_FALSE(sceneNeedsNearestHit(iasScene({instance(), removed})));
}

TEST(OcclusionRaysTest, AHiddenTransparentInstanceDoesNotCount) {
    OcclusionRays::InstanceInfo hidden = instance(0.5f);
    hidden.visible = false;
    EXPECT_FALSE(sceneNeedsNearestHit(iasScene({instance(), hidden})));
}

TEST(OcclusionRaysTest, AnInstanceOfAMeshWithVertexAlphaKeepsTheNearestHit) {
    OcclusionRays::SceneInfo scene = iasScene({instance(), instance(1.0f, 1.0f, 1)});
    scene.mesh_vertex_alpha_below_one = {false, true};
    EXPECT_TRUE(sceneNeedsNearestHit(scene));
}

TEST(OcclusionRaysTest, AMeshWithVertexAlphaNoInstanceUsesDoesNotCount) {
    OcclusionRays::SceneInfo scene = iasScene({instance(1.0f, 1.0f, 0)});
    scene.mesh_vertex_alpha_below_one = {false, true};
    EXPECT_FALSE(sceneNeedsNearestHit(scene));
}

TEST(OcclusionRaysTest, ANestedInstanceWithATranslucentAuxMeshKeepsTheNearestHit) {
    OcclusionRays::InstanceInfo nested = instance(1.0f, 1.0f, 0);
    nested.aux_meshes = {2};
    OcclusionRays::SceneInfo scene = iasScene({nested});
    scene.mesh_vertex_alpha_below_one = {false, false, true};
    EXPECT_TRUE(sceneNeedsNearestHit(scene));
}

TEST(OcclusionRaysTest, AMeshSlotOutsideTheKnownMeshesIsNotAVertexAlpha) {
    OcclusionRays::SceneInfo scene = iasScene({instance(1.0f, 1.0f, 7)});
    scene.mesh_vertex_alpha_below_one = {true};
    EXPECT_FALSE(sceneNeedsNearestHit(scene));
}

TEST(OcclusionRaysTest, WithoutAnIasTheSphereColourAlphaDecides) {
    OcclusionRays::SceneInfo scene;
    scene.use_ias = false;
    EXPECT_FALSE(sceneNeedsNearestHit(scene));
    scene.sphere_alpha = 0.5f;
    EXPECT_TRUE(sceneNeedsNearestHit(scene));
}

TEST(OcclusionRaysTest, WithoutAnIasTheTriangleMeshColourAlphaCountsOnlyWithAMesh) {
    OcclusionRays::SceneInfo scene;
    scene.use_ias = false;
    scene.triangle_mesh_alpha = 0.5f;
    EXPECT_FALSE(sceneNeedsNearestHit(scene));
    scene.has_triangle_mesh = true;
    EXPECT_TRUE(sceneNeedsNearestHit(scene));
}

TEST(OcclusionRaysTest, WithoutAnIasAnyMeshWithVertexAlphaKeepsTheNearestHit) {
    OcclusionRays::SceneInfo scene;
    scene.use_ias = false;
    scene.mesh_vertex_alpha_below_one = {false, true};
    EXPECT_TRUE(sceneNeedsNearestHit(scene));
}

TEST(OcclusionRaysTest, InstancesAreIgnoredWithoutAnIas) {
    OcclusionRays::SceneInfo scene = iasScene({instance(0.5f)});
    scene.use_ias = false;
    EXPECT_FALSE(sceneNeedsNearestHit(scene));
}

// The flag was added to the launch parameters without moving any other field or growing the
// struct: optixLaunch fails when it passes more bytes than a module's variable declares
// (optix_host.h, optixLaunch), and a custom-geometry module built against the earlier header
// must keep working. It lives in the padding after the two shadow bools, before bg_r.
TEST(OcclusionRaysTest, TheLaunchParameterFlagSitsInPaddingBeforeBackgroundColour) {
    const size_t flag = offsetof(BaseParams, occlusion_terminate_on_first_hit);
    EXPECT_GT(flag, offsetof(BaseParams, transparent_shadows_enabled));
    EXPECT_LE(flag + sizeof(bool), offsetof(BaseParams, bg_r));
    EXPECT_LE(offsetof(BaseParams, bg_r) - offsetof(BaseParams, transparent_shadows_enabled), 3u);
}
