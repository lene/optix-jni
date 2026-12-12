#include <gtest/gtest.h>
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
