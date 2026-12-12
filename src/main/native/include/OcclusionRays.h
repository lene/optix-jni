#ifndef OCCLUSION_RAYS_H
#define OCCLUSION_RAYS_H

#include <algorithm>
#include <vector>

#include "OptiXData.h"

/**
 * Which ray flags the ambient-occlusion rays of a scene may carry (optix-jni#145), decided on the
 * host so the decision is unit-testable (OcclusionRaysTest) and the shader only reads the result
 * (params.occlusion_terminate_on_first_hit).
 *
 * An occlusion ray ends at the nearest opaque hit and is charged the shadow attenuation of the
 * transparent hits it passed. TERMINATE_ON_FIRST_HIT ends it at the first hit traversal meets
 * instead, which saves the rest of the walk (and lets a custom intersection program exit early)
 * but makes the charge depend on the order the BVH is walked: a refitted and a rebuilt IAS then
 * render differently (optix-jni#121). That only matters when some hit can be charged less than
 * full. When every occluder blocks all light, any hit gives the same answer, so the first one
 * will do.
 *
 * "Blocks all light" means exactly what the shadow closest-hit programs write into the payload:
 * the material alpha times the instance coverage times (stride-12 meshes) the vertex alpha equal
 * 1.0. Anything else, including NaN, keeps the nearest-hit path.
 */
namespace OcclusionRays {

/** What one instance contributes to the shadow payload of a ray that hits it. */
struct Occluder {
    float alpha = 1.0f;             // material alpha
    float coverage = 1.0f;          // setInstanceCoverage
    bool  vertex_alpha_below_one = false;  // a vertex of its mesh has alpha != 1 (stride 12)
};

inline bool blocksAllLight(const Occluder& occluder) {
    return occluder.alpha == 1.0f && occluder.coverage == 1.0f && !occluder.vertex_alpha_below_one;
}

/** True if some occluder can be charged less than full, so occlusion rays must find the nearest hit. */
inline bool needsNearestHit(const std::vector<Occluder>& occluders) {
    return !std::all_of(occluders.begin(), occluders.end(), blocksAllLight);
}

/**
 * Whether a mesh has a vertex whose alpha is not exactly 1. Only the stride-12 RGBA layout
 * carries an alpha the shadow programs read (currentVertexRgba); the stride-9 alpha is not
 * used by them.
 */
inline bool hasVertexAlphaBelowOne(const float* vertices, unsigned int num_vertices,
                                   unsigned int stride) {
    if (stride < VERTEX_STRIDE_WITH_RGBA) return false;
    const unsigned int alpha_offset = VERTEX_OFFSET_RGBA + 3u;
    for (unsigned int i = 0; i < num_vertices; ++i) {
        if (vertices[static_cast<size_t>(i) * stride + alpha_offset] != 1.0f) return true;
    }
    return false;
}

}  // namespace OcclusionRays

#endif  // OCCLUSION_RAYS_H
