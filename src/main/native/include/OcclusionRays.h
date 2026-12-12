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
 *
 * "Any hit gives the same answer" also needs the intersection to find the same hits whatever the
 * flags: a ray that ends at the first hit must still find one wherever a nearest-hit ray does.
 * OptiX's built-in curve intersector does not keep that promise. With TERMINATE_ON_FIRST_HIT it
 * misses hits that the same ray finds without the flag (menger's "curve open 4-point", radius
 * 0.75 around control points at +-0.6: 44 of 30,000 pixels; a thin curve differs too, by far
 * fewer). The cause inside OptiX is not known; tmin and tmax were ruled out. So a scene with a
 * curve keeps the nearest-hit path. The triangle, sphere, cylinder, cone and plane
 * programs were checked the same way (OcclusionRayFlagsIdentitySuite): identical images. A custom
 * geometry registered through the SPI is its registrant's to get right.
 */
namespace OcclusionRays {

/** What one instance contributes to the shadow payload of a ray that hits it. */
struct Occluder {
    float alpha = 1.0f;             // material alpha
    float coverage = 1.0f;          // setInstanceCoverage
    bool  vertex_alpha_below_one = false;  // a vertex of its mesh has alpha != 1 (stride 12)
    bool  hits_depend_on_ray_flags = false;  // its intersector finds other hits under the flag
};

inline bool blocksAllLight(const Occluder& occluder) {
    return occluder.alpha == 1.0f && occluder.coverage == 1.0f && !occluder.vertex_alpha_below_one
        && !occluder.hits_depend_on_ray_flags;
}

/** True for the geometry types whose intersector reports different hits under TERMINATE_ON_FIRST_HIT. */
inline bool hitsDependOnRayFlags(int geometry_type) {
    return geometry_type == GEOMETRY_TYPE_CURVE;
}

/** An IAS instance as far as its shadow payload goes. */
struct InstanceInfo {
    bool  active = true;           // false: removed, no ray hits it
    bool  visible = true;          // false: kept in the IAS, but masked out of every ray
    float alpha = 1.0f;
    float coverage = 1.0f;
    int   geometry_type = GEOMETRY_TYPE_SPHERE;
    int   mesh = -1;               // slot of its triangle mesh, -1 for none
    std::vector<int> aux_meshes;   // the further meshes of a nested instance
};

/** The scene state the decision reads, so it can be built and tested without a GPU. */
struct SceneInfo {
    bool  use_ias = true;
    float sphere_alpha = 1.0f;         // outside IAS mode the shadow programs read the sphere colour
    bool  has_triangle_mesh = false;   // outside IAS mode: the single triangle mesh
    float triangle_mesh_alpha = 1.0f;
    std::vector<bool> mesh_vertex_alpha_below_one;  // per mesh slot
    std::vector<InstanceInfo> instances;
};

/**
 * One occluder per thing a shadow ray can hit. Outside IAS mode the shadow programs read the
 * sphere colour whatever the geometry, so the sphere's and the triangle mesh's alpha both count,
 * and any mesh may be the one that is hit.
 */
inline std::vector<Occluder> occluders(const SceneInfo& scene) {
    const auto& flags = scene.mesh_vertex_alpha_below_one;
    const auto flagged = [&flags](int mesh) {
        return mesh >= 0 && static_cast<size_t>(mesh) < flags.size() && flags[static_cast<size_t>(mesh)];
    };
    std::vector<Occluder> result;
    if (!scene.use_ias) {
        const bool any_mesh = std::find(flags.begin(), flags.end(), true) != flags.end();
        result.push_back({scene.sphere_alpha, 1.0f, any_mesh});
        if (scene.has_triangle_mesh) result.push_back({scene.triangle_mesh_alpha, 1.0f, any_mesh});
        return result;
    }
    for (const InstanceInfo& inst : scene.instances) {
        if (!inst.active || !inst.visible) continue;
        const bool vertex_alpha = flagged(inst.mesh)
            || std::any_of(inst.aux_meshes.begin(), inst.aux_meshes.end(), flagged);
        result.push_back({inst.alpha, inst.coverage, vertex_alpha,
                          hitsDependOnRayFlags(inst.geometry_type)});
    }
    return result;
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
