#include "include/OptiXWrapper.h"
#include "include/EnvMapCDF.h"
#include "include/EnvMapMapping.h"
#include "include/HdrLoader.h"
#include "include/SceneParameters.h"
#include "include/RenderConfig.h"
#include "include/PipelineManager.h"
#include "include/BufferManager.h"
#include "include/CausticsRenderer.h"
#include "include/DenoisePostprocess.h"
#include "include/DenoiserManager.h"
#include "include/ICausticsRenderer.h"
#include "include/OptiXContext.h"
#include "include/OptiXConstants.h"
#include "include/OptiXErrorChecking.h"
#include "include/AllocationFaults.h"
#include "include/OcclusionRays.h"
#include "include/VectorMath.h"
#include <iostream>
#include "include/OptixLogging.h"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cfloat>
#include <vector>
#include <map>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include "Project4D.h"
#include "stb_image.h"

namespace {
constexpr unsigned int RGBA8_BYTES_PER_PIXEL = 4;
constexpr unsigned int FLOAT_RGBA_BYTES_PER_PIXEL = 4 * sizeof(float);
// Instance visibility masks; every optixTrace call passes OptixVisibilityMask(255).
constexpr unsigned int VISIBILITY_MASK_ALL = 255;
constexpr unsigned int VISIBILITY_MASK_NONE = 0;

// Device memory that is freed on every way out, until release() hands it over. The data that is
// in use (a mesh's buffers, the IAS) is rebuilt into these first and swapped in last, so a failed
// allocation or build leaves what was live untouched (optix-jni#87, #81).
using DeviceBuffer = std::unique_ptr<void, decltype(&cudaFree)>;

DeviceBuffer allocateDevice(size_t bytes) {
    void* ptr = nullptr;
    cudaMallocChecked(&ptr, bytes);
    return DeviceBuffer(ptr, cudaFree);
}

DeviceBuffer uploadToDevice(const void* host, size_t bytes) {
    DeviceBuffer buffer = allocateDevice(bytes);
    CUDA_CHECK(cudaMemcpy(buffer.get(), host, bytes, cudaMemcpyHostToDevice));
    return buffer;
}

// Frees `current` (if any) and takes over `replacement`.
void replaceDevice(CUdeviceptr& current, DeviceBuffer& replacement) {
    if (current) cudaFree(reinterpret_cast<void*>(current));
    current = reinterpret_cast<CUdeviceptr>(replacement.release());
}

CUdeviceptr devicePointer(const DeviceBuffer& buffer) {
    return reinterpret_cast<CUdeviceptr>(buffer.get());
}

// The device buffers of one instance acceleration structure built over an instance array: the
// array itself and the IAS output. Both must live as long as a traversal can reach the IAS.
struct IASBuffers {
    OptixTraversableHandle handle = 0;
    CUdeviceptr d_output_buffer = 0;
    CUdeviceptr d_instances_buffer = 0;
    size_t bytes = 0;  // both buffers, for the nested-IAS test counters
};

// Builds an IAS over `instances`; the caller synchronizes the device before the IAS is traversed.
// Nothing leaks if a step throws.
IASBuffers buildInstanceArrayIAS(const OptiXContext& context, const std::vector<OptixInstance>& instances) {
    DeviceBuffer d_instances = uploadToDevice(instances.data(), instances.size() * sizeof(OptixInstance));

    OptixBuildInput build_input = {};
    build_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    build_input.instanceArray.instances = devicePointer(d_instances);
    build_input.instanceArray.numInstances = static_cast<unsigned int>(instances.size());

    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(context.getContext(), &accel_options, &build_input, 1, &sizes));

    DeviceBuffer d_temp = allocateDevice(sizes.tempSizeInBytes);
    DeviceBuffer d_output = allocateDevice(sizes.outputSizeInBytes);

    IASBuffers built;
    OPTIX_CHECK(optixAccelBuild(
        context.getContext(), 0, &accel_options, &build_input, 1,
        devicePointer(d_temp), sizes.tempSizeInBytes,
        devicePointer(d_output), sizes.outputSizeInBytes,
        &built.handle, nullptr, 0));

    built.bytes = sizes.outputSizeInBytes + instances.size() * sizeof(OptixInstance);
    built.d_output_buffer = reinterpret_cast<CUdeviceptr>(d_output.release());
    built.d_instances_buffer = reinterpret_cast<CUdeviceptr>(d_instances.release());
    return built;
}

// Frees the buffers of sub-IASes and empties the list. Callers make sure no render still runs.
template <typename Buffers>
void releaseIASBuffers(Buffers& buffers) {
    for (const auto& ias : buffers) {
        cudaFree(reinterpret_cast<void*>(ias.d_output_buffer));
        cudaFree(reinterpret_cast<void*>(ias.d_instances_buffer));
    }
    buffers.clear();
}

// The GAS of a triangle mesh built from the given buffers. It touches nothing but what it
// returns (the caller owns the output buffer), so a failure leaves every mesh slot as it was.
OptiXContext::GASBuildResult buildMeshGAS(
    OptiXContext& context,
    CUdeviceptr d_vertices, unsigned int num_vertices,
    CUdeviceptr d_indices, unsigned int num_triangles,
    unsigned int vertex_stride, bool allow_update
) {
    // PREFER_FAST_TRACE: optimizes the BVH for ray traversal speed; ALLOW_COMPACTION: enables
    // memory compaction. 4D-projected meshes (Sprint 18.3) also need ALLOW_UPDATE so
    // updateMesh4DProjection can refit the GAS via OPERATION_UPDATE after re-launching the
    // projection kernel into the same buffer.
    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags =
        OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    if (allow_update) accel_options.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;
    return context.buildTriangleGAS(
        d_vertices, num_vertices, d_indices, num_triangles, accel_options, vertex_stride);
}

// Bounds of host vertex positions (x, y, z first in each stride); {0,0,0} for no vertices, so a
// caustics target never turns non-finite.
void vertexBounds(const float* vertices, unsigned int num_vertices, unsigned int stride,
                  float3& lo, float3& hi) {
    if (num_vertices == 0) { lo = hi = {0, 0, 0}; return; }
    lo = {FLT_MAX, FLT_MAX, FLT_MAX};
    hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (unsigned int i = 0; i < num_vertices; ++i) {
        const float* v = vertices + i * stride;
        lo.x = fminf(lo.x, v[0]); lo.y = fminf(lo.y, v[1]); lo.z = fminf(lo.z, v[2]);
        hi.x = fmaxf(hi.x, v[0]); hi.y = fmaxf(hi.y, v[1]); hi.z = fmaxf(hi.z, v[2]);
    }
}
}  // namespace

/**
 * OptiXWrapper implementation using composition.
 * Coordinates SceneParameters, RenderConfig, PipelineManager, BufferManager, and ICausticsRenderer.
 *
 * This refactored version reduces OptiXWrapper from 1040 lines to ~250 lines by delegating
 * responsibilities to focused component classes.
 */
struct OptiXWrapper::Impl {
    OptiXContext optix_context;
    SceneParameters scene;
    RenderConfig config;
    PipelineManager pipeline_manager;
    BufferManager buffer_manager;
    std::unique_ptr<DenoiserManager> denoiser_manager;
    std::unique_ptr<CausticsRenderer> default_caustics_renderer;
    ICausticsRenderer* caustics_renderer = nullptr; // points to default or injected override

    OptixTraversableHandle gas_handle = 0;
    bool pipeline_built = false;
    bool initialized = false;
    bool denoising_enabled = false;
    bool ser_supported = false;          // Ada Lovelace+ GPU supports shader execution reordering
    bool fail_next_projection_readback = false;  // test hook for setProjectedMesh's -2 (#41)

    // Triangle mesh GPU state
    struct TriangleMeshGPU {
        CUdeviceptr d_vertices = 0;           // GPU vertex buffer
        CUdeviceptr d_indices = 0;            // GPU index buffer
        OptixTraversableHandle gas_handle = 0; // Triangle GAS
        CUdeviceptr d_gas_output_buffer = 0;  // GAS memory
        bool gas_built = false;               // True if GAS is ready
        unsigned int num_vertices = 0;
        unsigned int num_triangles = 0;
        unsigned int vertex_stride = 8;

        // Some vertex has an alpha that is not 1 (stride 12): occlusion rays then keep the nearest
        // hit (OcclusionRays.h). A full upload sets it from the new vertices; an attribute update
        // of a range can only raise it, so a mesh stays flagged once a translucent vertex was in it.
        bool has_vertex_alpha_below_one = false;

        // Object-space bounds of the vertices: the photon target of every instance of this mesh
        // (optix-jni#63; one renderer-wide box aimed all instances at the last mesh's bounds).
        // aabb_stale: updateMesh4DProjection moved the vertices on the device; render() reads
        // them back only when caustics need the bounds.
        float3 aabb_min = {0, 0, 0};
        float3 aabb_max = {0, 0, 0};
        bool aabb_stale = false;

        // GPU 4D projection sub-struct (Sprint 18.3). Populated only when
        // setTriangleMesh4DQuads uploaded this mesh. CPU-uploaded meshes
        // leave face_count == 0 and are unaffected by the 4D code paths.
        struct Projection4D {
            CUdeviceptr  d_quads_4d = 0;       // length 4*face_count, float4 per corner
            CUdeviceptr  d_uvs = 0;            // length 4*face_count float2, or 0
            unsigned int face_count = 0;       // 0 = not a 4D-projected mesh
            unsigned int verts_per_face = 4;   // Sprint 19 will set 0 for n-gon path
            Projection4DParams params{};       // current rotation+projection state
        } projection4d;
    };
    std::vector<TriangleMeshGPU> triangle_meshes;

    // Instance Acceleration Structure (IAS) state for multi-object scenes
    struct ObjectInstance {
        GeometryType geometry_type;           // Sphere or Triangle mesh
        OptixTraversableHandle gas_handle;    // GAS for this geometry type
        float transform[12];                  // 4x3 row-major transform matrix
        float color[4];                       // RGBA material color
        float ior;                            // Index of refraction
        float roughness;                      // 0=mirror, 1=diffuse (default: 0.5)
        float metallic;                       // 0=dielectric, 1=metal (default: 0.0)
        float specular;                       // Specular intensity (default: 0.5)
        float emission;                       // Emission intensity (default: 0.0)
        float film_thickness;                 // Thin-film thickness in nm (0 = none)
        float cauchy_a;                       // Cauchy A coefficient
        float cauchy_b;                       // Cauchy B coefficient (0 = no dispersion)
        int geometry_data_index;              // Index into geometry-specific data buffer (-1 = unused)
        int procedural_type;                  // 0=none, 1=value_noise, 2=fbm, 3=worley, 4=gradient
        float procedural_scale;               // Noise coordinate scale (default 1.0)
        int normal_texture_index;             // Normal map index (-1 = no normal map)
        int roughness_texture_index;          // Roughness map index (-1 = no roughness map)
        int image_texture_index;              // Image texture index for cone/plane (-1 = none)
        int metallic_texture_index;           // Metallic map index (-1 = no metallic map)
        int ao_texture_index;                 // AO map index (-1 = no AO map)
        int height_texture_index;             // Height map index (-1 = no height map)
        bool active;                          // True if instance is enabled
        size_t mesh_index;                    // Index into triangle_meshes (SIZE_MAX = not a triangle)
        float coverage = 1.0f;                // How much of the instance is present (0..1)
        bool visible = true;                  // False: kept in the IAS, but no ray hits it
        float object_frame[12] = {};          // World -> [0,1]^3 bounding box (setObjectFrame)
        bool has_object_frame = false;
    };

    std::vector<ObjectInstance> instances;    // All object instances
    OptixTraversableHandle ias_handle = 0;    // Top-level IAS handle
    CUdeviceptr d_ias_output_buffer = 0;      // IAS memory
    CUdeviceptr d_instances_buffer = 0;       // OptixInstance array on GPU
    CUdeviceptr d_instance_materials = 0;     // InstanceMaterial array on GPU
    // Custom-geometry SPI (Task 1.1c): per-instance data blobs for registered
    // primitives. Host-side, indexed by ObjectInstance.geometry_data_index;
    // packed + uploaded (uniform stride) to d_custom_geometry_data in buildIAS.
    std::vector<std::vector<char>> custom_geometry_blobs;
    CUdeviceptr d_custom_geometry_data = 0;   // Packed per-instance custom data on GPU
    size_t custom_geometry_stride = 0;        // Bytes per blob (uniform)
    bool ias_dirty = false;                   // True if IAS needs rebuild (instances added/removed)
    // optix-jni#66: what changed without changing the instance list. Transforms and visibility
    // re-upload the OptixInstance array and refit the IAS; material fields re-upload only the
    // InstanceMaterial array. Neither reallocates or rebuilds.
    bool ias_instances_dirty = false;
    bool ias_materials_dirty = false;
    unsigned int ias_built_count = 0;         // instances in the built IAS
    unsigned long ias_full_builds = 0;        // counters for tests (iasUpdateCounts)
    unsigned long ias_in_place_updates = 0;
    bool use_ias = false;                     // True = multi-object mode
    unsigned int max_instances = 64;          // Configurable instance limit
    bool max_instances_warning_shown = false; // Suppress repeated warnings

    // GAS registry: geometry type -> GAS data
    // Allows sharing GAS between instances of the same type
    struct GASData {
        OptixTraversableHandle handle;
        CUdeviceptr gas_buffer;
        CUdeviceptr aabb_buffer;  // For custom primitives (0 for triangles)
    };
    std::map<GeometryType, GASData> gas_registry;

    // Custom-geometry instances (Task 1.1d's generic SPI) each get their own GAS, keyed by
    // instanceId rather than shared by GeometryType. Unlike sphere/cone/etc. (one canonical
    // unit-shape GAS at the origin, positioned per-instance via a real IAS transform), this
    // SPI's callers bake each instance's actual world-space position into its blob and pass
    // an identity transform -- the intersection shader works entirely in world space, so the
    // GAS's AABB must match THIS instance's real position, not whichever instance of the
    // type happened to be added first. See addCustomGeometryInstance.
    std::map<int, GASData> custom_geometry_gas_registry;

    // Texture management
    std::vector<TextureData> textures;
    std::map<std::string, int> texture_name_to_index;
    CUdeviceptr d_texture_objects = 0;        // Device array of cudaTextureObject_t for Params
    size_t last_texture_count = 0;             // Avoids redundant cudaFree+cudaMalloc per frame

    // IBL CDF textures
    cudaTextureObject_t m_env_cdf_marginal = 0;
    cudaTextureObject_t m_env_cdf_cond     = 0;
    cudaTextureObject_t m_env_pdf          = 0;
    int                 m_env_width        = 0;
    int                 m_env_height       = 0;
    int                 m_env_texture      = -1;  // index of the texture the CDF was built from
    std::vector<cudaArray_t> m_cdf_arrays;   // for cleanup

    // Cylinder geometry data (host-side storage, uploaded to GPU before render)
    std::vector<CylinderData> cylinder_data;
    CUdeviceptr d_cylinder_data = 0;          // Device array of CylinderData for Params
    size_t last_cylinder_count = 0;            // Avoids redundant re-upload per frame

    // Track cylinder GAS buffers for proper cleanup (each cylinder has its own GAS)
    std::vector<GASData> cylinder_gas_buffers;

    // Cone geometry data (host-side storage, uploaded to GPU before render)
    std::vector<ConeData> cone_data;
    CUdeviceptr d_cone_data = 0;               // Device array of ConeData for Params
    size_t last_cone_count = 0;                // Avoids redundant re-upload per frame

    // Track cone GAS buffers for proper cleanup (each cone has its own GAS)
    std::vector<GASData> cone_gas_buffers;

    // Plane geometry data (host-side storage, uploaded to GPU before render)
    std::vector<PlaneData> plane_data;
    CUdeviceptr d_plane_data = 0;              // Device array of PlaneData for Params
    size_t last_plane_count = 0;               // Avoids redundant re-upload per frame

    // Track plane GAS buffers for proper cleanup (each plane has its own GAS)
    std::vector<GASData> plane_gas_buffers;

    // Curve geometry data (host-side storage, uploaded to GPU before render)
    std::vector<CurveData> curve_data;
    CUdeviceptr d_curve_data = 0;              // Device array of CurveData for Params
    size_t last_curve_count = 0;               // Avoids redundant re-upload per frame

    // Track curve device buffers and GAS lifetime
    struct CurveGPUData {
        CUdeviceptr d_points = 0;
        CUdeviceptr d_widths = 0;
        CUdeviceptr d_segment_indices = 0;
        GASData gas = {};
    };
    std::vector<CurveGPUData> curve_gpu_buffers;

    // Sub-IAS lifetime storage for recursive-IAS Menger sponges (Sprint 18.4).
    // Each entry owns one nested IAS layer's instance buffer + IAS output buffer.
    using SubIASData = IASBuffers;
    std::vector<SubIASData> sub_ias_buffers;

    // Nested IAS instances (lene/menger#210): the DAG, and the sub-IASes built from it for the
    // instance ids of the last IAS build. The ids (the instance's own, and the extra material
    // slots after the active instances, one per leaf mesh other than the root's) are only known
    // when the IAS is built, so the sub-IASes are built then and kept while the key (those ids and
    // the leaf GAS handles) stays the same.
    struct NestedInstance {
        size_t instance_index = 0;          // into instances
        nested_ias::Dag dag;
        int root_mesh = 0;                  // the instance's own mesh slot (first leaf mesh)
        std::vector<int> aux_meshes;        // the other distinct leaf meshes, ascending
        unsigned int root_id = 0;           // instance id of the instance, from the last refresh
        unsigned int aux_base = 0;          // id of aux_meshes[0]'s material slot
        OptixTraversableHandle root_handle = 0;
        std::vector<SubIASData> sub_ias;
        std::vector<unsigned long long> built_key;
    };
    std::vector<NestedInstance> nested_instances;
    unsigned long nested_sub_ias_builds = 0;   // counter for tests (nestedSubIASStats)
    // Replaced sub-IASes: the live IAS may still point at them until the next build succeeds.
    std::vector<SubIASData> retired_sub_ias;

    // One entry per instance a ray can hit (active and visible): what a shadow ray that hits it
    // writes into its payload. The input of the occlusion-ray flag decision (OcclusionRays.h).
    // Outside IAS mode the shadow programs read the sphere colour, whatever the geometry, so the
    // sphere's and the triangle mesh's alpha both count, and any mesh may be the one that is hit.
    std::vector<OcclusionRays::Occluder> shadowOccluders() const {
        const bool any_mesh_vertex_alpha = std::any_of(
            triangle_meshes.begin(), triangle_meshes.end(),
            [](const TriangleMeshGPU& mesh) { return mesh.has_vertex_alpha_below_one; });
        std::vector<OcclusionRays::Occluder> occluders;
        if (!use_ias) {
            occluders.push_back({scene.getSphere().color[3], 1.0f, any_mesh_vertex_alpha});
            if (scene.hasTriangleMesh())
                occluders.push_back({scene.getTriangleMesh().color[3], 1.0f, any_mesh_vertex_alpha});
            return occluders;
        }
        for (size_t i = 0; i < instances.size(); ++i) {
            const ObjectInstance& inst = instances[i];
            if (!inst.active || !inst.visible) continue;  // no ray hits it
            bool vertex_alpha = inst.mesh_index < triangle_meshes.size()
                && triangle_meshes[inst.mesh_index].has_vertex_alpha_below_one;
            for (const NestedInstance& nested : nested_instances) {
                if (nested.instance_index != i) continue;
                for (int mesh : nested.aux_meshes)
                    vertex_alpha = vertex_alpha
                        || triangle_meshes[static_cast<size_t>(mesh)].has_vertex_alpha_below_one;
            }
            occluders.push_back({inst.color[3], inst.coverage, vertex_alpha});
        }
        return occluders;
    }

    // The instance id whose material slot holds `mesh`'s buffers for this nested instance.
    static unsigned int nestedSlot(const NestedInstance& nested, int mesh);
    // Builds the sub-IASes of `nested` bottom-up, one per distinct reachable inner node.
    std::vector<SubIASData> buildNestedSubIAS(const NestedInstance& nested, OptixTraversableHandle& root);

    Impl()
        : pipeline_manager(optix_context)
        , buffer_manager(optix_context)
    {
        default_caustics_renderer = std::make_unique<CausticsRenderer>(
            optix_context, pipeline_manager, buffer_manager);
        caustics_renderer = default_caustics_renderer.get();
    }

    void releaseCDFTextures();
    void computeAndUploadEnvMapCDF(const float* rgba, int width, int height, int texture);
    void rebuildEnvMapCDF();
    // Applies `change` to the config; if that changes the sun exclusion, the env map's sampling
    // tables are rebuilt, and the old exclusion stays if the rebuild throws.
    template <typename Change> void changeSunExclusion(Change change);
    // The photon targets of caustics: one bounding sphere per visible refractive instance (each
    // triangle instance from its own mesh's bounds, optix-jni#63) and the merged one.
    void computeCausticTargets(CausticsParams& c);
};

void OptiXWrapper::Impl::computeCausticTargets(CausticsParams& c) {
    const auto& sphere = scene.getSphere();
    float3 cmin = {FLT_MAX, FLT_MAX, FLT_MAX};
    float3 cmax = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    int refractive_count = 0;   // total refractive instances seen
    int nt = 0;                 // per-instance targets written (capped at MAX)
    const auto addTarget = [&](float3 lo, float3 hi) {
        cmin = {fminf(cmin.x, lo.x), fminf(cmin.y, lo.y), fminf(cmin.z, lo.z)};
        cmax = {fmaxf(cmax.x, hi.x), fmaxf(cmax.y, hi.y), fmaxf(cmax.z, hi.z)};
        if (nt >= CausticsParams::MAX_CAUSTIC_TARGETS) return;
        const float dx = hi.x - lo.x, dy = hi.y - lo.y, dz = hi.z - lo.z;
        c.caustic_targets[nt*4+0] = (lo.x + hi.x) * 0.5f;
        c.caustic_targets[nt*4+1] = (lo.y + hi.y) * 0.5f;
        c.caustic_targets[nt*4+2] = (lo.z + hi.z) * 0.5f;
        c.caustic_targets[nt*4+3] = 0.5f * sqrtf(dx*dx + dy*dy + dz*dz);
        ++nt;
    };

    for (const auto& inst : instances) {
        // A hidden instance gets no photons aimed at it: no ray can reach it.
        if (!inst.active || !inst.visible || inst.ior <= MaterialConstants::IOR_REFRACTIVE_MIN) continue;
        const float* t = inst.transform;
        if (inst.geometry_type == GEOMETRY_TYPE_SPHERE) {
            ++refractive_count;
            const float r = sphere.radius * sqrtf(t[0]*t[0] + t[1]*t[1] + t[2]*t[2]);
            const float3 center = {t[3], t[7], t[11]};
            if (nt < CausticsParams::MAX_CAUSTIC_TARGETS) {
                // Exact sphere, not the sphere around its box.
                c.caustic_targets[nt*4+0] = center.x;
                c.caustic_targets[nt*4+1] = center.y;
                c.caustic_targets[nt*4+2] = center.z;
                c.caustic_targets[nt*4+3] = r;
                ++nt;
            }
            cmin = {fminf(cmin.x, center.x - r), fminf(cmin.y, center.y - r), fminf(cmin.z, center.z - r)};
            cmax = {fmaxf(cmax.x, center.x + r), fmaxf(cmax.y, center.y + r), fmaxf(cmax.z, center.z + r)};
        } else if (inst.geometry_type == GEOMETRY_TYPE_TRIANGLE
                   && inst.mesh_index < triangle_meshes.size()) {
            ++refractive_count;
            auto& mesh = triangle_meshes[inst.mesh_index];
            if (mesh.aabb_stale && c.enabled) {
                // updateMesh4DProjection moved the vertices on the device: read them back once.
                std::vector<float> v(static_cast<size_t>(mesh.num_vertices) * mesh.vertex_stride);
                if (cudaMemcpy(v.data(), reinterpret_cast<void*>(mesh.d_vertices),
                               v.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
                    vertexBounds(v.data(), mesh.num_vertices, mesh.vertex_stride,
                                 mesh.aabb_min, mesh.aabb_max);
                    mesh.aabb_stale = false;
                } else {
                    OPTIX_LOG(ERROR) << "[OptiX] caustics: mesh " << inst.mesh_index
                                     << " bounds readback failed, using its previous bounds" << std::endl;
                }
            }
            const float3 lo = mesh.aabb_min, hi = mesh.aabb_max;
            float3 imin = {FLT_MAX, FLT_MAX, FLT_MAX};
            float3 imax = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (int k = 0; k < 8; ++k) {
                const float x = (k & 1) ? hi.x : lo.x;
                const float y = (k & 2) ? hi.y : lo.y;
                const float z = (k & 4) ? hi.z : lo.z;
                const float wx = t[0]*x + t[1]*y + t[2]*z + t[3];
                const float wy = t[4]*x + t[5]*y + t[6]*z + t[7];
                const float wz = t[8]*x + t[9]*y + t[10]*z + t[11];
                imin = {fminf(imin.x, wx), fminf(imin.y, wy), fminf(imin.z, wz)};
                imax = {fmaxf(imax.x, wx), fmaxf(imax.y, wy), fmaxf(imax.z, wz)};
            }
            addTarget(imin, imax);
        }
        // Cylinder: no target (not a typical caustic material)
    }

    if (refractive_count > 0) {
        c.caustic_target_center[0] = (cmin.x + cmax.x) * 0.5f;
        c.caustic_target_center[1] = (cmin.y + cmax.y) * 0.5f;
        c.caustic_target_center[2] = (cmin.z + cmax.z) * 0.5f;
        const float dx = cmax.x - cmin.x, dy = cmax.y - cmin.y, dz = cmax.z - cmin.z;
        c.caustic_target_radius = 0.5f * sqrtf(dx*dx + dy*dy + dz*dz);
        // Per-instance emission targets: use them unless there were more refractive
        // instances than slots, in which case fall back to the single merged target.
        if (refractive_count <= CausticsParams::MAX_CAUSTIC_TARGETS) {
            c.num_caustic_targets = nt;
        } else {
            std::memcpy(&c.caustic_targets[0], c.caustic_target_center, sizeof(float) * 3);
            c.caustic_targets[3] = c.caustic_target_radius;
            c.num_caustic_targets = 1;
        }
    } else {
        // Fallback: use scene sphere (backward compat with non-IAS mode)
        std::memcpy(c.caustic_target_center, sphere.center, sizeof(float) * 3);
        c.caustic_target_radius = sphere.radius;
        std::memcpy(&c.caustic_targets[0], sphere.center, sizeof(float) * 3);
        c.caustic_targets[3] = sphere.radius;
        c.num_caustic_targets = 1;
    }
}

std::vector<float> OptiXWrapper::causticTargetsForTest() {
    CausticsParams c{};
    c.enabled = true;
    impl->computeCausticTargets(c);
    return {c.caustic_targets, c.caustic_targets + 4 * c.num_caustic_targets};
}

OptiXWrapper::OptiXWrapper() : impl(std::make_unique<Impl>()) {
}

OptiXWrapper::~OptiXWrapper() {
    // dispose()'s per-step isolation already catches everything internally; this direct wrap
    // is defense-in-depth so a destructor-throw can never happen even if that changes.
    try {
        dispose();
    } catch (...) {
        OPTIX_LOG(ERROR) << "[OptiXWrapper] Unknown error in destructor" << std::endl;
    }
}

bool OptiXWrapper::initialize(unsigned int maxInstances) {
    try {
        // Store configurable limit
        impl->max_instances = maxInstances;
        impl->instances.reserve(maxInstances);

        bool success = impl->optix_context.initialize();
        if (!success) {
            OPTIX_LOG(ERROR) << "[OptiX] OptiXContext initialization failed" << std::endl;
            return false;
        }

        // Check if GPU supports shader execution reordering (Ada Lovelace+, CC 8.9+)
        cudaDeviceProp props;
        if (cudaGetDeviceProperties(&props, 0) == cudaSuccess) {
            impl->ser_supported = (props.major >= 9) ||
                                  (props.major == 8 && props.minor >= 9);
        } else {
            OPTIX_LOG(ERROR) << "[OptiX] Warning: cudaGetDeviceProperties failed — "
                      << "SER support cannot be determined, assuming unsupported." << std::endl;
        }

        impl->initialized = true;
        return true;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[OptiX] Initialization failed: " << e.what() << std::endl;
        return false;
    }
}

void OptiXWrapper::setSphere(float x, float y, float z, float radius) {
    impl->scene.setSphere(x, y, z, radius);
}

void OptiXWrapper::setSphereColor(float r, float g, float b, float a) {
    impl->scene.setSphereColor(r, g, b, a);
}

void OptiXWrapper::setIOR(float ior) {
    impl->scene.setIOR(ior);
}

void OptiXWrapper::setScale(float scale) {
    impl->scene.setScale(scale);
}

void OptiXWrapper::setCamera(const float* eye, const float* lookAt, const float* up, float fov) {
    impl->scene.setCamera(
        eye, lookAt, up, fov,
        impl->config.getImageWidth(),
        impl->config.getImageHeight()
    );
}

void OptiXWrapper::updateImageDimensions(int width, int height) {
    impl->config.setImageDimensions(width, height);
}

void OptiXWrapper::setLight(const float* direction, float intensity) {
    // Backward compatible: convert to single directional light
    Light light;
    light.type = LightType::DIRECTIONAL;

    float normalized_dir[3];
    std::memcpy(normalized_dir, direction, 3 * sizeof(float));
    VectorMath::normalize3f(normalized_dir);
    std::memcpy(light.direction, normalized_dir, 3 * sizeof(float));

    light.position[0] = 0.0f;
    light.position[1] = 0.0f;
    light.position[2] = 0.0f;

    light.color[0] = 1.0f;
    light.color[1] = 1.0f;
    light.color[2] = 1.0f;

    light.intensity = intensity;

    setLights(&light, 1);
}

void OptiXWrapper::setLights(const Light* lights, int count) {
    if (count < 0 || count > RayTracingConstants::MAX_LIGHTS) {
        throw std::invalid_argument(
            "Light count " + std::to_string(count) +
            " out of range [0, " + std::to_string(RayTracingConstants::MAX_LIGHTS) + "]"
        );
    }

    if (lights == nullptr && count > 0) {
        throw std::invalid_argument("Light array is null but count is " + std::to_string(count));
    }

    impl->scene.setLights(lights, count);
}

void OptiXWrapper::setShadows(bool enabled) {
    impl->config.setShadows(enabled);
}

void OptiXWrapper::setTransparentShadows(bool enabled) {
    impl->config.setTransparentShadows(enabled);
}

void OptiXWrapper::setBackgroundColor(float r, float g, float b) {
    impl->config.setBackgroundColor(r, g, b);
}

void OptiXWrapper::setFog(float density, float r, float g, float b) {
    impl->config.setFog(density, r, g, b);
}

void OptiXWrapper::setEnvironmentMap(int textureIndex) {
    impl->config.setEnvMapIndex(textureIndex);
}

void OptiXWrapper::setToneMapping(int operatorId, float exposure) {
    impl->config.setToneMapping(operatorId, exposure);
}

void OptiXWrapper::setAmbient(int samples, float radius) {
    impl->config.setAmbient(samples, radius);
}

void OptiXWrapper::setIBL(bool enabled, float strength, int samples) {
    impl->config.setIBL(enabled, strength, samples);
}

void OptiXWrapper::setIBLSunExclusion(float x, float y, float z, float half_angle_deg) {
    impl->changeSunExclusion([&](RenderConfig& config) {
        config.setIBLSunExclusion(x, y, z, half_angle_deg);
    });
}

void OptiXWrapper::clearIBLSunExclusion() {
    impl->changeSunExclusion([](RenderConfig& config) { config.clearIBLSunExclusion(); });
}

void OptiXWrapper::setAccumulationFrames(int n) {
    impl->config.setAccumulationFrames(n);
}

void OptiXWrapper::setDenoisingEnabled(bool enabled) {
    impl->denoising_enabled = enabled;
}

bool OptiXWrapper::isDenoisingEnabled() const {
    return impl->denoising_enabled;
}

void OptiXWrapper::setProceduralTexture(int instanceId, int proceduralType,
                                         float proceduralScale) {
    if (instanceId < 0 || instanceId >= (int)impl->instances.size()) return;
    impl->instances[instanceId].procedural_type  = proceduralType;
    impl->instances[instanceId].procedural_scale = proceduralScale;
    impl->ias_materials_dirty = true;
}

void OptiXWrapper::setObjectFrame(int instanceId, const float worldToLocal[12]) {
    if (instanceId < 0 || instanceId >= (int)impl->instances.size()) return;
    std::memcpy(impl->instances[instanceId].object_frame, worldToLocal, 12 * sizeof(float));
    impl->instances[instanceId].has_object_frame = true;
    impl->ias_materials_dirty = true;
}

void OptiXWrapper::setMapTextures(int instanceId, int normalTextureIndex, int roughnessTextureIndex,
    int metallicTextureIndex, int aoTextureIndex, int heightTextureIndex) {
    if (instanceId < 0 || instanceId >= (int)impl->instances.size()) return;
    impl->instances[instanceId].normal_texture_index    = normalTextureIndex;
    impl->instances[instanceId].roughness_texture_index = roughnessTextureIndex;
    impl->instances[instanceId].metallic_texture_index  = metallicTextureIndex;
    impl->instances[instanceId].ao_texture_index        = aoTextureIndex;
    impl->instances[instanceId].height_texture_index    = heightTextureIndex;
    impl->ias_materials_dirty = true;
}

void OptiXWrapper::setImageTexture(int instanceId, int imageTextureIndex) {
    if (instanceId < 0 || instanceId >= (int)impl->instances.size()) return;
    impl->instances[instanceId].image_texture_index = imageTextureIndex;
    impl->ias_materials_dirty = true;
}

void OptiXWrapper::clearPlanes() {
    impl->config.clearPlanes();
}

void OptiXWrapper::addPlane(int axis, bool positive, float value) {
    impl->config.addPlane(axis, positive, value);
}

void OptiXWrapper::addPlaneSolidColor(int axis, bool positive, float value, float r, float g, float b) {
    impl->config.addPlaneSolidColor(axis, positive, value, r, g, b);
}

void OptiXWrapper::addPlaneCheckerColors(int axis, bool positive, float value,
                                         float r1, float g1, float b1,
                                         float r2, float g2, float b2) {
    impl->config.addPlaneCheckerColors(axis, positive, value, r1, g1, b1, r2, g2, b2);
}

void OptiXWrapper::addPlaneSolidColorWithMaterial(
    int axis, bool positive, float value,
    float r, float g, float b,
    float roughness, float metallic, float specular, float emission,
    int imageTextureIndex
) {
    impl->config.addPlaneSolidColorWithMaterial(
        axis, positive, value, r, g, b,
        roughness, metallic, specular, emission, imageTextureIndex);
}

void OptiXWrapper::addPlaneCheckerColorsWithMaterial(
    int axis, bool positive, float value,
    float r1, float g1, float b1, float r2, float g2, float b2,
    float roughness, float metallic, float specular, float emission,
    int imageTextureIndex
) {
    impl->config.addPlaneCheckerColorsWithMaterial(
        axis, positive, value, r1, g1, b1, r2, g2, b2,
        roughness, metallic, specular, emission, imageTextureIndex);
}

void OptiXWrapper::setAntialiasing(bool enabled, int maxDepth, float threshold) {
    impl->config.setAntialiasing(enabled, maxDepth, threshold);
}

void OptiXWrapper::setMaxRayDepth(int depth) {
    impl->config.setMaxRayDepth(depth);
}

void OptiXWrapper::setMinRayWeight(float weight) {
    impl->config.setMinRayWeight(weight);
}

void OptiXWrapper::setCaustics(bool enabled, int photonsPerIter, int iterations, float initialRadius, float alpha) {
    impl->config.setCaustics(enabled, photonsPerIter, iterations, initialRadius, alpha);
}

void OptiXWrapper::setCausticsIntensity(float intensity) {
    impl->config.setCausticsIntensity(intensity);
}

int OptiXWrapper::setTriangleMesh(
    const float* vertices,
    unsigned int num_vertices,
    const unsigned int* indices,
    unsigned int num_triangles,
    unsigned int vertex_stride
) {
    Impl::TriangleMeshGPU mesh_entry;

    // CR-5(f): guard every allocation so a later failure frees what was already allocated —
    // otherwise a failed cudaMalloc/cudaMemcpy left the mesh registered (push_back below) with
    // garbage/leaked device pointers. Throwing surfaces as a Java exception via JNIBindings.
    // Guards released only once mesh_entry is fully valid and committed below.
    cudaError_t cuda_err;

    // Allocate and copy vertex buffer
    size_t vertex_size =
        num_vertices * vertex_stride * sizeof(float);
    if ((cuda_err = cudaMalloc(
            reinterpret_cast<void**>(&mesh_entry.d_vertices), vertex_size)) != cudaSuccess) {
        throw std::runtime_error(
            std::string("setTriangleMesh: vertex cudaMalloc failed: ") + cudaGetErrorString(cuda_err));
    }
    auto d_vertices_guard = std::unique_ptr<void, decltype(&cudaFree)>(
        reinterpret_cast<void*>(mesh_entry.d_vertices), cudaFree);
    if ((cuda_err = cudaMemcpy(
            reinterpret_cast<void*>(mesh_entry.d_vertices),
            vertices, vertex_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        throw std::runtime_error(
            std::string("setTriangleMesh: vertex cudaMemcpy failed: ") + cudaGetErrorString(cuda_err));
    }

    // Allocate and copy index buffer (3 indices per triangle)
    size_t index_size =
        num_triangles * 3 * sizeof(unsigned int);
    if ((cuda_err = cudaMalloc(
            reinterpret_cast<void**>(&mesh_entry.d_indices), index_size)) != cudaSuccess) {
        throw std::runtime_error(
            std::string("setTriangleMesh: index cudaMalloc failed: ") + cudaGetErrorString(cuda_err));
    }
    auto d_indices_guard = std::unique_ptr<void, decltype(&cudaFree)>(
        reinterpret_cast<void*>(mesh_entry.d_indices), cudaFree);
    if ((cuda_err = cudaMemcpy(
            reinterpret_cast<void*>(mesh_entry.d_indices),
            indices, index_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        throw std::runtime_error(
            std::string("setTriangleMesh: index cudaMemcpy failed: ") + cudaGetErrorString(cuda_err));
    }

    // Store mesh metadata for GAS building
    mesh_entry.num_vertices = num_vertices;
    mesh_entry.num_triangles = num_triangles;
    mesh_entry.vertex_stride = vertex_stride;
    mesh_entry.gas_built = false;
    mesh_entry.has_vertex_alpha_below_one =
        OcclusionRays::hasVertexAlphaBelowOne(vertices, num_vertices, vertex_stride);
    vertexBounds(vertices, num_vertices, vertex_stride, mesh_entry.aabb_min, mesh_entry.aabb_max);

    auto mesh_index = static_cast<int>(impl->triangle_meshes.size());
    impl->triangle_meshes.push_back(mesh_entry);

    // Update scene parameters (latest mesh metadata)
    impl->scene.setTriangleMeshMeta(
        num_vertices, num_triangles
    );
    auto& mesh_params =
        impl->scene.getTriangleMeshMutable();
    mesh_params.d_vertices = mesh_entry.d_vertices;
    mesh_params.d_indices = mesh_entry.d_indices;
    mesh_params.vertex_stride = vertex_stride;

    // Ownership transferred to impl->triangle_meshes / impl->scene — the guards must not free
    // these buffers now.
    d_vertices_guard.release();
    d_indices_guard.release();

    return mesh_index;
}

// Compose the 4D rotation matrix on the host as R_xw * R_yw * R_zw,
// matching Rotation.scala line 41. Result is row-major float[16].
namespace {

inline void rotation_plane(float out[16], int row, int col, float deg) {
    float rad = deg * 0.017453292519943295f;
    float c = std::cos(rad);
    float s = std::sin(rad);
    for (int i = 0; i < 16; ++i) out[i] = 0.0f;
    for (int i = 0; i < 4; ++i) out[i * 4 + i] = 1.0f;
    out[row * 4 + row] = c;
    out[row * 4 + col] = s;
    out[col * 4 + row] = -s;
    out[col * 4 + col] = c;
}

inline void mat4_mul(float out[16], const float a[16], const float b[16]) {
    float r[16];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                s += a[i * 4 + k] * b[k * 4 + j];
            }
            r[i * 4 + j] = s;
        }
    }
    for (int i = 0; i < 16; ++i) out[i] = r[i];
}

inline void compose_rotation_xw_yw_zw(
    float out[16], float deg_xw, float deg_yw, float deg_zw
) {
    float rxw[16], ryw[16], rzw[16], tmp[16];
    rotation_plane(rxw, 0, 3, deg_xw);
    rotation_plane(ryw, 1, 3, deg_yw);
    rotation_plane(rzw, 2, 3, deg_zw);
    mat4_mul(tmp, ryw, rzw);
    mat4_mul(out, rxw, tmp);
}

}  // namespace

int OptiXWrapper::setProjectedMesh(
    const float* faces4d,
    int num_faces,
    int verts_per_face,
    const float* uvs_or_null,
    float eyeW, float screenW,
    float rotXW_deg, float rotYW_deg, float rotZW_deg,
    float center_x, float center_y, float center_z
) {
    if (num_faces <= 0) {
        OPTIX_LOG(ERROR)
            << "[OptiX] setProjectedMesh: num_faces must be > 0"
            << std::endl;
        return -1;
    }
    if (verts_per_face < 3) {
        OPTIX_LOG(ERROR)
            << "[OptiX] setProjectedMesh: verts_per_face must be >= 3"
            << std::endl;
        return -1;
    }

    Impl::TriangleMeshGPU mesh_entry;
    cudaError_t err;

    // Allocate and upload 4D face buffer
    size_t faces_4d_bytes =
        static_cast<size_t>(num_faces) * verts_per_face * 4 * sizeof(float);
    err = cudaMalloc(
        reinterpret_cast<void**>(&mesh_entry.projection4d.d_quads_4d),
        faces_4d_bytes
    );
    if (err != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiX] cudaMalloc failed for faces_4d: "
                  << cudaGetErrorString(err) << std::endl;
        return -1;
    }
    err = cudaMemcpy(
        reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d),
        faces4d, faces_4d_bytes, cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiX] cudaMemcpy failed for faces_4d: "
                  << cudaGetErrorString(err) << std::endl;
        cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d));
        return -1;
    }

    // Optional UV buffer
    if (uvs_or_null != nullptr) {
        size_t uv_bytes =
            static_cast<size_t>(num_faces) * verts_per_face * 2 * sizeof(float);
        err = cudaMalloc(
            reinterpret_cast<void**>(&mesh_entry.projection4d.d_uvs),
            uv_bytes
        );
        if (err != cudaSuccess) {
            OPTIX_LOG(ERROR) << "[OptiX] cudaMalloc failed for uvs: "
                      << cudaGetErrorString(err) << std::endl;
            cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d));
            return -1;
        }
        err = cudaMemcpy(
            reinterpret_cast<void*>(mesh_entry.projection4d.d_uvs),
            uvs_or_null, uv_bytes, cudaMemcpyHostToDevice
        );
        if (err != cudaSuccess) {
            OPTIX_LOG(ERROR) << "[OptiX] cudaMemcpy failed for uvs: "
                      << cudaGetErrorString(err) << std::endl;
            cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_uvs));
            cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d));
            return -1;
        }
    }

    // Output: V vertices per face, (V-2) triangles per face
    unsigned int num_vertices =
        static_cast<unsigned int>(num_faces) * verts_per_face;
    unsigned int num_triangles =
        static_cast<unsigned int>(num_faces) * (verts_per_face - 2);
    unsigned int vertex_stride = 8;
    size_t vertex_bytes =
        static_cast<size_t>(num_vertices) * vertex_stride * sizeof(float);
    size_t index_bytes =
        static_cast<size_t>(num_triangles) * 3 * sizeof(unsigned int);

    err = cudaMalloc(
        reinterpret_cast<void**>(&mesh_entry.d_vertices), vertex_bytes
    );
    if (err != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiX] cudaMalloc failed for d_vertices: "
                  << cudaGetErrorString(err) << std::endl;
        if (mesh_entry.projection4d.d_uvs)
            cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_uvs));
        cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d));
        return -1;
    }
    err = cudaMalloc(
        reinterpret_cast<void**>(&mesh_entry.d_indices), index_bytes
    );
    if (err != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiX] cudaMalloc failed for d_indices: "
                  << cudaGetErrorString(err) << std::endl;
        cudaFree(reinterpret_cast<void*>(mesh_entry.d_vertices));
        if (mesh_entry.projection4d.d_uvs)
            cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_uvs));
        cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d));
        return -1;
    }

    mesh_entry.projection4d.face_count =
        static_cast<unsigned int>(num_faces);
    mesh_entry.projection4d.verts_per_face = verts_per_face;
    Projection4DParams& params = mesh_entry.projection4d.params;
    compose_rotation_xw_yw_zw(
        params.rotation, rotXW_deg, rotYW_deg, rotZW_deg
    );
    params.eye_w = eyeW;
    params.screen_w = screenW;
    params.center_x = center_x;
    params.center_y = center_y;
    params.center_z = center_z;
    params.verts_per_face = verts_per_face;

    err = launchProject4DQuadsKernel(
        reinterpret_cast<const void*>(mesh_entry.projection4d.d_quads_4d),
        mesh_entry.projection4d.d_uvs
            ? reinterpret_cast<const void*>(mesh_entry.projection4d.d_uvs)
            : nullptr,
        num_faces,
        &params,
        reinterpret_cast<void*>(mesh_entry.d_vertices),
        reinterpret_cast<void*>(mesh_entry.d_indices),
        /*stream=*/0
    );
    if (err != cudaSuccess) {
        OPTIX_LOG(ERROR)
            << "[OptiX] project4d kernel launch failed: "
            << cudaGetErrorString(err) << std::endl;
        cudaFree(reinterpret_cast<void*>(mesh_entry.d_vertices));
        cudaFree(reinterpret_cast<void*>(mesh_entry.d_indices));
        cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d));
        if (mesh_entry.projection4d.d_uvs)
            cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_uvs));
        return -1;
    }
    bool sync_ok = true;
    if (cudaError_t syncErr = cudaDeviceSynchronize(); syncErr != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiX] cudaDeviceSynchronize failed after project4d kernel launch: "
                  << cudaGetErrorString(syncErr) << std::endl;
        noteCudaError(syncErr, "project4d kernel");  // latch if sticky, clear if not (#73)
        sync_ok = false;
    }

    mesh_entry.num_vertices = num_vertices;
    mesh_entry.num_triangles = num_triangles;
    mesh_entry.vertex_stride = vertex_stride;
    mesh_entry.gas_built = false;

    // Compute mesh AABB by reading back projected vertices. If the sync above already failed,
    // the device buffer's contents are not trustworthy.
    std::vector<float> projected(num_vertices * vertex_stride);
    bool memcpy_ok = sync_ok;
    if (sync_ok) {
        cudaError_t copyErr = cudaMemcpy(
            projected.data(),
            reinterpret_cast<void*>(mesh_entry.d_vertices),
            vertex_bytes, cudaMemcpyDeviceToHost
        );
        if (copyErr != cudaSuccess) {
            OPTIX_LOG(ERROR) << "[OptiX] readback cudaMemcpy failed after project4d kernel launch: "
                      << cudaGetErrorString(copyErr) << std::endl;
            memcpy_ok = false;
        }
    }
    if (impl->fail_next_projection_readback) {
        impl->fail_next_projection_readback = false;
        memcpy_ok = false;
    }
    if (!memcpy_ok) {
        // A mesh whose projected vertices can't be trusted is not registered: it would render
        // garbage and leave a stale AABB, and the caller couldn't tell (#41; it used to
        // soft-continue).
        OPTIX_LOG(ERROR) << "[OptiX] setProjectedMesh: projected vertices unavailable, mesh not registered"
                  << std::endl;
        cudaFree(reinterpret_cast<void*>(mesh_entry.d_vertices));
        cudaFree(reinterpret_cast<void*>(mesh_entry.d_indices));
        cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_quads_4d));
        if (mesh_entry.projection4d.d_uvs)
            cudaFree(reinterpret_cast<void*>(mesh_entry.projection4d.d_uvs));
        return -2;
    }
    vertexBounds(projected.data(), num_vertices, vertex_stride,
                 mesh_entry.aabb_min, mesh_entry.aabb_max);

    int mesh_index = static_cast<int>(impl->triangle_meshes.size());
    impl->triangle_meshes.push_back(mesh_entry);

    impl->scene.setTriangleMeshMeta(num_vertices, num_triangles);
    auto& mesh_params = impl->scene.getTriangleMeshMutable();
    mesh_params.d_vertices = mesh_entry.d_vertices;
    mesh_params.d_indices = mesh_entry.d_indices;
    mesh_params.vertex_stride = vertex_stride;

    return mesh_index;
}

void OptiXWrapper::simulateContextLostForTest(const std::string& reason) {
    latchContextLost(reason);
}

void OptiXWrapper::clearContextLostForTest() {
    std::lock_guard<std::mutex> lock(cuda_state::lostMutex());
    cuda_state::lostReason().clear();
}

void OptiXWrapper::failNextProjectionReadbackForTest() {
    impl->fail_next_projection_readback = true;
}

// Re-projects an already-uploaded 4D mesh in place.
// Return codes (the Scala side requires rc == 0):
//   0  success
//  -1  invalid argument / mesh not found / no 4D face data for this mesh
//  -2  device memory operation failed (alloc or copy)
//  -3  project4d projection kernel launch failed
int OptiXWrapper::updateMesh4DProjection(
    int mesh_index,
    float eyeW, float screenW,
    float rotXW_deg, float rotYW_deg, float rotZW_deg,
    float center_x, float center_y, float center_z
) {
    if (mesh_index < 0
        || static_cast<size_t>(mesh_index) >= impl->triangle_meshes.size()) {
        OPTIX_LOG(ERROR)
            << "[OptiX] updateMesh4DProjection: mesh_index "
            << mesh_index << " out of range (have "
            << impl->triangle_meshes.size() << " meshes)" << std::endl;
        return -1;
    }
    auto& mesh = impl->triangle_meshes[mesh_index];
    if (mesh.projection4d.face_count == 0) {
        OPTIX_LOG(ERROR)
            << "[OptiX] updateMesh4DProjection: mesh_index "
            << mesh_index
            << " was not uploaded via setTriangleMesh4DQuads" << std::endl;
        return -2;
    }

    // Refresh stored projection params, then re-launch the kernel against the
    // resident 4D buffer + projected output buffer (same allocations as Cut A).
    Projection4DParams& params = mesh.projection4d.params;
    compose_rotation_xw_yw_zw(
        params.rotation, rotXW_deg, rotYW_deg, rotZW_deg
    );
    params.eye_w = eyeW;
    params.screen_w = screenW;
    params.center_x = center_x;
    params.center_y = center_y;
    params.center_z = center_z;

    cudaError_t err = launchProject4DQuadsKernel(
        reinterpret_cast<const void*>(mesh.projection4d.d_quads_4d),
        mesh.projection4d.d_uvs
            ? reinterpret_cast<const void*>(mesh.projection4d.d_uvs)
            : nullptr,
        static_cast<int>(mesh.projection4d.face_count),
        &params,
        reinterpret_cast<void*>(mesh.d_vertices),
        reinterpret_cast<void*>(mesh.d_indices),
        /*stream=*/0
    );
    if (err != cudaSuccess) {
        OPTIX_LOG(ERROR)
            << "[OptiX] project4d kernel relaunch failed: "
            << cudaGetErrorString(err) << std::endl;
        return -3;
    }
    if (cudaError_t syncErr = cudaDeviceSynchronize(); syncErr != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiX] cudaDeviceSynchronize failed after project4d kernel relaunch: "
                  << cudaGetErrorString(syncErr) << std::endl;
        noteCudaError(syncErr, "project4d kernel relaunch");  // latch if sticky (#73)
    }
    mesh.aabb_stale = true;  // the vertices moved on the device (read back only for caustics)

    // GAS refit. Cut A flagged this mesh's GAS with ALLOW_UPDATE so we can
    // refit in place rather than rebuild.
    if (!mesh.gas_built || mesh.d_gas_output_buffer == 0) {
        // No GAS yet — fall back to full build (e.g. update called before
        // the first render).
        buildTriangleMeshGAS(static_cast<size_t>(mesh_index));
    } else {
        OptixBuildInput triangle_input = {};
        triangle_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        triangle_input.triangleArray.vertexBuffers = &mesh.d_vertices;
        triangle_input.triangleArray.numVertices = mesh.num_vertices;
        triangle_input.triangleArray.vertexFormat =
            OPTIX_VERTEX_FORMAT_FLOAT3;
        triangle_input.triangleArray.vertexStrideInBytes =
            mesh.vertex_stride * sizeof(float);
        triangle_input.triangleArray.indexBuffer = mesh.d_indices;
        triangle_input.triangleArray.numIndexTriplets = mesh.num_triangles;
        triangle_input.triangleArray.indexFormat =
            OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        triangle_input.triangleArray.indexStrideInBytes =
            3 * sizeof(unsigned int);
        // The flags of the original build (OptiXContext::buildTriangleGAS).
        uint32_t triangle_flags[1] = {OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL};
        triangle_input.triangleArray.flags = triangle_flags;
        triangle_input.triangleArray.numSbtRecords = 1;

        OptixAccelBuildOptions update_options = {};
        update_options.buildFlags =
            OPTIX_BUILD_FLAG_PREFER_FAST_TRACE
            | OPTIX_BUILD_FLAG_ALLOW_COMPACTION
            | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
        update_options.operation = OPTIX_BUILD_OPERATION_UPDATE;

        OptixAccelBufferSizes gas_sizes;
        OPTIX_CHECK(optixAccelComputeMemoryUsage(
            impl->optix_context.getContext(),
            &update_options, &triangle_input, 1, &gas_sizes
        ));
        CUdeviceptr d_temp = 0;
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&d_temp),
            gas_sizes.tempUpdateSizeInBytes
        ));
        // CR-5(d): free the build-temp even if optixAccelBuild throws; .release() on success.
        auto d_temp_guard = std::unique_ptr<void, decltype(&cudaFree)>(
            reinterpret_cast<void*>(d_temp), cudaFree);
        OPTIX_CHECK(optixAccelBuild(
            impl->optix_context.getContext(),
            0,
            &update_options, &triangle_input, 1,
            d_temp, gas_sizes.tempUpdateSizeInBytes,
            mesh.d_gas_output_buffer,
            gas_sizes.outputSizeInBytes,
            &mesh.gas_handle,
            nullptr, 0
        ));
        d_temp_guard.release();
        CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_temp)));
    }

    // The mesh's GAS handle is stable across UPDATE, so only the IAS's AABBs need recomputing.
    refitIAS();

    return 0;
}

void OptiXWrapper::refitIAS() {
    // The IAS already had ALLOW_UPDATE in its build flags (see buildIAS), and instance
    // handles do not change when a child GAS is refit -- only AABBs need to be recomputed.
    // Not while ias_dirty: instances changed since the build, so a refit's instance count
    // would not match the built one; the next render() rebuilds it anyway.
    if (impl->use_ias && !impl->ias_dirty && impl->ias_handle && impl->d_ias_output_buffer
        && impl->d_instances_buffer) {
        OptixBuildInput ias_input = {};
        ias_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        ias_input.instanceArray.instances = impl->d_instances_buffer;
        // Count active instances — must match the count used at build time.
        unsigned int active_count = 0;
        for (const auto& inst : impl->instances) {
            if (inst.active) ++active_count;
        }
        ias_input.instanceArray.numInstances = active_count;

        OptixAccelBuildOptions ias_update_opts = {};
        ias_update_opts.buildFlags =
            OPTIX_BUILD_FLAG_ALLOW_UPDATE
            | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        ias_update_opts.operation = OPTIX_BUILD_OPERATION_UPDATE;

        OptixAccelBufferSizes ias_sizes;
        OPTIX_CHECK(optixAccelComputeMemoryUsage(
            impl->optix_context.getContext(),
            &ias_update_opts, &ias_input, 1, &ias_sizes
        ));
        CUdeviceptr d_ias_temp = 0;
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&d_ias_temp),
            ias_sizes.tempUpdateSizeInBytes
        ));
        // CR-5(d): free the build-temp even if optixAccelBuild throws; .release() on success.
        auto d_ias_temp_guard = std::unique_ptr<void, decltype(&cudaFree)>(
            reinterpret_cast<void*>(d_ias_temp), cudaFree);
        OPTIX_CHECK(optixAccelBuild(
            impl->optix_context.getContext(),
            0,
            &ias_update_opts, &ias_input, 1,
            d_ias_temp, ias_sizes.tempUpdateSizeInBytes,
            impl->d_ias_output_buffer,
            ias_sizes.outputSizeInBytes,
            &impl->ias_handle,
            nullptr, 0
        ));
        d_ias_temp_guard.release();
        CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_ias_temp)));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

namespace {
OptixAabb cylinderAabb(const float* p0, const float* p1, float radius) {
    OptixAabb aabb;
    aabb.minX = fminf(p0[0], p1[0]) - radius;
    aabb.minY = fminf(p0[1], p1[1]) - radius;
    aabb.minZ = fminf(p0[2], p1[2]) - radius;
    aabb.maxX = fmaxf(p0[0], p1[0]) + radius;
    aabb.maxY = fmaxf(p0[1], p1[1]) + radius;
    aabb.maxZ = fmaxf(p0[2], p1[2]) + radius;
    return aabb;
}

bool finite3(const float* v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}
}  // namespace

int OptiXWrapper::updateCylinderInstances(
    const int* instance_ids,
    const float* p0,
    const float* p1,
    const float* radii,
    int count
) {
    if (count < 0) return -1;
    if (count == 0) return 0;

    // Validate everything first, so an invalid entry leaves the scene untouched.
    for (int i = 0; i < count; ++i) {
        const int id = instance_ids[i];
        if (id < 0 || static_cast<size_t>(id) >= impl->instances.size()
            || impl->instances[id].geometry_type != GEOMETRY_TYPE_CYLINDER
            || !finite3(p0 + 3 * i) || !finite3(p1 + 3 * i)
            || !std::isfinite(radii[i]) || radii[i] <= 0.0f) {
            OPTIX_LOG(ERROR) << "[OptiX][Cylinder] updateCylinderInstances: invalid entry " << i
                             << " (instance id " << id << ")" << std::endl;
            return -1;
        }
    }

    // One single-AABB custom-primitive build input, re-pointed at each cylinder's AABB buffer.
    CUdeviceptr aabb_buffer = 0;
    uint32_t input_flags[1] = {OPTIX_GEOMETRY_FLAG_NONE};
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    input.customPrimitiveArray.aabbBuffers = &aabb_buffer;
    input.customPrimitiveArray.numPrimitives = 1;
    input.customPrimitiveArray.flags = input_flags;
    input.customPrimitiveArray.numSbtRecords = 1;

    // Same flags the cylinder GASes are built with in addCylinderInstance.
    OptixAccelBuildOptions update_options = {};
    update_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    update_options.operation = OPTIX_BUILD_OPERATION_UPDATE;

    OptixAccelBufferSizes sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        impl->optix_context.getContext(), &update_options, &input, 1, &sizes));
    CUdeviceptr d_temp = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_temp), sizes.tempUpdateSizeInBytes));
    auto d_temp_guard = std::unique_ptr<void, decltype(&cudaFree)>(
        reinterpret_cast<void*>(d_temp), cudaFree);

    // The copies are asynchronous on the builds' stream: a synchronous cudaMemcpy waited for the
    // previous cylinder's refit to finish on the GPU, so 27,648 cylinders (menger's level-2
    // tesseract sponge with edge tubes) refit strictly one after another, 0.5 s per frame
    // (menger#129). From pageable memory the copy is staged before cudaMemcpyAsync returns, and
    // stream order keeps each refit after its copy and the shared temp buffer free between
    // builds; one synchronization after the loop, before the temp buffer goes.
    for (int i = 0; i < count; ++i) {
        auto& inst = impl->instances[instance_ids[i]];
        const auto cyl = static_cast<size_t>(inst.geometry_data_index);
        CylinderData& data = impl->cylinder_data[cyl];
        std::memcpy(data.p0, p0 + 3 * i, 3 * sizeof(float));
        std::memcpy(data.p1, p1 + 3 * i, 3 * sizeof(float));
        data.radius = radii[i];

        auto& gas = impl->cylinder_gas_buffers[cyl];
        const OptixAabb aabb = cylinderAabb(p0 + 3 * i, p1 + 3 * i, radii[i]);
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(gas.aabb_buffer), &aabb,
                                   sizeof(OptixAabb), cudaMemcpyHostToDevice, 0));
        aabb_buffer = gas.aabb_buffer;
        OPTIX_CHECK(optixAccelBuild(
            impl->optix_context.getContext(), 0, &update_options, &input, 1,
            d_temp, sizes.tempUpdateSizeInBytes,
            gas.gas_buffer, sizes.outputSizeInBytes,
            &gas.handle, nullptr, 0
        ));
        inst.gas_handle = gas.handle;  // stable across UPDATE; kept in sync regardless
    }
    CUDA_CHECK(cudaStreamSynchronize(0));

    // render() only re-uploads cylinder data when the count changes, so push it here.
    if (impl->d_cylinder_data && impl->last_cylinder_count == impl->cylinder_data.size()) {
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(impl->d_cylinder_data),
                              impl->cylinder_data.data(),
                              impl->cylinder_data.size() * sizeof(CylinderData),
                              cudaMemcpyHostToDevice));
    }

    refitIAS();
    return 0;
}

int OptiXWrapper::updateCpuTriangleMesh(
    int mesh_index,
    const float* vertices,
    unsigned int num_vertices,
    const unsigned int* indices,
    unsigned int num_triangles,
    unsigned int vertex_stride
) {
    if (mesh_index < 0
        || static_cast<size_t>(mesh_index) >= impl->triangle_meshes.size()) {
        OPTIX_LOG(ERROR)
            << "[OptiX] updateCpuTriangleMesh: mesh_index "
            << mesh_index << " out of range (have "
            << impl->triangle_meshes.size() << " meshes)" << std::endl;
        return -1;
    }
    auto& mesh = impl->triangle_meshes[mesh_index];
    if (mesh.projection4d.face_count > 0) {
        OPTIX_LOG(ERROR)
            << "[OptiX] updateCpuTriangleMesh: mesh_index "
            << mesh_index
            << " is a GPU-projected 4D mesh; use updateMesh4DProjection instead"
            << std::endl;
        return -1;
    }

    // The mesh's buffers and GAS are in use (the IAS materials and the instances point at them)
    // until the new ones exist: upload the replacements, build the new GAS from the new buffers,
    // and only then swap all three and free the old ones (optix-jni#87). A failure before the
    // swap leaves the slot exactly as it was; the guards free the new buffers on the way out.
    DeviceBuffer new_vertices = uploadToDevice(
        vertices, num_vertices * vertex_stride * sizeof(float));
    DeviceBuffer new_indices = uploadToDevice(
        indices, num_triangles * 3 * sizeof(unsigned int));
    DeviceBuffer new_gas(nullptr, cudaFree);
    OptixTraversableHandle new_gas_handle = 0;
    if (num_triangles > 0) {  // no triangles: no GAS, handle 0 (as buildTriangleMeshGAS does)
        const OptiXContext::GASBuildResult built = buildMeshGAS(
            impl->optix_context,
            devicePointer(new_vertices), num_vertices,
            devicePointer(new_indices), num_triangles,
            vertex_stride, false);
        new_gas.reset(reinterpret_cast<void*>(built.gas_buffer));
        new_gas_handle = built.handle;
    }

    replaceDevice(mesh.d_vertices, new_vertices);
    replaceDevice(mesh.d_indices, new_indices);
    replaceDevice(mesh.d_gas_output_buffer, new_gas);
    mesh.gas_handle = new_gas_handle;
    mesh.num_vertices = num_vertices;
    mesh.num_triangles = num_triangles;
    mesh.vertex_stride = vertex_stride;
    mesh.gas_built = num_triangles > 0;
    mesh.has_vertex_alpha_below_one =
        OcclusionRays::hasVertexAlphaBelowOne(vertices, num_vertices, vertex_stride);
    vertexBounds(vertices, num_vertices, vertex_stride, mesh.aabb_min, mesh.aabb_max);
    mesh.aabb_stale = false;

    // Update the scene parameters so the IAS material pointer stays valid.
    impl->scene.getTriangleMeshMutable().d_vertices = mesh.d_vertices;
    impl->scene.getTriangleMeshMutable().d_indices  = mesh.d_indices;
    impl->scene.getTriangleMeshMutable().vertex_stride = vertex_stride;

    // The IAS must be rebuilt on the next render() (new buffers, new GAS handle).
    impl->ias_dirty = true;

    // Re-link the instance's gas_handle to the freshly built GAS.
    for (auto& inst : impl->instances) {
        if (inst.active
            && inst.geometry_type == GEOMETRY_TYPE_TRIANGLE
            && static_cast<int>(inst.mesh_index) == mesh_index) {
            inst.gas_handle = mesh.gas_handle;
        }
    }

    return 0;
}

int OptiXWrapper::updateCpuTriangleMeshAttributes(
    int mesh_index,
    const float* vertices,
    unsigned int first_vertex,
    unsigned int vertex_count,
    unsigned int vertex_stride
) {
    if (mesh_index < 0
        || static_cast<size_t>(mesh_index) >= impl->triangle_meshes.size()) {
        OPTIX_LOG(ERROR)
            << "[OptiX] updateCpuTriangleMeshAttributes: mesh_index "
            << mesh_index << " out of range (have "
            << impl->triangle_meshes.size() << " meshes)" << std::endl;
        return -1;
    }
    auto& mesh = impl->triangle_meshes[mesh_index];
    if (mesh.projection4d.face_count > 0) {
        OPTIX_LOG(ERROR)
            << "[OptiX] updateCpuTriangleMeshAttributes: mesh_index "
            << mesh_index
            << " is a GPU-projected 4D mesh; use updateMesh4DProjection instead"
            << std::endl;
        return -1;
    }
    const uint64_t end_vertex = static_cast<uint64_t>(first_vertex) + vertex_count;
    if (vertex_stride != mesh.vertex_stride || vertex_count == 0
        || end_vertex > mesh.num_vertices) {
        OPTIX_LOG(ERROR)
            << "[OptiX] updateCpuTriangleMeshAttributes: mesh_index " << mesh_index
            << " holds " << mesh.num_vertices << " vertices of stride " << mesh.vertex_stride
            << ", got the range [" << first_vertex << ", " << end_vertex << ") of stride "
            << vertex_stride << std::endl;
        return -2;
    }

    // Nothing else holds a copy of the vertex data: the SBT hit-group record and the IAS
    // instance materials hold d_vertices as a pointer, and the GAS was built from the positions,
    // which the caller keeps. Copying into the existing buffer therefore leaves the pointers, the
    // GAS handle, the IAS and the bounds valid, and allocates nothing. The synchronous copy on the
    // default stream waits for the launches of an earlier render().
    float* const buffer = reinterpret_cast<float*>(mesh.d_vertices);
    float* const destination = buffer + static_cast<size_t>(first_vertex) * vertex_stride;
    CUDA_CHECK(cudaMemcpy(destination, vertices,
                          static_cast<size_t>(vertex_count) * vertex_stride * sizeof(float),
                          cudaMemcpyHostToDevice));
    mesh.has_vertex_alpha_below_one = mesh.has_vertex_alpha_below_one
        || OcclusionRays::hasVertexAlphaBelowOne(vertices, vertex_count, vertex_stride);
    return 0;
}

void OptiXWrapper::setTriangleMeshColor(float r, float g, float b, float a) {
    impl->scene.setTriangleMeshColor(r, g, b, a);
}

void OptiXWrapper::setTriangleMeshIOR(float ior) {
    impl->scene.setTriangleMeshIOR(ior);
}

void OptiXWrapper::clearTriangleMesh() {
    // Free GPU buffers for all mesh entries
    for (auto& mesh : impl->triangle_meshes) {
        if (mesh.d_vertices) {
            cudaFree(
                reinterpret_cast<void*>(mesh.d_vertices)
            );
        }
        if (mesh.d_indices) {
            cudaFree(
                reinterpret_cast<void*>(mesh.d_indices)
            );
        }
        if (mesh.d_gas_output_buffer) {
            cudaFree(
                reinterpret_cast<void*>(
                    mesh.d_gas_output_buffer
                )
            );
        }
        // 4D-projection buffers (Sprint 18.3): kept resident for the mesh
        // lifetime to support Cut F's updateMesh4DProjection.
        if (mesh.projection4d.d_quads_4d) {
            cudaFree(
                reinterpret_cast<void*>(mesh.projection4d.d_quads_4d)
            );
        }
        if (mesh.projection4d.d_uvs) {
            cudaFree(
                reinterpret_cast<void*>(mesh.projection4d.d_uvs)
            );
        }
    }
    impl->triangle_meshes.clear();

    impl->scene.clearTriangleMesh();
}

bool OptiXWrapper::hasTriangleMesh() const {
    return impl->scene.hasTriangleMesh();
}

void OptiXWrapper::buildGeometryAccelerationStructure() {
    const auto& sphere = impl->scene.getSphere();

    // Create AABB (Axis-Aligned Bounding Box) for custom sphere primitive
    OptixAabb aabb;
    aabb.minX = sphere.center[0] - sphere.radius;
    aabb.minY = sphere.center[1] - sphere.radius;
    aabb.minZ = sphere.center[2] - sphere.radius;
    aabb.maxX = sphere.center[0] + sphere.radius;
    aabb.maxY = sphere.center[1] + sphere.radius;
    aabb.maxZ = sphere.center[2] + sphere.radius;

    // Configure acceleration structure build
    // PREFER_FAST_TRACE: Optimizes BVH for ray traversal speed (better for interactive rendering)
    // ALLOW_COMPACTION: Enables memory compaction for smaller footprint
    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    // Use OptiXContext to build GAS
    OptiXContext::GASBuildResult result = impl->optix_context.buildCustomPrimitiveGAS(
        aabb,
        accel_options
    );

    impl->buffer_manager.ensureGASBuffer(result);
    impl->gas_handle = result.handle;
}

void OptiXWrapper::buildTriangleMeshGAS(size_t mesh_index) {
    if (mesh_index >= impl->triangle_meshes.size()) {
        OPTIX_LOG(ERROR)
            << "[OptiX] buildTriangleMeshGAS: invalid index "
            << mesh_index << " (have "
            << impl->triangle_meshes.size() << " meshes)"
            << std::endl;
        return;
    }

    auto& mesh = impl->triangle_meshes[mesh_index];

    if (mesh.num_triangles == 0) {
        DeviceBuffer none(nullptr, cudaFree);
        replaceDevice(mesh.d_gas_output_buffer, none);  // frees the old GAS
        mesh.gas_handle = 0;
        mesh.gas_built = false;
        return;
    }

    // Build the new GAS first: the old one stays valid until the new one exists, so a failing
    // build leaves the slot as it was (optix-jni#87).
    const OptiXContext::GASBuildResult built = buildMeshGAS(
        impl->optix_context,
        mesh.d_vertices, mesh.num_vertices,
        mesh.d_indices, mesh.num_triangles,
        mesh.vertex_stride, mesh.projection4d.face_count > 0);

    DeviceBuffer new_gas(reinterpret_cast<void*>(built.gas_buffer), cudaFree);
    replaceDevice(mesh.d_gas_output_buffer, new_gas);
    mesh.gas_handle = built.handle;
    mesh.gas_built = true;
}

void OptiXWrapper::buildIAS() {
    // Skip if no instances
    if (impl->instances.empty()) {
        impl->use_ias = false;
        return;
    }

    // Nested instances: bring their sub-IASes in line with the ids assigned below.
    refreshNestedInstances();

    // Build OptixInstance and InstanceMaterial arrays from active instances
    std::vector<OptixInstance> optix_instances;
    std::vector<InstanceMaterial> materials;

    for (size_t i = 0; i < impl->instances.size(); ++i) {
        const auto& inst = impl->instances[i];
        if (!inst.active) continue;

        OptixInstance oi = {};

        // Copy 4x3 row-major transform
        std::memcpy(oi.transform, inst.transform, 12 * sizeof(float));

        // Instance ID = index into materials array
        oi.instanceId = static_cast<unsigned int>(optix_instances.size());

        // SBT offset: 2 ray types (primary + shadow) per geometry type
        oi.sbtOffset = inst.geometry_type * SBTConstants::STRIDE_RAY_TYPES;

        // Every ray is traced with mask 255, so mask 0 hides the instance from all of them:
        // camera, shadow and photon rays. A hidden instance keeps its slot in the IAS, unlike
        // removeInstance, so the instance ids buildIAS assigns (which recursive-IAS sponges
        // predict when they are added) do not shift.
        oi.visibilityMask = inst.visible ? VISIBILITY_MASK_ALL : VISIBILITY_MASK_NONE;
        oi.flags = OPTIX_INSTANCE_FLAG_NONE;
        oi.traversableHandle = inst.gas_handle;

        optix_instances.push_back(oi);

        // Build material entry with PBR properties
        InstanceMaterial mat = {};
        std::memcpy(mat.color, inst.color, 4 * sizeof(float));
        mat.ior = inst.ior;
        mat.roughness = inst.roughness;
        mat.metallic = inst.metallic;
        mat.specular = inst.specular;
        mat.emission = inst.emission;
        mat.geometry_type = inst.geometry_type;
        mat.geometry_data_index = inst.geometry_data_index;
        mat.film_thickness = inst.film_thickness;
        mat.cauchy_a = inst.cauchy_a;
        mat.cauchy_b = inst.cauchy_b;
        mat.procedural_type = inst.procedural_type;
        mat.procedural_scale = inst.procedural_scale;
        mat.normal_texture_index = inst.normal_texture_index;
        mat.roughness_texture_index = inst.roughness_texture_index;
        mat.image_texture_index = inst.image_texture_index;
        mat.metallic_texture_index = inst.metallic_texture_index;
        mat.ao_texture_index = inst.ao_texture_index;
        mat.height_texture_index = inst.height_texture_index;
        mat.coverage = inst.coverage;
        std::memcpy(mat.object_frame, inst.object_frame, 12 * sizeof(float));
        mat.has_object_frame = inst.has_object_frame ? 1 : 0;
        // Per-mesh triangle buffer pointers for IAS mode
        if (inst.geometry_type == GEOMETRY_TYPE_TRIANGLE
            && inst.mesh_index < impl->triangle_meshes.size()) {
            const auto& mesh =
                impl->triangle_meshes[inst.mesh_index];
            mat.vertices =
                reinterpret_cast<float*>(mesh.d_vertices);
            mat.indices =
                reinterpret_cast<unsigned int*>(
                    mesh.d_indices);
            mat.vertex_stride = mesh.vertex_stride;
        } else {
            mat.vertices = nullptr;
            mat.indices = nullptr;
            mat.vertex_stride = 0;
        }
        materials.push_back(mat);
    }

    if (optix_instances.empty()) {
        impl->use_ias = false;
        releaseIASBuffers(impl->retired_sub_ias);  // nothing traverses the old IAS any more
        return;
    }

    // One extra material slot per leaf mesh a nested instance has besides its own: the instance
    // material, with that mesh's buffers. The leaf instances of the nested IAS carry these ids.
    for (const auto& nested : impl->nested_instances) {
        if (!impl->instances[nested.instance_index].active) continue;
        for (int mesh : nested.aux_meshes) {
            InstanceMaterial slot = materials[nested.root_id];
            const auto& leaf = impl->triangle_meshes[static_cast<size_t>(mesh)];
            slot.vertices = reinterpret_cast<float*>(leaf.d_vertices);
            slot.indices = reinterpret_cast<unsigned int*>(leaf.d_indices);
            slot.vertex_stride = leaf.vertex_stride;
            materials.push_back(slot);
        }
    }

    // optix-jni#66: the same instances, only transforms/visibility or material fields changed --
    // copy the arrays into the existing buffers and refit, instead of freeing, reallocating and
    // rebuilding everything. Handles and buffer addresses stay as they are.
    if (!impl->ias_dirty && impl->ias_handle && impl->d_ias_output_buffer
        && impl->d_instances_buffer && impl->d_instance_materials
        && optix_instances.size() == impl->ias_built_count) {
        if (impl->ias_materials_dirty) {
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(impl->d_instance_materials),
                materials.data(), materials.size() * sizeof(InstanceMaterial),
                cudaMemcpyHostToDevice));
        }
        if (impl->ias_instances_dirty) {
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(impl->d_instances_buffer),
                optix_instances.data(), optix_instances.size() * sizeof(OptixInstance),
                cudaMemcpyHostToDevice));
            // ponytail: a refit only, never a rebuild, however far instances move; trace speed
            // drifts after many large moves -- rebuild every N refits if that ever shows.
            refitIAS();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        impl->ias_instances_dirty = false;
        impl->ias_materials_dirty = false;
        ++impl->ias_in_place_updates;
        return;
    }

    // Full rebuild. The live IAS stays in use until its replacement exists (a render that fails
    // here is retried on the next one, and nothing may have freed what the old IAS points at):
    // everything new is built into guarded locals and swapped in only after optixAccelBuild
    // succeeded and the device is synchronized (optix-jni#81). A throw leaves the live IAS as it was.
    DeviceBuffer new_instances = uploadToDevice(
        optix_instances.data(), optix_instances.size() * sizeof(OptixInstance));
    DeviceBuffer new_materials = uploadToDevice(
        materials.data(), materials.size() * sizeof(InstanceMaterial));

    // Task 1.1c: pack per-instance custom-geometry blobs (uniform stride = the
    // largest blob) and upload for the registrants' intersection shaders. Indexed
    // by ObjectInstance.geometry_data_index (== position in custom_geometry_blobs).
    size_t new_custom_stride = 0;
    DeviceBuffer new_custom_data(nullptr, cudaFree);
    if (!impl->custom_geometry_blobs.empty()) {
        for (const auto& blob : impl->custom_geometry_blobs) {
            new_custom_stride = std::max(new_custom_stride, blob.size());
        }
        const size_t n = impl->custom_geometry_blobs.size();
        std::vector<char> packed(n * new_custom_stride, 0);
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(packed.data() + i * new_custom_stride,
                        impl->custom_geometry_blobs[i].data(),
                        impl->custom_geometry_blobs[i].size());
        }
        new_custom_data = uploadToDevice(packed.data(), packed.size());
    }

    // Build IAS input
    OptixBuildInput ias_input = {};
    ias_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    ias_input.instanceArray.instances = reinterpret_cast<CUdeviceptr>(new_instances.get());
    ias_input.instanceArray.numInstances = static_cast<unsigned int>(optix_instances.size());

    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    // Query memory requirements
    OptixAccelBufferSizes ias_buffer_sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        impl->optix_context.getContext(),
        &accel_options,
        &ias_input,
        1,
        &ias_buffer_sizes
    ));

    // Allocate temp and output buffers
    DeviceBuffer d_temp = allocateDevice(ias_buffer_sizes.tempSizeInBytes);
    DeviceBuffer new_output = allocateDevice(ias_buffer_sizes.outputSizeInBytes);

    // Build IAS
    OptixTraversableHandle new_handle = 0;
    OPTIX_CHECK(optixAccelBuild(
        impl->optix_context.getContext(),
        0,  // CUDA stream
        &accel_options,
        &ias_input,
        1,
        reinterpret_cast<CUdeviceptr>(d_temp.get()),
        ias_buffer_sizes.tempSizeInBytes,
        reinterpret_cast<CUdeviceptr>(new_output.get()),
        ias_buffer_sizes.outputSizeInBytes,
        &new_handle,
        nullptr,
        0
    ));

    // Free temp buffer
    CUDA_CHECK(cudaFree(d_temp.release()));

    // Synchronize to ensure IAS build is complete before rendering
    CUDA_CHECK(cudaDeviceSynchronize());

    // The build is complete: swap everything in together, then free what the old IAS held.
    replaceDevice(impl->d_ias_output_buffer, new_output);
    replaceDevice(impl->d_instances_buffer, new_instances);
    replaceDevice(impl->d_instance_materials, new_materials);
    replaceDevice(impl->d_custom_geometry_data, new_custom_data);
    impl->custom_geometry_stride = new_custom_stride;
    impl->ias_handle = new_handle;
    releaseIASBuffers(impl->retired_sub_ias);  // the new IAS no longer points at them

    impl->use_ias = true;
    impl->ias_dirty = false;
    impl->ias_instances_dirty = false;
    impl->ias_materials_dirty = false;
    impl->ias_built_count = static_cast<unsigned int>(optix_instances.size());
    ++impl->ias_full_builds;
}

void OptiXWrapper::buildPipeline() {
    // In IAS mode, skip single-object GAS building - instances have their own GAS handles
    // SBT still needs scene data for default values (used when building unified SBT)
    if (!impl->use_ias) {
        // Single-object mode: build GAS for whichever geometry type is active
        if (impl->scene.hasTriangleMesh()
            && !impl->triangle_meshes.empty()) {
            size_t idx =
                impl->triangle_meshes.size() - 1;
            buildTriangleMeshGAS(idx);
            impl->gas_handle =
                impl->triangle_meshes[idx].gas_handle;
        } else {
            buildGeometryAccelerationStructure();
        }
    } else {
        // For IAS mode, we use the IAS handle (set later in render())
        impl->gas_handle = 0;  // Not used in IAS mode
    }
    impl->pipeline_manager.setSerEnabled(impl->ser_supported &&
        std::getenv("MENGER_OPTIX_SER") != nullptr);
    impl->pipeline_manager.buildPipeline(impl->scene, impl->gas_handle);
}

void OptiXWrapper::render(int width, int height, unsigned char* output, RayStats* stats) {
    if (!impl->initialized) {
        throw std::runtime_error("[OptiX] render() called before initialize()");
    }
    // A sticky CUDA error earlier in this process: launching again would only fail again, or
    // render garbage (optix-jni#73).
    throwIfContextLost();

    try {
        // Build pipeline on first render or when geometry changes (expensive)
        if (!impl->pipeline_built || impl->scene.isGeometryDirty()) {
            buildPipeline();
            impl->pipeline_built = true;
            impl->scene.clearDirtyFlags();  // Clear all flags after full rebuild
        }
        // Camera-only change: lightweight SBT update (no pipeline rebuild)
        else if (impl->scene.isCameraDirty()) {
            impl->pipeline_manager.updateCameraInSBT(impl->scene);
            impl->scene.clearCameraDirty();
        }

        // Rebuild the IAS, or update it in place when only instance fields changed (#66)
        if (impl->use_ias
            && (impl->ias_dirty || impl->ias_instances_dirty || impl->ias_materials_dirty)) {
            buildIAS();
        }

        // Ensure buffers are allocated
        impl->buffer_manager.ensureImageBuffer(width, height);
        if (impl->denoising_enabled) {
            impl->buffer_manager.ensureDenoiseBuffers(width, height);
        }
        impl->buffer_manager.ensureParamsBuffer();
        impl->buffer_manager.ensureStatsBuffer();

        // Allocate caustics buffers if enabled
        if (impl->config.getCausticsEnabled()) {
            impl->buffer_manager.ensureCausticsBuffers(width, height);
        }

        // Zero out stats buffer before render
        impl->buffer_manager.zeroStatsBuffer();

        // Zero out caustics buffers if enabled
        if (impl->config.getCausticsEnabled()) {
            impl->buffer_manager.zeroCausticsBuffers();
        }

        // Set up launch parameters
        BaseParams params = {};
        params.image = reinterpret_cast<unsigned char*>(impl->buffer_manager.getImageBuffer());
        params.linear_color = nullptr;
        params.denoise_albedo = nullptr;
        params.denoise_normal = nullptr;
        params.write_denoise_guides = false;
        params.image_width = width;
        params.image_height = height;

        if (impl->denoising_enabled && impl->denoiser_manager == nullptr) {
            try {
                impl->denoiser_manager = std::make_unique<DenoiserManager>(
                    impl->optix_context.getContext(),
                    true,
                    true
                );
            } catch (const std::exception& guided_error) {
                OPTIX_LOG(ERROR) << "[OptiX] Guided denoiser unavailable: "
                          << guided_error.what() << std::endl;
                try {
                    impl->denoiser_manager = std::make_unique<DenoiserManager>(
                        impl->optix_context.getContext(),
                        false,
                        false
                    );
                } catch (const std::exception& color_error) {
                    OPTIX_LOG(ERROR) << "[OptiX] Color-only denoiser unavailable: "
                              << color_error.what() << std::endl;
                }
            }
        }

        const bool denoise_this_render =
            impl->denoising_enabled && impl->denoiser_manager != nullptr;
        const bool write_denoise_guides = denoise_this_render &&
            impl->denoiser_manager->usesAlbedoGuide() &&
            impl->denoiser_manager->usesNormalGuide();

        if (denoise_this_render) {
            params.linear_color = reinterpret_cast<float4*>(
                impl->buffer_manager.getLinearColorBuffer());
            params.denoise_albedo = write_denoise_guides
                ? reinterpret_cast<float4*>(impl->buffer_manager.getDenoiseAlbedoBuffer())
                : nullptr;
            params.denoise_normal = write_denoise_guides
                ? reinterpret_cast<float4*>(impl->buffer_manager.getDenoiseNormalBuffer())
                : nullptr;
        }

        // Use IAS handle in multi-object mode, GAS handle in single-object mode
        if (impl->use_ias) {
            if (impl->ias_handle == 0) {
                throw std::runtime_error("[OptiX] IAS handle is null but use_ias is true");
            }
            if (!impl->d_instance_materials) {
                throw std::runtime_error("[OptiX] Instance materials not uploaded to GPU");
            }

            params.handle = impl->ias_handle;
            params.use_ias = true;
            params.sbt_base_offset = 0;  // IAS instances carry their own sbtOffset
            params.instance_materials = reinterpret_cast<InstanceMaterial*>(impl->d_instance_materials);
            params.num_instances = getInstanceCount();
            params.custom_geometry_data = reinterpret_cast<const void*>(impl->d_custom_geometry_data);  // Task 1.1c
            params.custom_geometry_stride = static_cast<unsigned int>(impl->custom_geometry_stride);

            // Upload texture objects array for IAS mode
            if (!impl->textures.empty()) {
                // Build array of texture objects
                std::vector<cudaTextureObject_t> tex_objs;
                tex_objs.reserve(impl->textures.size());
                for (const auto& tex : impl->textures) {
                    tex_objs.push_back(tex.texture_obj);
                }

                // Reallocate GPU buffer only when count changes
                size_t tex_count = tex_objs.size();
                if (tex_count != impl->last_texture_count) {
                    if (impl->d_texture_objects) {
                        cudaFree(reinterpret_cast<void*>(impl->d_texture_objects));
                        impl->d_texture_objects = 0;
                    }
                    size_t tex_size = tex_count * sizeof(cudaTextureObject_t);
                    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl->d_texture_objects), tex_size));
                    CUDA_CHECK(cudaMemcpy(
                        reinterpret_cast<void*>(impl->d_texture_objects),
                        tex_objs.data(),
                        tex_size,
                        cudaMemcpyHostToDevice
                    ));
                    impl->last_texture_count = tex_count;
                }

                params.textures = reinterpret_cast<cudaTextureObject_t*>(impl->d_texture_objects);
                params.num_textures = static_cast<unsigned int>(tex_objs.size());
            } else {
                params.textures = nullptr;
                params.num_textures = 0;
            }

            // Upload cylinder data if any cylinders exist
            if (!impl->cylinder_data.empty()) {
                // Reallocate GPU buffer only when count changes
                size_t cyl_count = impl->cylinder_data.size();
                if (cyl_count != impl->last_cylinder_count) {
                    if (impl->d_cylinder_data) {
                        cudaFree(reinterpret_cast<void*>(impl->d_cylinder_data));
                        impl->d_cylinder_data = 0;
                    }
                    size_t cyl_size = cyl_count * sizeof(CylinderData);
                    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl->d_cylinder_data), cyl_size));
                    CUDA_CHECK(cudaMemcpy(
                        reinterpret_cast<void*>(impl->d_cylinder_data),
                        impl->cylinder_data.data(),
                        cyl_size,
                        cudaMemcpyHostToDevice
                    ));
                    impl->last_cylinder_count = cyl_count;
                }

                params.cylinder_data = reinterpret_cast<CylinderData*>(impl->d_cylinder_data);
                params.num_cylinders = static_cast<unsigned int>(impl->cylinder_data.size());
            } else {
                params.cylinder_data = nullptr;
                params.num_cylinders = 0;
            }

            // Upload cone data if any cones exist
            if (!impl->cone_data.empty()) {
                size_t cone_count = impl->cone_data.size();
                if (cone_count != impl->last_cone_count) {
                    if (impl->d_cone_data) {
                        cudaFree(reinterpret_cast<void*>(impl->d_cone_data));
                        impl->d_cone_data = 0;
                    }
                    size_t cone_size = cone_count * sizeof(ConeData);
                    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl->d_cone_data), cone_size));
                    CUDA_CHECK(cudaMemcpy(
                        reinterpret_cast<void*>(impl->d_cone_data),
                        impl->cone_data.data(),
                        cone_size,
                        cudaMemcpyHostToDevice
                    ));
                    impl->last_cone_count = cone_count;
                }

                params.cone_data = reinterpret_cast<ConeData*>(impl->d_cone_data);
                params.num_cones = static_cast<unsigned int>(impl->cone_data.size());
            } else {
                params.cone_data = nullptr;
                params.num_cones = 0;
            }

            // Upload plane data if any planes exist
            if (!impl->plane_data.empty()) {
                size_t plane_count = impl->plane_data.size();
                if (plane_count != impl->last_plane_count) {
                    if (impl->d_plane_data) {
                        cudaFree(reinterpret_cast<void*>(impl->d_plane_data));
                        impl->d_plane_data = 0;
                    }
                    size_t plane_size = plane_count * sizeof(PlaneData);
                    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl->d_plane_data), plane_size));
                    CUDA_CHECK(cudaMemcpy(
                        reinterpret_cast<void*>(impl->d_plane_data),
                        impl->plane_data.data(),
                        plane_size,
                        cudaMemcpyHostToDevice
                    ));
                    impl->last_plane_count = plane_count;
                }

                params.plane_data = reinterpret_cast<PlaneData*>(impl->d_plane_data);
                params.num_plane_data = static_cast<unsigned int>(impl->plane_data.size());
            } else {
                params.plane_data = nullptr;
                params.num_plane_data = 0;
            }

            // Upload curve data if any curves exist
            if (!impl->curve_data.empty()) {
                size_t curve_count = impl->curve_data.size();
                if (curve_count != impl->last_curve_count) {
                    if (impl->d_curve_data) {
                        cudaFree(reinterpret_cast<void*>(impl->d_curve_data));
                        impl->d_curve_data = 0;
                    }
                    size_t curve_size = curve_count * sizeof(CurveData);
                    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl->d_curve_data), curve_size));
                    CUDA_CHECK(cudaMemcpy(
                        reinterpret_cast<void*>(impl->d_curve_data),
                        impl->curve_data.data(),
                        curve_size,
                        cudaMemcpyHostToDevice
                    ));
                    impl->last_curve_count = curve_count;
                }

                params.curve_data = reinterpret_cast<CurveData*>(impl->d_curve_data);
                params.num_curves = static_cast<unsigned int>(impl->curve_data.size());
            } else {
                params.curve_data = nullptr;
                params.num_curves = 0;
            }

        } else {
            params.handle = impl->gas_handle;
            params.use_ias = false;
            // Route SBT to correct geometry type's hitgroup records
            params.sbt_base_offset = impl->scene.hasTriangleMesh()
                ? GEOMETRY_TYPE_TRIANGLE * SBTConstants::STRIDE_RAY_TYPES
                : GEOMETRY_TYPE_SPHERE * SBTConstants::STRIDE_RAY_TYPES;
            params.instance_materials = nullptr;
            params.num_instances = 0;
            params.custom_geometry_data = nullptr;  // Task 1.1c
            params.custom_geometry_stride = 0;
            params.textures = nullptr;
            params.num_textures = 0;
            params.cylinder_data = nullptr;
            params.num_cylinders = 0;
            params.cone_data = nullptr;
            params.num_cones = 0;
            params.plane_data = nullptr;
            params.num_plane_data = 0;
            params.curve_data = nullptr;
            params.num_curves = 0;
        }

        // Dynamic scene data
        const auto& sphere = impl->scene.getSphere();
        std::memcpy(params.sphere_color, sphere.color, sizeof(float) * 4);
        params.sphere_ior = sphere.ior;
        params.sphere_scale = sphere.scale;

        // Multi-object scenes store IOR per-instance, not in legacy sphere params.
        // Override sphere_ior from first sphere instance so caustics shader gets correct IOR.
        for (const auto& inst : impl->instances) {
            if (inst.geometry_type == GEOMETRY_TYPE_SPHERE) {
                params.sphere_ior = inst.ior;
                break;
            }
        }

        // Copy lights array
        params.num_lights = impl->scene.getNumLights();
        for (int i = 0; i < impl->scene.getNumLights(); ++i) {
            params.lights[i] = impl->scene.getLights()[i];
        }

        // Rendering configuration
        params.shadows_enabled = impl->config.getShadowsEnabled();
        params.transparent_shadows_enabled = impl->config.getTransparentShadowsEnabled();
        params.bg_r = impl->config.getBackgroundR();
        params.bg_g = impl->config.getBackgroundG();
        params.bg_b = impl->config.getBackgroundB();
        params.fog_density = impl->config.getFogDensity();
        params.fog_r       = impl->config.getFogR();
        params.fog_g       = impl->config.getFogG();
        params.fog_b       = impl->config.getFogB();
        int envIdx = impl->config.getEnvMapIndex();
        params.env_map_enabled = (envIdx >= 0 && envIdx < (int)impl->textures.size());
        if (params.env_map_enabled)
            params.env_map_texture = impl->textures[envIdx].texture_obj;
        params.tonemap_operator = impl->config.getToneMappingOperator();
        params.tonemap_exposure = impl->config.getToneMappingExposure();
        const auto& camera = impl->scene.getCamera();
        std::memcpy(params.camera_u, camera.u, sizeof(float) * 3);
        std::memcpy(params.camera_v, camera.v, sizeof(float) * 3);
        std::memcpy(params.camera_w, camera.w, sizeof(float) * 3);

        // IBL
        params.ibl_enabled       = impl->config.getIBLEnabled();
        params.ibl_strength      = impl->config.getIBLStrength();
        params.ibl_samples       = impl->config.getIBLSamples();
        params.ibl_exclude_dir   = impl->config.getIBLSunExclusion().axis;
        params.ibl_exclude_cos   = impl->config.getIBLSunExclusion().cos_half_angle;
        params.ambient_ao_samples = impl->config.getAmbientAoSamples();
        params.ambient_ao_radius  = impl->config.getAmbientAoRadius();
        params.occlusion_terminate_on_first_hit =
            params.ambient_ao_samples > 0 && !OcclusionRays::needsNearestHit(impl->shadowOccluders());
        params.env_width         = impl->m_env_width;
        params.env_height        = impl->m_env_height;
        params.frame_seed_offset = 0u;   // overridden per-frame during accumulation
        params.env_cdf_marginal  = impl->m_env_cdf_marginal;
        params.env_cdf_cond      = impl->m_env_cdf_cond;
        params.env_pdf           = impl->m_env_pdf;

        params.num_planes = impl->config.getNumPlanes();
        // Copy all MAX_PLANES slots (zero-initialized past num_planes) to avoid
        // conditional logic; shader gates on num_planes.
        std::memcpy(params.planes, impl->config.getPlanes(), sizeof(PlaneParams) * RayTracingConstants::MAX_PLANES);

        // Shader execution reordering — Ada+ only, opt-in via MENGER_OPTIX_SER=1
        // (Default off until benchmarked; re-enable permanently if gains ≥5%)
        params.ser_enabled = 0;
        {
            const char* ser_env = std::getenv("MENGER_OPTIX_SER");
            if (ser_env != nullptr && std::string(ser_env) == "1" && impl->ser_supported) {
                params.ser_enabled = 1;
            }
        }

        // Adaptive antialiasing parameters
        params.aa_enabled = impl->config.getAAEnabled();
        params.aa_max_depth = impl->config.getAAMaxDepth();
        params.aa_threshold = impl->config.getAAThreshold();

        // Ray depth
        params.max_ray_depth = impl->config.getMaxRayDepth();
        params.min_ray_weight = impl->config.getMinRayWeight();

        // Caustics (Progressive Photon Mapping) parameters
        params.caustics.enabled = impl->config.getCausticsEnabled();
        params.caustics.photons_per_iteration = impl->config.getCausticsPhotonsPerIter();
        params.caustics.iterations = impl->config.getCausticsIterations();
        params.caustics.initial_radius = impl->config.getCausticsInitialRadius();
        params.caustics.alpha = impl->config.getCausticsAlpha();
        params.caustics.intensity = impl->config.getCausticsIntensity();
        params.caustics.current_iteration = 0;
        impl->computeCausticTargets(params.caustics);
        // 33.8: auto-tune the gather radius when the caller leaves it unset (<= 0 sentinel).
        // Scale with a *per-instance* object radius, not the merged bounding radius: for several
        // separated objects the merged span is far larger than any single object, so gathering at
        // that scale over-smooths each caustic into a blur (Sprint 33.11 finding). Use the mean of
        // the per-instance target radii; fall back to the merged radius when there are no targets.
        // Dormant when the caller passes an explicit positive radius.
        if (params.caustics.initial_radius <= 0.0f) {
            float target_r = params.caustics.caustic_target_radius;
            if (params.caustics.num_caustic_targets > 0) {
                float sum_r = 0.0f;
                for (int i = 0; i < params.caustics.num_caustic_targets; ++i) {
                    sum_r += params.caustics.caustic_targets[i * 4 + 3];
                }
                target_r = sum_r / static_cast<float>(params.caustics.num_caustic_targets);
            }
            params.caustics.initial_radius = (target_r > 0.0f)
                ? RayTracingConstants::CAUSTICS_AUTO_RADIUS_FACTOR * target_r
                : RayTracingConstants::DEFAULT_INITIAL_RADIUS;
        }
        // Calibration knob (Sprint 33.8): MENGER_CAUSTICS_RADIUS overrides the gather radius so
        // the factor can be swept against the pbrt caustic-delta harness without a recompile.
        // Unset in normal use.
        if (const char* rEnv = std::getenv("MENGER_CAUSTICS_RADIUS")) {
            const float rOverride = static_cast<float>(std::atof(rEnv));
            if (rOverride > 0.0f) params.caustics.initial_radius = rOverride;
            OPTIX_LOG(ERROR) << "[caustics-calib] target_radius="
                      << params.caustics.caustic_target_radius
                      << " initial_radius=" << params.caustics.initial_radius << std::endl;
        }
        params.caustics.hit_points = reinterpret_cast<HitPoint*>(impl->buffer_manager.getHitPointsBuffer());
        params.caustics.num_hit_points = reinterpret_cast<unsigned int*>(impl->buffer_manager.getNumHitPointsBuffer());
        params.caustics.hit_point_capacity = impl->buffer_manager.getHitPointCapacity();
        params.caustics.grid = reinterpret_cast<unsigned int*>(impl->buffer_manager.getCausticsGridBuffer());
        params.caustics.grid_counts = reinterpret_cast<unsigned int*>(impl->buffer_manager.getCausticsGridCountsBuffer());
        params.caustics.grid_offsets = reinterpret_cast<unsigned int*>(impl->buffer_manager.getCausticsGridOffsetsBuffer());

        // P8: derive the spatial-hash grid bounds from the refractive geometry instead of the
        // old hard-coded ±3 box (which silently produced no caustics for off-centre or larger
        // scenes). The caustic forms on the floor near the geometry's projection and spreads by
        // at most a few radii; centre the grid on the emission target and size it by a generous
        // multiple of the target radius so the deposit region is always covered.
        {
            constexpr float GRID_MARGIN = 4.0f;  // target radii of half-extent around the geometry
            const float* c = params.caustics.caustic_target_center;
            const float half = fmaxf(params.caustics.caustic_target_radius * GRID_MARGIN,
                                     params.caustics.initial_radius * 2.0f);
            for (int a = 0; a < 3; ++a) {
                params.caustics.grid_min[a] = c[a] - half;
                params.caustics.grid_max[a] = c[a] + half;
            }
        }
        // Cell size = initial radius so the 3x3x3 neighborhood covers the gather radius.
        params.caustics.cell_size = params.caustics.initial_radius;
        const float grid_extent = params.caustics.grid_max[0] - params.caustics.grid_min[0];
        const unsigned int computed_res = static_cast<unsigned int>(
            std::ceil(grid_extent / params.caustics.cell_size)
        );
        params.caustics.grid_resolution = std::min(
            computed_res,
            static_cast<unsigned int>(RayTracingConstants::CAUSTICS_GRID_RESOLUTION)
        );
        params.caustics.total_photons_traced = 0;
        params.caustics.stats = reinterpret_cast<CausticsStats*>(impl->buffer_manager.getCausticsStatsBuffer());

        params.stats = reinterpret_cast<RayStats*>(impl->buffer_manager.getStatsBuffer());

        const int n_frames = impl->config.getAccumulationFrames();
        const int denoise_frame_count = std::max(n_frames, 1);

        // Lambda: upload params with a given seed offset, launch, and sync.
        auto launchOneFrame = [&](unsigned int seed_offset, bool write_guides) {
            params.frame_seed_offset = seed_offset;
            params.write_denoise_guides = write_guides;
            impl->buffer_manager.uploadParams(params);

            if (impl->config.getCausticsEnabled() && impl->caustics_renderer != nullptr) {
                // Multi-pass Progressive Photon Mapping rendering
                impl->caustics_renderer->renderWithCaustics(
                    width, height, impl->config, impl->scene, params);
            } else {
                // Standard single-pass rendering
                impl->optix_context.launch(
                    impl->pipeline_manager.getPipeline(),
                    impl->pipeline_manager.getSBT(),
                    impl->buffer_manager.getParamsBuffer(),
                    width,
                    height
                );
            }

            // Synchronize to flush printf output
            CUDA_CHECK(cudaDeviceSynchronize());
        };

        if (denoise_this_render) {
            const int npix = width * height;
            for (int f = 0; f < denoise_frame_count; ++f) {
                launchOneFrame(static_cast<unsigned int>(f), f == 0 && write_denoise_guides);

                cudaError_t accumulate_err = launchAccumulateFloat4Kernel(
                    reinterpret_cast<const float4*>(impl->buffer_manager.getLinearColorBuffer()),
                    reinterpret_cast<float4*>(
                        impl->buffer_manager.getAccumulatedLinearColorBuffer()),
                    npix,
                    f
                );
                if (accumulate_err != cudaSuccess) {
                    throw std::runtime_error(cudaGetErrorString(accumulate_err));
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                if (f == 0 && stats) {
                    impl->buffer_manager.downloadStats(stats);
                }
            }

            CUdeviceptr denoise_input = impl->buffer_manager.getAccumulatedLinearColorBuffer();
            CUdeviceptr albedo = write_denoise_guides
                ? impl->buffer_manager.getDenoiseAlbedoBuffer()
                : 0;
            CUdeviceptr normal = write_denoise_guides
                ? impl->buffer_manager.getDenoiseNormalBuffer()
                : 0;
            const bool denoised = impl->denoiser_manager->denoiseFloat4(
                width,
                height,
                denoise_input,
                impl->buffer_manager.getDenoisedColorBuffer(),
                albedo,
                normal
            );
            const CUdeviceptr final_linear = denoised
                ? impl->buffer_manager.getDenoisedColorBuffer()
                : denoise_input;

            // The linear colour is already tone mapped where it was shaded (surface, background
            // and caustic each once: see toneMapLitRadiance in helpers.cu), so this pass only
            // converts it to bytes. Mapping it here again would map the background twice. Without
            // tone mapping it is the same pass as ever, exposure included.
            constexpr int NO_TONE_MAPPING = 0;
            const bool tone_mapped = impl->config.getToneMappingOperator() != NO_TONE_MAPPING;
            cudaError_t tone_map_err = launchFloat4ToRgba8Kernel(
                reinterpret_cast<const float4*>(final_linear),
                reinterpret_cast<unsigned char*>(impl->buffer_manager.getImageBuffer()),
                npix,
                NO_TONE_MAPPING,
                tone_mapped ? 1.0f : impl->config.getToneMappingExposure()
            );
            if (tone_map_err != cudaSuccess) {
                throw std::runtime_error(cudaGetErrorString(tone_map_err));
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            impl->buffer_manager.downloadImage(output, width, height);
        } else if (n_frames <= 1) {
            // Single-frame path: no accumulation overhead
            launchOneFrame(0u, false);
            impl->buffer_manager.downloadImage(output, width, height);
            if (stats) {
                impl->buffer_manager.downloadStats(stats);
            }
        } else {
            // Multi-frame accumulation: average N renders with different seed offsets
            const int npix = width * height;
            std::vector<float>         accum(npix * 3, 0.f);
            std::vector<unsigned char> frame_buf(npix * 4);

            for (int f = 0; f < n_frames; ++f) {
                launchOneFrame(static_cast<unsigned int>(f), false);
                impl->buffer_manager.downloadImage(frame_buf.data(), width, height);
                for (int i = 0; i < npix; ++i) {
                    accum[i * 3 + 0] += frame_buf[i * 4 + 0] / 255.f;
                    accum[i * 3 + 1] += frame_buf[i * 4 + 1] / 255.f;
                    accum[i * 3 + 2] += frame_buf[i * 4 + 2] / 255.f;
                }
                // Stats from first frame only (ray counts don't accumulate meaningfully)
                if (f == 0 && stats) {
                    impl->buffer_manager.downloadStats(stats);
                }
            }

            const float inv_n = 1.f / static_cast<float>(n_frames);
            for (int i = 0; i < npix; ++i) {
                output[i * 4 + 0] = static_cast<unsigned char>(
                    std::min(accum[i * 3 + 0] * inv_n * 255.f, 255.f));
                output[i * 4 + 1] = static_cast<unsigned char>(
                    std::min(accum[i * 3 + 1] * inv_n * 255.f, 255.f));
                output[i * 4 + 2] = static_cast<unsigned char>(
                    std::min(accum[i * 3 + 2] * inv_n * 255.f, 255.f));
                output[i * 4 + 3] = 255u;
            }
        }

    } catch (const std::exception& e) {
        // Propagate: a render failure must surface, not be swallowed into a "successful"
        // red frame with (previously uninitialized) stats — that is what made the July
        // MultiObjectCaustics crashes look like success. render() already throws on the
        // not-initialized path, so callers already handle a throw here.
        OPTIX_LOG(ERROR) << "[OptiX] Render failed: " << e.what() << std::endl;
        throw;
    }
}

bool OptiXWrapper::renderMix(int width, int height, const int* instanceIds, int numInstances,
                             const bool* visible, const double* weights, int numPasses,
                             unsigned char* output, RayStats* stats) {
    for (int i = 0; i < numInstances; ++i) {
        if (instanceIds[i] < 0 || instanceIds[i] >= static_cast<int>(impl->instances.size())) {
            return false;
        }
    }
    // ponytail: each pass is a visibility change (an in-place IAS refit since #66), a full
    // render() and a host copy of its image; the mix runs on the host. Device-side
    // accumulation would save the per-pass copies -- worth it only if they show in a profile.
    const size_t bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
    std::vector<double> sum(bytes, 0.0);
    std::vector<unsigned char> pass_image(bytes);
    RayStats total{};
    for (int p = 0; p < numPasses; ++p) {
        for (int i = 0; i < numInstances; ++i) {
            setInstanceVisible(instanceIds[i], visible[static_cast<size_t>(p) * numInstances + i]);
        }
        RayStats pass{};
        render(width, height, pass_image.data(), &pass);
        for (size_t b = 0; b < bytes; ++b) sum[b] += pass_image[b] * weights[p];
        total.total_rays += pass.total_rays;
        total.primary_rays += pass.primary_rays;
        total.reflected_rays += pass.reflected_rays;
        total.refracted_rays += pass.refracted_rays;
        total.shadow_rays += pass.shadow_rays;
        total.aa_rays += pass.aa_rays;
        total.aa_stack_overflows += pass.aa_stack_overflows;
        total.spectral_rays += pass.spectral_rays;
        total.max_depth_reached = std::max(total.max_depth_reached, pass.max_depth_reached);
        total.min_depth_reached = p == 0 ? pass.min_depth_reached
                                         : std::min(total.min_depth_reached, pass.min_depth_reached);
    }
    // The same result as menger's LevelMix.mix (Math.round, clamp): the sums are >= 0, where
    // llround and Math.round agree.
    for (size_t b = 0; b < bytes; ++b) {
        output[b] = static_cast<unsigned char>(std::clamp(std::llround(sum[b]), 0LL, 255LL));
    }
    if (stats) *stats = total;
    return true;
}

bool OptiXWrapper::getCausticsStats(CausticsStats* stats) {
    if (!impl->initialized || !impl->config.getCausticsEnabled() || !stats
            || impl->caustics_renderer == nullptr) {
        return false;
    }
    *stats = impl->caustics_renderer->getLastStats();
    return true;
}

void OptiXWrapper::setCausticsRenderer(ICausticsRenderer* renderer) {
    impl->default_caustics_renderer.reset();
    impl->caustics_renderer = renderer;
}

// Multi-object instance management (IAS mode)

int OptiXWrapper::addSphereInstance(
    const float* transform, float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    float film_thickness, float cauchy_a, float cauchy_b
) {
    if (impl->instances.size() >= impl->max_instances) {
        if (!impl->max_instances_warning_shown) {
            OPTIX_LOG(ERROR) << "[OptiX][Sphere] Maximum instances (" << impl->max_instances << ") reached" << std::endl;
            impl->max_instances_warning_shown = true;
        }
        return -1;
    }

    // Ensure sphere GAS exists in registry
    // For IAS mode, we need a unit sphere at origin - transform matrix handles position/scale
    if (impl->gas_registry.find(GEOMETRY_TYPE_SPHERE) == impl->gas_registry.end()) {
        // Build unit sphere GAS at origin for instancing
        OptixAabb aabb;
        aabb.minX = -1.0f;
        aabb.minY = -1.0f;
        aabb.minZ = -1.0f;
        aabb.maxX = 1.0f;
        aabb.maxY = 1.0f;
        aabb.maxZ = 1.0f;

        OptixAccelBuildOptions accel_options = {};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptiXContext::GASBuildResult result = impl->optix_context.buildCustomPrimitiveGAS(
            aabb,
            accel_options
        );

        // NOTE: Do NOT call ensureGASBuffer() here! That would store the buffer in BufferManager,
        // which gets freed when buildPipeline() builds a new GAS. IAS sphere GAS is managed
        // separately in gas_registry and freed in dispose() and clearAllInstances().
        Impl::GASData gas_data;
        gas_data.handle = result.handle;
        gas_data.gas_buffer = result.gas_buffer;
        gas_data.aabb_buffer = result.aabb_buffer;
        impl->gas_registry[GEOMETRY_TYPE_SPHERE] = gas_data;
    }

    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_SPHERE;
    inst.gas_handle = impl->gas_registry[GEOMETRY_TYPE_SPHERE].handle;
    std::memcpy(inst.transform, transform, 12 * sizeof(float));
    inst.color[0] = r;
    inst.color[1] = g;
    inst.color[2] = b;
    inst.color[3] = a;
    inst.ior = ior;
    inst.roughness = roughness;
    inst.metallic = metallic;
    inst.specular = specular;
    inst.emission = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = -1;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = -1;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active = true;
    inst.mesh_index = SIZE_MAX;  // Not a triangle mesh instance

    int instanceId = static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);
    impl->ias_dirty = true;

    // Force pipeline rebuild when entering IAS mode for first time
    // Pipeline SBT needs to include both sphere and triangle hit programs for IAS
    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

// Custom-geometry SPI (Task 1.1d): register an external primitive's hit programs
// from PTX bytes; returns a runtime geometry-type id for use with
// addCustomGeometryInstance. Module + groups are created in the pipeline's own
// context/options (PipelineManager); a rebuild is forced so the new groups + SBT
// records are picked up on the next render.
int OptiXWrapper::registerCustomGeometry(
    const char* ptxBytes, size_t ptxSize,
    const char* isEntry, const char* chEntry,
    const char* shadowChEntry, const char* shadowAhEntry,
    const char* photonChEntry) {
    int typeId = impl->pipeline_manager.registerCustomGeometryFromPTX(
        ptxBytes, ptxSize, isEntry, chEntry, shadowChEntry, shadowAhEntry, photonChEntry);
    impl->pipeline_built = false;
    return typeId;
}

// Custom-geometry SPI (Task 1.1d): add an IAS instance of a registered custom
// type. The caller supplies the object-space AABB (its custom IS intersects
// within it) and the 3x4 transform. The instance's sbtOffset = typeId * STRIDE
// is set generically by the IAS build, targeting the type's registered SBT block.
void OptiXWrapper::iasUpdateCounts(unsigned long& fullBuilds, unsigned long& inPlaceUpdates) const {
    fullBuilds = impl->ias_full_builds;
    inPlaceUpdates = impl->ias_in_place_updates;
}

void OptiXWrapper::nestedSubIASStats(unsigned long& built, unsigned long& live,
                                     unsigned long& retired, unsigned long& heldBytes) const {
    built = impl->nested_sub_ias_builds;
    live = 0;
    heldBytes = 0;
    for (const auto& nested : impl->nested_instances) {
        live += nested.sub_ias.size();
        for (const auto& ias : nested.sub_ias) heldBytes += ias.bytes;
    }
    retired = impl->retired_sub_ias.size();
    for (const auto& ias : impl->retired_sub_ias) heldBytes += ias.bytes;
}

bool OptiXWrapper::isCustomGeometryType(int typeId) const {
    return typeId >= GEOMETRY_TYPE_COUNT &&
        typeId < impl->pipeline_manager.geometryTypeCount();
}

int OptiXWrapper::addCustomGeometryInstance(
    int typeId, const float* aabbMin, const float* aabbMax, const float* transform,
    const void* customData, int customDataSize) {
    if (impl->instances.size() >= impl->max_instances) return -1;

    // gas_registry / ObjectInstance.geometry_type are keyed by the GeometryType
    // enum (int-backed); runtime custom ids (>= GEOMETRY_TYPE_COUNT) are stored
    // by casting. Safe for the small id counts in use.
    const GeometryType gtype = static_cast<GeometryType>(typeId);
    const auto instanceId = static_cast<int>(impl->instances.size());

    // Build a fresh GAS for THIS instance from its own AABB -- do not share/cache by
    // gtype (unlike sphere/etc., see custom_geometry_gas_registry's declaration comment).
    // Sharing one GAS per type here previously reused whichever instance's AABB was built
    // first for every later instance of the same type, so the BVH's broad-phase culling
    // rejected rays aimed at any subsequent instance's real (different) position -- it
    // silently never rendered, no error, no crash.
    OptixAabb aabb;
    aabb.minX = aabbMin[0]; aabb.minY = aabbMin[1]; aabb.minZ = aabbMin[2];
    aabb.maxX = aabbMax[0]; aabb.maxY = aabbMax[1]; aabb.maxZ = aabbMax[2];
    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptiXContext::GASBuildResult result =
        impl->optix_context.buildCustomPrimitiveGAS(aabb, accel_options);
    Impl::GASData gas_data;
    gas_data.handle = result.handle;
    gas_data.gas_buffer = result.gas_buffer;
    gas_data.aabb_buffer = result.aabb_buffer;
    impl->custom_geometry_gas_registry[instanceId] = gas_data;

    Impl::ObjectInstance inst;
    inst.geometry_type = gtype;
    inst.gas_handle = gas_data.handle;
    std::memcpy(inst.transform, transform, 12 * sizeof(float));
    inst.color[0] = 1.0f; inst.color[1] = 1.0f; inst.color[2] = 1.0f; inst.color[3] = 1.0f;
    inst.ior = 1.0f;
    inst.roughness = MaterialDefaults::DEFAULT_ROUGHNESS;
    inst.metallic = MaterialDefaults::DEFAULT_METALLIC;
    inst.specular = MaterialDefaults::DEFAULT_SPECULAR;
    inst.emission = 0.0f; inst.film_thickness = 0.0f; inst.cauchy_a = 0.0f; inst.cauchy_b = 0.0f;
    // Task 1.1c: stash the per-instance blob (if any) and index it via
    // geometry_data_index; buildIAS packs it into params.custom_geometry_data.
    if (customData != nullptr && customDataSize > 0) {
        const char* bytes = static_cast<const char*>(customData);
        inst.geometry_data_index = static_cast<int>(impl->custom_geometry_blobs.size());
        impl->custom_geometry_blobs.emplace_back(bytes, bytes + customDataSize);
    } else {
        inst.geometry_data_index = -1;
    }
    inst.procedural_type = 0; inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1; inst.roughness_texture_index = -1;
    inst.image_texture_index = -1; inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1; inst.height_texture_index = -1;
    inst.active = true;
    inst.mesh_index = SIZE_MAX;

    impl->instances.push_back(inst);
    impl->ias_dirty = true;
    if (!impl->use_ias) impl->pipeline_built = false;
    impl->use_ias = true;
    return instanceId;
}

int OptiXWrapper::setInstanceMaterial(
    int instanceId, float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    float film_thickness, float cauchy_a, float cauchy_b
) {
    if (instanceId < 0 || instanceId >= static_cast<int>(impl->instances.size())) return -1;
    Impl::ObjectInstance& inst = impl->instances[instanceId];
    inst.color[0] = r; inst.color[1] = g; inst.color[2] = b; inst.color[3] = a;
    inst.ior = ior;
    inst.roughness = roughness;
    inst.metallic = metallic;
    inst.specular = specular;
    inst.emission = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    // Material lives in the InstanceMaterial array; re-uploaded in place (optix-jni#66).
    impl->ias_materials_dirty = true;
    return 0;
}

int OptiXWrapper::setInstanceCoverage(int instanceId, float coverage) {
    if (instanceId < 0 || instanceId >= static_cast<int>(impl->instances.size())) return -1;
    impl->instances[instanceId].coverage = coverage;
    // Coverage lives in the InstanceMaterial array; re-uploaded in place (optix-jni#66).
    impl->ias_materials_dirty = true;
    return 0;
}

int OptiXWrapper::setInstanceVisible(int instanceId, bool visible) {
    if (instanceId < 0 || instanceId >= static_cast<int>(impl->instances.size())) return -1;
    impl->instances[instanceId].visible = visible;
    // The mask lives in the OptixInstance array: re-uploaded and the IAS refit (optix-jni#66).
    impl->ias_instances_dirty = true;
    return 0;
}

int OptiXWrapper::setInstanceTransform(int instanceId, const float* transform) {
    if (instanceId < 0 || instanceId >= static_cast<int>(impl->instances.size())) return -1;
    std::memcpy(impl->instances[instanceId].transform, transform, 12 * sizeof(float));
    // The transform lives in the OptixInstance array: re-uploaded and the IAS refit (#66).
    impl->ias_instances_dirty = true;
    return 0;
}

int OptiXWrapper::updateCustomGeometryInstanceData(
    int instanceId, const void* customData, int customDataSize
) {
    if (instanceId < 0 || instanceId >= static_cast<int>(impl->instances.size())) return -1;
    if (customData == nullptr || customDataSize <= 0) return -2;
    const int idx = impl->instances[instanceId].geometry_data_index;
    if (idx < 0 || idx >= static_cast<int>(impl->custom_geometry_blobs.size())) return -3;

    const char* bytes = static_cast<const char*>(customData);
    impl->custom_geometry_blobs[idx].assign(bytes, bytes + customDataSize);

    // If the packed GPU buffer already exists and this blob fits the uniform stride,
    // patch just this slot — no rebuild. Otherwise the next buildIAS packs it.
    if (impl->d_custom_geometry_data != 0 &&
        static_cast<size_t>(customDataSize) <= impl->custom_geometry_stride) {
        CUDA_CHECK(cudaMemcpy(
            reinterpret_cast<void*>(impl->d_custom_geometry_data + idx * impl->custom_geometry_stride),
            bytes, customDataSize, cudaMemcpyHostToDevice));
    } else {
        impl->ias_dirty = true;
    }
    return 0;
}

int OptiXWrapper::addTriangleMeshInstance(
    const float* transform, float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission, int textureIndex,
    float film_thickness, float cauchy_a, float cauchy_b
) {
    if (impl->instances.size() >= impl->max_instances) {
        if (!impl->max_instances_warning_shown) {
            OPTIX_LOG(ERROR)
                << "[OptiX][TriangleMesh] Maximum instances ("
                << impl->max_instances << ") reached"
                << std::endl;
            impl->max_instances_warning_shown = true;
        }
        return -1;
    }

    if (impl->triangle_meshes.empty()) {
        OPTIX_LOG(ERROR)
            << "[OptiX] Cannot add triangle mesh instance:"
            << " no mesh set"
            << " (call setTriangleMesh first)" << std::endl;
        return -1;
    }

    // Use the latest mesh entry
    size_t mesh_index =
        impl->triangle_meshes.size() - 1;
    const auto& mesh = impl->triangle_meshes[mesh_index];

    // Auto-build triangle GAS if not built yet
    if (!mesh.gas_built) {
        buildTriangleMeshGAS(mesh_index);
    }

    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_TRIANGLE;
    inst.gas_handle = mesh.gas_handle;
    std::memcpy(
        inst.transform, transform, 12 * sizeof(float)
    );
    inst.color[0] = r;
    inst.color[1] = g;
    inst.color[2] = b;
    inst.color[3] = a;
    inst.ior = ior;
    inst.roughness = roughness;
    inst.metallic = metallic;
    inst.specular = specular;
    inst.emission = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = -1;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = textureIndex;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active = true;
    inst.mesh_index = mesh_index;

    int instanceId =
        static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);
    impl->ias_dirty = true;

    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

// ============================================================================
// Recursive-IAS Menger sponge (Sprint 18.4)
// ============================================================================

namespace {

// 20 Menger generator transforms relative to a unit-extent parent.
// Each scales by 1/3 and translates to one of the 20 sub-cube keep-positions
// (the cells where |xx|+|yy|+|zz| > 1 in the 3x3x3 subdivision).
// Layout: 20 instances of a 4x3 row-major matrix (3 rows of 4 floats).
const float (*getMengerGenerators())[12] {
    static float generators[20][12];
    static bool initialized = false;
    if (initialized) return generators;
    constexpr float s = 1.0f / 3.0f;
    int idx = 0;
    for (int xx = -1; xx <= 1; ++xx) {
        for (int yy = -1; yy <= 1; ++yy) {
            for (int zz = -1; zz <= 1; ++zz) {
                if (std::abs(xx) + std::abs(yy) + std::abs(zz) <= 1) continue;
                float* t = generators[idx];
                t[0]  = s; t[1]  = 0; t[2]  = 0; t[3]  = xx * s;
                t[4]  = 0; t[5]  = s; t[6]  = 0; t[7]  = yy * s;
                t[8]  = 0; t[9]  = 0; t[10] = s; t[11] = zz * s;
                ++idx;
            }
        }
    }
    initialized = true;
    return generators;
}

constexpr int MENGER_GENERATOR_COUNT = 20;
constexpr int MAX_RECURSIVE_IAS_LEVEL = nested_ias::kMaxHeight;  // one limit: MAX_TRAVERSABLE_GRAPH_DEPTH = 16

}  // namespace

OptixTraversableHandle OptiXWrapper::buildSubIAS(
    OptixTraversableHandle child_handle,
    const float (*transforms)[12],
    unsigned int num_transforms,
    unsigned int inherited_instance_id) {

    if (child_handle == 0 || num_transforms == 0) {
        OPTIX_LOG(ERROR) << "[OptiX] buildSubIAS: invalid input (child=" << child_handle
                  << ", num=" << num_transforms << ")" << std::endl;
        return 0;
    }

    // Build host-side OptixInstance array. All sub-IAS instances share the same
    // child handle and the same inherited instanceId so the leaf hit shader
    // resolves to the outer recursive-sponge material slot. sbtOffset is 0
    // because the outer (top-level main-IAS) instance already carries the
    // geometry-type offset; sbtOffsets accumulate along the traversal path.
    std::vector<OptixInstance> instances(num_transforms);
    for (unsigned int i = 0; i < num_transforms; ++i) {
        OptixInstance& oi = instances[i];
        std::memset(&oi, 0, sizeof(OptixInstance));
        std::memcpy(oi.transform, transforms[i], 12 * sizeof(float));
        oi.instanceId = inherited_instance_id;
        oi.sbtOffset = 0;
        oi.visibilityMask = VISIBILITY_MASK_ALL;  // the outer instance's mask decides
        oi.flags = OPTIX_INSTANCE_FLAG_NONE;
        oi.traversableHandle = child_handle;
    }

    const Impl::SubIASData sub = buildInstanceArrayIAS(impl->optix_context, instances);
    CUDA_CHECK(cudaDeviceSynchronize());
    impl->sub_ias_buffers.push_back(sub);
    return sub.handle;
}

int OptiXWrapper::addRecursiveIASSpongeInstance(
    int level,
    const float* transform, float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    int textureIndex, float film_thickness, float cauchy_a, float cauchy_b) {

    if (level < 1) {
        OPTIX_LOG(ERROR) << "[OptiX][RecSponge] level must be >= 1 (got " << level << ")" << std::endl;
        return -1;
    }
    if (level > MAX_RECURSIVE_IAS_LEVEL) {
        OPTIX_LOG(ERROR) << "[OptiX][RecSponge] level " << level << " exceeds max "
                  << MAX_RECURSIVE_IAS_LEVEL << " (constrained by MAX_TRAVERSABLE_GRAPH_DEPTH)"
                  << std::endl;
        return -1;
    }
    if (impl->instances.size() >= impl->max_instances) {
        OPTIX_LOG(ERROR) << "[OptiX][RecSponge] Maximum instances ("
                  << impl->max_instances << ") reached" << std::endl;
        return -1;
    }
    if (impl->triangle_meshes.empty()) {
        OPTIX_LOG(ERROR) << "[OptiX][RecSponge] No leaf mesh — call setTriangleMesh(unit cube) first"
                  << std::endl;
        return -1;
    }

    // Predict the instanceId that buildIAS will assign to this entry. The compaction
    // step in buildIAS skips inactive instances, so the predicted id equals the count
    // of currently-active instances. This is correct only if no instance is
    // deactivated between this call and render() — documented in the header.
    unsigned int predicted_instance_id = 0;
    for (const auto& other : impl->instances) {
        if (other.active) ++predicted_instance_id;
    }

    // Use the most-recent triangle mesh as the leaf cube. Caller is responsible
    // for uploading a unit cube via setTriangleMesh before this call.
    size_t mesh_index = impl->triangle_meshes.size() - 1;
    const auto& mesh = impl->triangle_meshes[mesh_index];
    if (!mesh.gas_built) {
        buildTriangleMeshGAS(mesh_index);
    }
    if (mesh.gas_handle == 0) {
        OPTIX_LOG(ERROR) << "[OptiX][RecSponge] Leaf mesh GAS build failed" << std::endl;
        return -1;
    }

    // Chain `level` sub-IASes around the leaf GAS.
    OptixTraversableHandle handle = mesh.gas_handle;
    const float (*generators)[12] = getMengerGenerators();
    for (int i = 0; i < level; ++i) {
        handle = buildSubIAS(handle, generators, MENGER_GENERATOR_COUNT, predicted_instance_id);
        if (handle == 0) {
            OPTIX_LOG(ERROR) << "[OptiX][RecSponge] buildSubIAS failed at recursion " << (i + 1)
                      << std::endl;
            return -1;
        }
    }

    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_TRIANGLE;
    inst.gas_handle = handle;
    std::memcpy(inst.transform, transform, 12 * sizeof(float));
    inst.color[0] = r; inst.color[1] = g; inst.color[2] = b; inst.color[3] = a;
    inst.ior = ior;
    inst.roughness = roughness;
    inst.metallic = metallic;
    inst.specular = specular;
    inst.emission = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = -1;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = textureIndex;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active = true;
    inst.mesh_index = mesh_index;

    int instanceId = static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);
    impl->ias_dirty = true;

    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

unsigned int OptiXWrapper::Impl::nestedSlot(const NestedInstance& nested, int mesh) {
    if (mesh == nested.root_mesh) return nested.root_id;
    const auto it = std::find(nested.aux_meshes.begin(), nested.aux_meshes.end(), mesh);
    return nested.aux_base + static_cast<unsigned int>(it - nested.aux_meshes.begin());
}

std::vector<OptiXWrapper::Impl::SubIASData> OptiXWrapper::Impl::buildNestedSubIAS(
    const NestedInstance& nested, OptixTraversableHandle& root) {

    const nested_ias::Dag& dag = nested.dag;
    std::vector<OptixTraversableHandle> handle_of(dag.nodeCount(), 0);
    std::vector<SubIASData> built;
    const std::vector<size_t> reachable = nested_ias::reachableFromRoot(dag);
    built.reserve(reachable.size());  // push_back below must not throw after an IAS exists
    try {
        for (const size_t node : reachable) {
            if (dag.isLeaf(node)) {
                const auto mesh = static_cast<size_t>(dag.leaf_mesh[node]);
                if (mesh >= triangle_meshes.size() || triangle_meshes[mesh].gas_handle == 0) {
                    throw std::runtime_error("nested instance: leaf mesh " + std::to_string(mesh) +
                                             " no longer has a GAS");
                }
                handle_of[node] = triangle_meshes[mesh].gas_handle;
                continue;
            }
            std::vector<OptixInstance> node_instances;
            for (size_t j = dag.childBegin(node); j < dag.childEnd(node); ++j) {
                const auto child = static_cast<size_t>(dag.children[j]);
                OptixInstance oi = {};
                std::memcpy(oi.transform, &dag.transforms[12 * j], 12 * sizeof(float));
                // optixGetInstanceId() is the id of the instance just above the mesh GAS: it picks
                // the material slot (and the vertex buffers) of the hit. A leaf instance carries
                // the slot of its mesh, an inner one the instance's own id (never read).
                oi.instanceId = dag.isLeaf(child) ? nestedSlot(nested, dag.leaf_mesh[child]) : nested.root_id;
                oi.sbtOffset = 0;  // the top-level instance carries the geometry-type offset
                oi.visibilityMask = VISIBILITY_MASK_ALL;  // the top-level instance's mask decides
                oi.flags = OPTIX_INSTANCE_FLAG_NONE;
                oi.traversableHandle = handle_of[child];
                node_instances.push_back(oi);
            }
            built.push_back(buildInstanceArrayIAS(optix_context, node_instances));
            handle_of[node] = built.back().handle;
            ++nested_sub_ias_builds;
        }
        CUDA_CHECK(cudaDeviceSynchronize());  // once, after the last sub-IAS
    } catch (...) {
        releaseIASBuffers(built);
        throw;
    }
    root = handle_of[static_cast<size_t>(dag.root)];
    return built;
}

void OptiXWrapper::refreshNestedInstances() {
    auto& nested_all = impl->nested_instances;
    if (nested_all.empty()) return;

    // The ids buildIAS assigns: the active instances in order, then one slot per aux mesh.
    std::vector<int> id_of(impl->instances.size(), -1);
    unsigned int next_id = 0;
    for (size_t i = 0; i < impl->instances.size(); ++i) {
        if (impl->instances[i].active) id_of[i] = static_cast<int>(next_id++);
    }

    for (auto& nested : nested_all) {
        auto& inst = impl->instances[nested.instance_index];
        if (!inst.active) {
            std::move(nested.sub_ias.begin(), nested.sub_ias.end(), std::back_inserter(impl->retired_sub_ias));
            nested.sub_ias.clear();
            nested.built_key.clear();
            continue;
        }
        nested.root_id = static_cast<unsigned int>(id_of[nested.instance_index]);
        nested.aux_base = next_id;
        next_id += static_cast<unsigned int>(nested.aux_meshes.size());

        // The slot base only matters to a DAG with extra slots: without them, instances added
        // later must not rebuild its sub-IASes.
        std::vector<unsigned long long> key = {nested.root_id};
        if (!nested.aux_meshes.empty()) key.push_back(nested.aux_base);
        auto add_mesh = [&](int mesh) {
            key.push_back(static_cast<size_t>(mesh) < impl->triangle_meshes.size()
                ? static_cast<unsigned long long>(impl->triangle_meshes[static_cast<size_t>(mesh)].gas_handle) : 0ull);
        };
        add_mesh(nested.root_mesh);
        for (int mesh : nested.aux_meshes) add_mesh(mesh);

        if (key != nested.built_key) {
            // Build the replacement first: a failing build leaves the live sub-IASes as they were.
            OptixTraversableHandle root = 0;
            auto built = impl->buildNestedSubIAS(nested, root);
            std::move(nested.sub_ias.begin(), nested.sub_ias.end(), std::back_inserter(impl->retired_sub_ias));
            nested.sub_ias = std::move(built);
            nested.root_handle = root;
            nested.built_key = std::move(key);
            impl->ias_dirty = true;
        }
        inst.gas_handle = nested.root_handle;  // a mesh update may have relinked it to a leaf GAS
    }
}

int OptiXWrapper::addNestedInstance(
    const nested_ias::Dag& dag,
    const float* transform, float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    int textureIndex, float film_thickness, float cauchy_a, float cauchy_b) {

    const std::string error = nested_ias::validate(dag, impl->triangle_meshes.size());
    if (!error.empty()) {
        throw std::invalid_argument("nested instance: " + error);
    }
    if (impl->instances.size() >= impl->max_instances) {
        OPTIX_LOG(ERROR) << "[OptiX][Nested] Maximum instances (" << impl->max_instances << ") reached"
                         << std::endl;
        return -1;
    }

    std::vector<int> meshes = nested_ias::leafMeshes(dag);
    for (int mesh : meshes) {
        const auto index = static_cast<size_t>(mesh);
        if (impl->triangle_meshes[index].projection4d.face_count > 0) {
            // Refitted every frame by updateMesh4DProjection, which would leave the sub-IASes'
            // bounds stale.
            throw std::invalid_argument("nested instance: leaf mesh " + std::to_string(mesh) +
                " is a projected 4D mesh; leaves of a nested instance must be static");
        }
        if (!impl->triangle_meshes[index].gas_built) buildTriangleMeshGAS(index);
        if (impl->triangle_meshes[index].gas_handle == 0) {
            OPTIX_LOG(ERROR) << "[OptiX][Nested] GAS build failed for leaf mesh " << mesh << std::endl;
            return -1;
        }
    }

    Impl::NestedInstance nested;
    nested.instance_index = impl->instances.size();
    nested.dag = dag;
    nested.root_mesh = meshes.front();
    nested.aux_meshes.assign(meshes.begin() + 1, meshes.end());

    // The instance's traversable is set when the IAS is built (refreshNestedInstances).
    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_TRIANGLE;
    inst.gas_handle = 0;
    std::memcpy(inst.transform, transform, 12 * sizeof(float));
    inst.color[0] = r; inst.color[1] = g; inst.color[2] = b; inst.color[3] = a;
    inst.ior = ior;
    inst.roughness = roughness;
    inst.metallic = metallic;
    inst.specular = specular;
    inst.emission = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = -1;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = textureIndex;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active = true;
    inst.mesh_index = static_cast<size_t>(nested.root_mesh);

    const int instanceId = static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);
    impl->nested_instances.push_back(std::move(nested));
    impl->ias_dirty = true;

    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

int OptiXWrapper::addCylinderInstance(
    float p0_x, float p0_y, float p0_z,
    float p1_x, float p1_y, float p1_z,
    float radius,
    float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    float film_thickness, float cauchy_a, float cauchy_b
) {
    if (impl->instances.size() >= impl->max_instances) {
        if (!impl->max_instances_warning_shown) {
            OPTIX_LOG(ERROR) << "[OptiX][Cylinder] Maximum instances (" << impl->max_instances << ") reached" << std::endl;
            impl->max_instances_warning_shown = true;
        }
        return -1;
    }

    // Each cylinder has unique geometry, so create a unique GAS
    // Calculate AABB that bounds the cylinder
    float min_x = fminf(p0_x, p1_x) - radius;
    float min_y = fminf(p0_y, p1_y) - radius;
    float min_z = fminf(p0_z, p1_z) - radius;
    float max_x = fmaxf(p0_x, p1_x) + radius;
    float max_y = fmaxf(p0_y, p1_y) + radius;
    float max_z = fmaxf(p0_z, p1_z) + radius;

    OptixAabb aabb;
    aabb.minX = min_x;
    aabb.minY = min_y;
    aabb.minZ = min_z;
    aabb.maxX = max_x;
    aabb.maxY = max_y;
    aabb.maxZ = max_z;

    // Validate AABB
    if (!std::isfinite(aabb.minX) || !std::isfinite(aabb.minY) || !std::isfinite(aabb.minZ) ||
        !std::isfinite(aabb.maxX) || !std::isfinite(aabb.maxY) || !std::isfinite(aabb.maxZ) ||
        aabb.minX > aabb.maxX || aabb.minY > aabb.maxY || aabb.minZ > aabb.maxZ) {
        OPTIX_LOG(ERROR) << "[OptiX][Cylinder] Invalid AABB: "
                  << "min=(" << aabb.minX << "," << aabb.minY << "," << aabb.minZ << "), "
                  << "max=(" << aabb.maxX << "," << aabb.maxY << "," << aabb.maxZ << ")" << std::endl;
        return -1;
    }

    OptixAccelBuildOptions accel_options = {};
    // ALLOW_UPDATE: updateCylinderInstances refits this GAS in place (interactive 4D rotation
    // of edge-rendered objects); its flags must match these.
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptiXContext::GASBuildResult result = impl->optix_context.buildCustomPrimitiveGAS(
        aabb,
        accel_options
    );

    // Validate cylinder parameters
    if (!std::isfinite(p0_x) || !std::isfinite(p0_y) || !std::isfinite(p0_z) ||
        !std::isfinite(p1_x) || !std::isfinite(p1_y) || !std::isfinite(p1_z) ||
        !std::isfinite(radius) || radius <= 0.0f) {
        OPTIX_LOG(ERROR) << "[OptiX][Cylinder] Invalid cylinder parameters: "
                  << "p0=(" << p0_x << "," << p0_y << "," << p0_z << "), "
                  << "p1=(" << p1_x << "," << p1_y << "," << p1_z << "), "
                  << "radius=" << radius << std::endl;
        return -1;
    }

    // Store CylinderData in host-side vector (will be uploaded to GPU before render)
    CylinderData cyl_data;
    cyl_data.p0[0] = p0_x;
    cyl_data.p0[1] = p0_y;
    cyl_data.p0[2] = p0_z;
    cyl_data.radius = radius;
    cyl_data.p1[0] = p1_x;
    cyl_data.p1[1] = p1_y;
    cyl_data.p1[2] = p1_z;
    cyl_data.padding = 0.0f;

    int cylinder_index = static_cast<int>(impl->cylinder_data.size());
    impl->cylinder_data.push_back(cyl_data);

    // Store GAS data in tracking vector for proper cleanup
    Impl::GASData gas_data;
    gas_data.handle = result.handle;
    gas_data.gas_buffer = result.gas_buffer;
    gas_data.aabb_buffer = result.aabb_buffer;  // Must free the AABB buffer allocated by buildCustomPrimitiveGAS
    impl->cylinder_gas_buffers.push_back(gas_data);

    // Create instance
    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_CYLINDER;
    inst.gas_handle = gas_data.handle;

    // Cylinders use identity transform since geometry is already positioned via p0/p1
    const float identity_transform[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    };
    std::memcpy(inst.transform, identity_transform, 12 * sizeof(float));

    inst.color[0] = r;
    inst.color[1] = g;
    inst.color[2] = b;
    inst.color[3] = a;
    inst.ior = ior;
    inst.roughness = roughness;
    inst.metallic = metallic;
    inst.specular = specular;
    inst.emission = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = cylinder_index;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = -1;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active = true;
    inst.mesh_index = SIZE_MAX;  // Not a triangle mesh instance

    int instanceId = static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);

    impl->ias_dirty = true;

    // Force pipeline rebuild when entering IAS mode for first time
    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

void OptiXWrapper::removeInstance(int instanceId) {
    if (instanceId < 0 || instanceId >= static_cast<int>(impl->instances.size())) {
        OPTIX_LOG(ERROR) << "[OptiX] Invalid instance ID: " << instanceId << std::endl;
        return;
    }

    impl->instances[instanceId].active = false;
    impl->ias_dirty = true;
}

int OptiXWrapper::addConeInstance(
    float apex_x, float apex_y, float apex_z,
    float base_x, float base_y, float base_z,
    float radius,
    float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    float film_thickness, float cauchy_a, float cauchy_b
) {
    if (impl->instances.size() >= impl->max_instances) {
        if (!impl->max_instances_warning_shown) {
            OPTIX_LOG(ERROR) << "[OptiX][Cone] Maximum instances (" << impl->max_instances << ") reached" << std::endl;
            impl->max_instances_warning_shown = true;
        }
        return -1;
    }

    // Validate cone parameters
    if (!std::isfinite(apex_x) || !std::isfinite(apex_y) || !std::isfinite(apex_z) ||
        !std::isfinite(base_x) || !std::isfinite(base_y) || !std::isfinite(base_z) ||
        !std::isfinite(radius) || radius <= 0.0f) {
        OPTIX_LOG(ERROR) << "[OptiX][Cone] Invalid cone parameters: "
                  << "apex=(" << apex_x << "," << apex_y << "," << apex_z << "), "
                  << "base=(" << base_x << "," << base_y << "," << base_z << "), "
                  << "radius=" << radius << std::endl;
        return -1;
    }

    // AABB: union of apex point and base disk padded by radius
    OptixAabb aabb;
    aabb.minX = fminf(apex_x, base_x - radius);
    aabb.minY = fminf(apex_y, base_y - radius);
    aabb.minZ = fminf(apex_z, base_z - radius);
    aabb.maxX = fmaxf(apex_x, base_x + radius);
    aabb.maxY = fmaxf(apex_y, base_y + radius);
    aabb.maxZ = fmaxf(apex_z, base_z + radius);

    if (!std::isfinite(aabb.minX) || !std::isfinite(aabb.maxX) ||
        aabb.minX > aabb.maxX || aabb.minY > aabb.maxY || aabb.minZ > aabb.maxZ) {
        OPTIX_LOG(ERROR) << "[OptiX][Cone] Invalid AABB" << std::endl;
        return -1;
    }

    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptiXContext::GASBuildResult result = impl->optix_context.buildCustomPrimitiveGAS(aabb, accel_options);

    ConeData cone_data_entry;
    cone_data_entry.apex[0] = apex_x;
    cone_data_entry.apex[1] = apex_y;
    cone_data_entry.apex[2] = apex_z;
    cone_data_entry.radius  = radius;
    cone_data_entry.base[0] = base_x;
    cone_data_entry.base[1] = base_y;
    cone_data_entry.base[2] = base_z;
    cone_data_entry.padding = 0.0f;

    int cone_index = static_cast<int>(impl->cone_data.size());
    impl->cone_data.push_back(cone_data_entry);

    Impl::GASData gas_data;
    gas_data.handle      = result.handle;
    gas_data.gas_buffer  = result.gas_buffer;
    gas_data.aabb_buffer = result.aabb_buffer;
    impl->cone_gas_buffers.push_back(gas_data);

    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_CONE;
    inst.gas_handle    = gas_data.handle;

    const float identity_transform[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    };
    std::memcpy(inst.transform, identity_transform, 12 * sizeof(float));

    inst.color[0]      = r;
    inst.color[1]      = g;
    inst.color[2]      = b;
    inst.color[3]      = a;
    inst.ior           = ior;
    inst.roughness     = roughness;
    inst.metallic      = metallic;
    inst.specular      = specular;
    inst.emission      = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = cone_index;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = -1;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active        = true;
    inst.mesh_index    = SIZE_MAX;

    int instanceId = static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);

    impl->ias_dirty = true;

    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

int OptiXWrapper::addCurveInstance(
    const float* points,
    const float* widths,
    unsigned int num_points,
    float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    float film_thickness, float cauchy_a, float cauchy_b
) {
    if (impl->instances.size() >= impl->max_instances) {
        if (!impl->max_instances_warning_shown) {
            OPTIX_LOG(ERROR) << "[OptiX][Curve] Maximum instances (" << impl->max_instances
                      << ") reached" << std::endl;
            impl->max_instances_warning_shown = true;
        }
        return -1;
    }

    if (points == nullptr || widths == nullptr || num_points < 4) {
        OPTIX_LOG(ERROR) << "[OptiX][Curve] Invalid curve buffers or point count" << std::endl;
        return -1;
    }

    for (unsigned int i = 0; i < num_points; ++i) {
        const float x = points[i * 3 + 0];
        const float y = points[i * 3 + 1];
        const float z = points[i * 3 + 2];
        const float width = widths[i];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)
                || !std::isfinite(width) || width <= 0.0f) {
            OPTIX_LOG(ERROR) << "[OptiX][Curve] Non-finite point or non-positive width at index "
                      << i << std::endl;
            return -1;
        }
    }

    const unsigned int num_segments = num_points - 3;
    std::vector<unsigned int> segment_indices(num_segments);
    for (unsigned int i = 0; i < num_segments; ++i) {
        segment_indices[i] = i;
    }

    Impl::CurveGPUData curve_gpu;
    auto free_curve_gpu = [](Impl::CurveGPUData& gpu) {
        if (gpu.gas.gas_buffer) {
            cudaFree(reinterpret_cast<void*>(gpu.gas.gas_buffer));
            gpu.gas.gas_buffer = 0;
        }
        if (gpu.d_points) {
            cudaFree(reinterpret_cast<void*>(gpu.d_points));
            gpu.d_points = 0;
        }
        if (gpu.d_widths) {
            cudaFree(reinterpret_cast<void*>(gpu.d_widths));
            gpu.d_widths = 0;
        }
        if (gpu.d_segment_indices) {
            cudaFree(reinterpret_cast<void*>(gpu.d_segment_indices));
            gpu.d_segment_indices = 0;
        }
    };

    size_t points_size = static_cast<size_t>(num_points) * 3 * sizeof(float);
    size_t widths_size = static_cast<size_t>(num_points) * sizeof(float);
    size_t indices_size = static_cast<size_t>(num_segments) * sizeof(unsigned int);

    try {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&curve_gpu.d_points), points_size));
        CUDA_CHECK(cudaMemcpy(
            reinterpret_cast<void*>(curve_gpu.d_points),
            points,
            points_size,
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&curve_gpu.d_widths), widths_size));
        CUDA_CHECK(cudaMemcpy(
            reinterpret_cast<void*>(curve_gpu.d_widths),
            widths,
            widths_size,
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&curve_gpu.d_segment_indices),
            indices_size
        ));
        CUDA_CHECK(cudaMemcpy(
            reinterpret_cast<void*>(curve_gpu.d_segment_indices),
            segment_indices.data(),
            indices_size,
            cudaMemcpyHostToDevice
        ));

        OptixAccelBuildOptions accel_options = {};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptiXContext::GASBuildResult result = impl->optix_context.buildCurveGAS(
            curve_gpu.d_points,
            num_points,
            curve_gpu.d_widths,
            curve_gpu.d_segment_indices,
            num_segments,
            accel_options
        );

        curve_gpu.gas.handle = result.handle;
        curve_gpu.gas.gas_buffer = result.gas_buffer;
        curve_gpu.gas.aabb_buffer = result.aabb_buffer;
    } catch (...) {
        free_curve_gpu(curve_gpu);
        throw;
    }

    CurveData curve_entry;
    curve_entry.points = reinterpret_cast<float*>(curve_gpu.d_points);
    curve_entry.widths = reinterpret_cast<float*>(curve_gpu.d_widths);
    curve_entry.num_points = num_points;
    curve_entry.num_segments = num_segments;

    int curve_index = static_cast<int>(impl->curve_data.size());
    impl->curve_data.push_back(curve_entry);
    impl->curve_gpu_buffers.push_back(curve_gpu);

    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_CURVE;
    inst.gas_handle = curve_gpu.gas.handle;

    const float identity_transform[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    };
    std::memcpy(inst.transform, identity_transform, 12 * sizeof(float));

    inst.color[0] = r;
    inst.color[1] = g;
    inst.color[2] = b;
    inst.color[3] = a;
    inst.ior = ior;
    inst.roughness = roughness;
    inst.metallic = metallic;
    inst.specular = specular;
    inst.emission = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = curve_index;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = -1;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active = true;
    inst.mesh_index = SIZE_MAX;

    int instanceId = static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);

    impl->ias_dirty = true;

    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

int OptiXWrapper::addPlaneInstance(
    float normal_x, float normal_y, float normal_z,
    float distance,
    float r, float g, float b, float a, float ior,
    float roughness, float metallic, float specular, float emission,
    float film_thickness, float cauchy_a, float cauchy_b,
    float r2, float g2, float b2,
    int solid_color, float checker_size
) {
    if (impl->instances.size() >= impl->max_instances) {
        if (!impl->max_instances_warning_shown) {
            OPTIX_LOG(ERROR) << "[OptiX][Plane] Maximum instances (" << impl->max_instances << ") reached" << std::endl;
            impl->max_instances_warning_shown = true;
        }
        return -1;
    }

    if (!std::isfinite(normal_x) || !std::isfinite(normal_y) || !std::isfinite(normal_z) ||
        !std::isfinite(distance)) {
        OPTIX_LOG(ERROR) << "[OptiX][Plane] Invalid plane parameters: "
                  << "normal=(" << normal_x << "," << normal_y << "," << normal_z << "), "
                  << "distance=" << distance << std::endl;
        return -1;
    }

    // Normalize the normal
    float len = sqrtf(normal_x * normal_x + normal_y * normal_y + normal_z * normal_z);
    if (len < 1e-8f) {
        OPTIX_LOG(ERROR) << "[OptiX][Plane] Zero-length normal vector" << std::endl;
        return -1;
    }
    float nx = normal_x / len;
    float ny = normal_y / len;
    float nz = normal_z / len;
    float nd = distance / len;

    // Large AABB covering the entire rendering volume.
    // Planes are infinite, so the AABB must cover all rays that might hit the plane.
    // A cube centered on the plane's closest point to origin, extending 1000 units.
    float cx = nd * nx;
    float cy = nd * ny;
    float cz = nd * nz;

    OptixAabb aabb;
    aabb.minX = cx - 1000.0f;
    aabb.minY = cy - 1000.0f;
    aabb.minZ = cz - 1000.0f;
    aabb.maxX = cx + 1000.0f;
    aabb.maxY = cy + 1000.0f;
    aabb.maxZ = cz + 1000.0f;

    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptiXContext::GASBuildResult result = impl->optix_context.buildCustomPrimitiveGAS(aabb, accel_options);

    PlaneData plane_entry;
    plane_entry.normal[0]    = nx;
    plane_entry.normal[1]    = ny;
    plane_entry.normal[2]    = nz;
    plane_entry.distance     = nd;
    plane_entry.color1[0]    = r;
    plane_entry.color1[1]    = g;
    plane_entry.color1[2]    = b;
    plane_entry.checker_size = checker_size;
    plane_entry.color2[0]    = r2;
    plane_entry.color2[1]    = g2;
    plane_entry.color2[2]    = b2;
    plane_entry.solid_color  = solid_color;

    int plane_index = static_cast<int>(impl->plane_data.size());
    impl->plane_data.push_back(plane_entry);

    Impl::GASData gas_data;
    gas_data.handle      = result.handle;
    gas_data.gas_buffer  = result.gas_buffer;
    gas_data.aabb_buffer = result.aabb_buffer;
    impl->plane_gas_buffers.push_back(gas_data);

    Impl::ObjectInstance inst;
    inst.geometry_type = GEOMETRY_TYPE_PLANE;
    inst.gas_handle    = gas_data.handle;

    const float identity_transform[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    };
    std::memcpy(inst.transform, identity_transform, 12 * sizeof(float));

    inst.color[0]      = r;
    inst.color[1]      = g;
    inst.color[2]      = b;
    inst.color[3]      = a;
    inst.ior           = ior;
    inst.roughness     = roughness;
    inst.metallic      = metallic;
    inst.specular      = specular;
    inst.emission      = emission;
    inst.film_thickness = film_thickness;
    inst.cauchy_a = cauchy_a;
    inst.cauchy_b = cauchy_b;
    inst.geometry_data_index = plane_index;
    inst.procedural_type = 0;
    inst.procedural_scale = 1.0f;
    inst.normal_texture_index = -1;
    inst.roughness_texture_index = -1;
    inst.image_texture_index = -1;
    inst.metallic_texture_index = -1;
    inst.ao_texture_index = -1;
    inst.height_texture_index = -1;
    inst.active        = true;
    inst.mesh_index    = SIZE_MAX;

    int instanceId = static_cast<int>(impl->instances.size());
    impl->instances.push_back(inst);

    impl->ias_dirty = true;

    if (!impl->use_ias) {
        impl->pipeline_built = false;
    }
    impl->use_ias = true;

    return instanceId;
}

namespace {
// Sprint 36 A5: names which buffer failed to free, instead of clearAllInstances's former
// end-of-function cudaGetLastError() check — that could only report that *something* among
// ~30 frees failed, not which, which is exactly the ambiguity that let the CR-5 double-free
// (2026-08-01) surface as a single generic "invalid argument" instead of naming the aliased
// buffer.
void freeChecked(void* ptr, const char* label) {
    if (!ptr) return;
    cudaError_t err = cudaFree(ptr);
    if (err != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiXWrapper::clearAllInstances] cudaFree(" << label << ") failed: "
                          << cudaGetErrorString(err) << std::endl;
    }
}
}  // namespace

void OptiXWrapper::clearAllInstances() {
    impl->instances.clear();
    impl->custom_geometry_blobs.clear();  // Task 1.1c
    impl->ias_dirty = true;
    impl->use_ias = false;
    impl->max_instances_warning_shown = false;

    // Free IAS buffers
    freeChecked(reinterpret_cast<void*>(impl->d_ias_output_buffer), "d_ias_output_buffer");
    impl->d_ias_output_buffer = 0;
    freeChecked(reinterpret_cast<void*>(impl->d_instances_buffer), "d_instances_buffer");
    impl->d_instances_buffer = 0;
    freeChecked(reinterpret_cast<void*>(impl->d_instance_materials), "d_instance_materials");
    impl->d_instance_materials = 0;
    freeChecked(reinterpret_cast<void*>(impl->d_custom_geometry_data), "d_custom_geometry_data");  // Task 1.1c
    impl->d_custom_geometry_data = 0;
    impl->custom_geometry_stride = 0;
    impl->ias_handle = 0;

    // Clear per-geometry-kind device data. CR-2: reset last_*_count here (not only in dispose)
    // — otherwise a clear → re-add of the same count skips the re-upload branch in render() and
    // leaves params.*_data == nullptr with a non-zero count → illegal address in the
    // intersection shader.
    auto clearGeometryBuffer = [](auto& dataVec, CUdeviceptr& dPtr, const char* label, auto& lastCount) {
        dataVec.clear();
        freeChecked(reinterpret_cast<void*>(dPtr), label);
        dPtr = 0;
        lastCount = 0;
    };
    clearGeometryBuffer(impl->cylinder_data, impl->d_cylinder_data, "d_cylinder_data", impl->last_cylinder_count);
    clearGeometryBuffer(impl->cone_data, impl->d_cone_data, "d_cone_data", impl->last_cone_count);
    clearGeometryBuffer(impl->plane_data, impl->d_plane_data, "d_plane_data", impl->last_plane_count);
    clearGeometryBuffer(impl->curve_data, impl->d_curve_data, "d_curve_data", impl->last_curve_count);


    // CRITICAL: Synchronize CUDA before freeing GAS buffers
    // The IAS may still have pending GPU operations referencing these buffers
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        OPTIX_LOG(ERROR) << "[OptiXWrapper::clearAllInstances] CUDA sync error before GAS cleanup: " << cudaGetErrorString(sync_err) << std::endl;
    }

    // Free cylinder GAS buffers
    for (const auto& gas : impl->cylinder_gas_buffers) {
        freeChecked(reinterpret_cast<void*>(gas.gas_buffer), "cylinder_gas_buffers[].gas_buffer");
        freeChecked(reinterpret_cast<void*>(gas.aabb_buffer), "cylinder_gas_buffers[].aabb_buffer");
    }
    impl->cylinder_gas_buffers.clear();

    // Free cone GAS buffers
    for (const auto& gas : impl->cone_gas_buffers) {
        freeChecked(reinterpret_cast<void*>(gas.gas_buffer), "cone_gas_buffers[].gas_buffer");
        freeChecked(reinterpret_cast<void*>(gas.aabb_buffer), "cone_gas_buffers[].aabb_buffer");
    }
    impl->cone_gas_buffers.clear();

    // Free plane GAS buffers
    for (const auto& gas : impl->plane_gas_buffers) {
        freeChecked(reinterpret_cast<void*>(gas.gas_buffer), "plane_gas_buffers[].gas_buffer");
        freeChecked(reinterpret_cast<void*>(gas.aabb_buffer), "plane_gas_buffers[].aabb_buffer");
    }
    impl->plane_gas_buffers.clear();

    // Free curve device buffers and GAS buffers
    for (const auto& curve : impl->curve_gpu_buffers) {
        freeChecked(reinterpret_cast<void*>(curve.gas.gas_buffer), "curve_gpu_buffers[].gas.gas_buffer");
        freeChecked(reinterpret_cast<void*>(curve.gas.aabb_buffer), "curve_gpu_buffers[].gas.aabb_buffer");
        freeChecked(reinterpret_cast<void*>(curve.d_points), "curve_gpu_buffers[].d_points");
        freeChecked(reinterpret_cast<void*>(curve.d_widths), "curve_gpu_buffers[].d_widths");
        freeChecked(reinterpret_cast<void*>(curve.d_segment_indices), "curve_gpu_buffers[].d_segment_indices");
    }
    impl->curve_gpu_buffers.clear();


    // Free recursive-IAS sponge sub-IAS buffers (Sprint 18.4)
    for (const auto& sub : impl->sub_ias_buffers) {
        freeChecked(reinterpret_cast<void*>(sub.d_output_buffer), "sub_ias_buffers[].d_output_buffer");
        freeChecked(reinterpret_cast<void*>(sub.d_instances_buffer), "sub_ias_buffers[].d_instances_buffer");
    }
    impl->sub_ias_buffers.clear();

    // Free the sub-IASes of nested instances (lene/menger#210), live and retired
    for (auto& nested : impl->nested_instances) releaseIASBuffers(nested.sub_ias);
    impl->nested_instances.clear();
    releaseIASBuffers(impl->retired_sub_ias);

    // Free triangle mesh GPU resources
    for (const auto& mesh : impl->triangle_meshes) {
        freeChecked(reinterpret_cast<void*>(mesh.d_vertices), "triangle_meshes[].d_vertices");
        freeChecked(reinterpret_cast<void*>(mesh.d_indices), "triangle_meshes[].d_indices");
        freeChecked(reinterpret_cast<void*>(mesh.d_gas_output_buffer), "triangle_meshes[].d_gas_output_buffer");
        // Resident 4D-projection buffers of a setProjectedMesh mesh, as in clearTriangleMesh.
        // Missing here, every rebuild of an animated 4D scene leaked them (menger usability
        // review 2026-09, F34).
        freeChecked(reinterpret_cast<void*>(mesh.projection4d.d_quads_4d), "triangle_meshes[].projection4d.d_quads_4d");
        freeChecked(reinterpret_cast<void*>(mesh.projection4d.d_uvs), "triangle_meshes[].projection4d.d_uvs");
    }
    impl->triangle_meshes.clear();

    // CR-5(a)/(b): free the GAS buffers the registry OWNS (the cached unit-sphere GAS) before
    // clearing it. Previously the map was cleared without freeing, and dispose()'s
    // freeGASBuffers ran AFTER this on the already-empty map — so these buffers leaked on
    // every scene reload and on dispose (freed on no path).
    //
    // The registry must contain ONLY shared/cached GAS keyed by a real GeometryType. Cylinder,
    // cone, plane and curve GAS are owned by their per-type vectors (freed above). CR-5 shipped
    // while those four ALSO wrote an alias here under a negative per-instance key, so each of
    // their buffers was freed twice — the second cudaFree returned cudaErrorInvalidValue and
    // surfaced as "CUDA error after cleanup: invalid argument" on every teardown. Those aliases
    // were write-only (never read back) and are gone; do not reintroduce a per-instance key
    // here. One owner per buffer — GpuLeakSuite covers all five kinds.
    for (const auto& entry : impl->gas_registry) {
        freeChecked(reinterpret_cast<void*>(entry.second.gas_buffer), "gas_registry[].gas_buffer");
        freeChecked(reinterpret_cast<void*>(entry.second.aabb_buffer), "gas_registry[].aabb_buffer");
    }
    impl->gas_registry.clear();

    // Custom-geometry instances each own a per-instance GAS (see
    // custom_geometry_gas_registry's declaration comment) -- a separate map from
    // gas_registry above, so free it separately. Same one-owner-per-buffer rule applies.
    for (const auto& [instanceIdKey, gasData] : impl->custom_geometry_gas_registry) {
        // CUdeviceptr is an integer handle; cudaFree needs void* -- reinterpret_cast is
        // the only conversion that applies, and is this file's established idiom for every
        // other GAS/device-buffer free site (e.g. the gas_registry loop just above).
        freeChecked(reinterpret_cast<void*>(gasData.gas_buffer),  // NOSONAR
            "custom_geometry_gas_registry[].gas_buffer");
        freeChecked(reinterpret_cast<void*>(gasData.aabb_buffer),  // NOSONAR
            "custom_geometry_gas_registry[].aabb_buffer");
    }
    impl->custom_geometry_gas_registry.clear();
}

int OptiXWrapper::getInstanceCount() const {
    int count = 0;
    for (const auto& inst : impl->instances) {
        if (inst.active) ++count;
    }
    return count;
}

bool OptiXWrapper::isIASMode() const {
    return impl->use_ias;
}

void OptiXWrapper::setIASMode(bool enabled) {
    if (enabled != impl->use_ias) {
        impl->use_ias = enabled;
        impl->ias_dirty = enabled;  // Need to rebuild IAS if enabling
        impl->pipeline_built = false;  // Need to rebuild pipeline
    }
}

int OptiXWrapper::uploadTexture(
    const char* name,
    const unsigned char* image_data,
    unsigned int width,
    unsigned int height
) {
    // Check if texture already exists
    auto it = impl->texture_name_to_index.find(name);
    if (it != impl->texture_name_to_index.end()) {
        return it->second;  // Return existing index
    }

    if (impl->textures.size() >= MAX_TEXTURES) {
        OPTIX_LOG(ERROR) << "[OptiX] Maximum textures (" << MAX_TEXTURES << ") reached" << std::endl;
        return -1;
    }

    try {
        // Create CUDA array for texture storage
        cudaChannelFormatDesc channel_desc = cudaCreateChannelDesc<uchar4>();
        cudaArray_t cuda_array;
        CUDA_CHECK(cudaMallocArray(&cuda_array, &channel_desc, width, height));

        // Track cuda_array immediately so releaseTextures() cleans it up even on later failure
        int index = static_cast<int>(impl->textures.size());
        impl->textures.push_back({cuda_array, 0, width, height, RGBA8_BYTES_PER_PIXEL});

        // Copy image data to CUDA array
        CUDA_CHECK(cudaMemcpy2DToArray(
            cuda_array, 0, 0,
            image_data,
            static_cast<size_t>(width) * RGBA8_BYTES_PER_PIXEL,  // Source pitch (bytes per row)
            static_cast<size_t>(width) * RGBA8_BYTES_PER_PIXEL,  // Width in bytes
            height,
            cudaMemcpyHostToDevice
        ));

        // Create texture object with linear filtering and wrap addressing
        cudaResourceDesc res_desc = {};
        res_desc.resType = cudaResourceTypeArray;
        res_desc.res.array.array = cuda_array;

        cudaTextureDesc tex_desc = {};
        tex_desc.addressMode[0] = cudaAddressModeWrap;
        tex_desc.addressMode[1] = cudaAddressModeWrap;
        tex_desc.filterMode = cudaFilterModeLinear;
        tex_desc.readMode = cudaReadModeNormalizedFloat;
        tex_desc.normalizedCoords = 1;

        cudaTextureObject_t texture_obj;
        CUDA_CHECK(cudaCreateTextureObject(&texture_obj, &res_desc, &tex_desc, nullptr));
        impl->textures.back().texture_obj = texture_obj;
        impl->texture_name_to_index[name] = index;

        return index;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[OptiX] Texture upload failed: " << e.what() << std::endl;
        return -1;
    }
}

int OptiXWrapper::uploadTextureFloat(
    const char* name,
    const float* float_rgba,
    unsigned int width,
    unsigned int height
) {
    auto it = impl->texture_name_to_index.find(name);
    if (it != impl->texture_name_to_index.end()) {
        return it->second;
    }

    if (impl->textures.size() >= MAX_TEXTURES) {
        OPTIX_LOG(ERROR) << "[OptiX] Maximum textures (" << MAX_TEXTURES << ") reached" << std::endl;
        return -1;
    }

    try {
        cudaChannelFormatDesc channel_desc =
            cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
        cudaArray_t cuda_array;
        CUDA_CHECK(cudaMallocArray(&cuda_array, &channel_desc, width, height));

        // Track cuda_array immediately so releaseTextures() cleans it up even on later failure
        int index = static_cast<int>(impl->textures.size());
        impl->textures.push_back({cuda_array, 0, width, height, FLOAT_RGBA_BYTES_PER_PIXEL});

        CUDA_CHECK(cudaMemcpy2DToArray(
            cuda_array, 0, 0,
            float_rgba,
            width * FLOAT_RGBA_BYTES_PER_PIXEL,
            width * FLOAT_RGBA_BYTES_PER_PIXEL,
            height,
            cudaMemcpyHostToDevice
        ));

        cudaResourceDesc res_desc = {};
        res_desc.resType = cudaResourceTypeArray;
        res_desc.res.array.array = cuda_array;

        cudaTextureDesc tex_desc = {};
        tex_desc.addressMode[0] = cudaAddressModeWrap;
        tex_desc.addressMode[1] = cudaAddressModeWrap;
        tex_desc.filterMode = cudaFilterModeLinear;
        tex_desc.readMode = cudaReadModeElementType;  // Return raw float values, not normalized
        tex_desc.normalizedCoords = 1;

        cudaTextureObject_t texture_obj;
        CUDA_CHECK(cudaCreateTextureObject(&texture_obj, &res_desc, &tex_desc, nullptr));
        impl->textures.back().texture_obj = texture_obj;
        impl->texture_name_to_index[name] = index;

        return index;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[OptiX] HDR texture upload failed: " << e.what() << std::endl;
        return -1;
    }
}

int OptiXWrapper::uploadTextureFromFile(const char* path) {
    const char* ext = strrchr(path, '.');
    int w = 0, h = 0, c = 0;

    if (ext && strcasecmp(ext, ".hdr") == 0) {
        std::string error;
        auto image = loadHdr(path, error);
        if (!image) {
            OPTIX_LOG(ERROR) << "[OptiX] Failed to load HDR texture '" << path
                      << "': " << error << std::endl;
            return -1;
        }
        int idx = uploadTextureFloat(path, image->rgba.get(),
                                     static_cast<unsigned int>(image->width),
                                     static_cast<unsigned int>(image->height));
        impl->computeAndUploadEnvMapCDF(image->rgba.get(), image->width, image->height, idx);
        return idx;
    }

    unsigned char* data = stbi_load(path, &w, &h, &c, 4);
    if (!data) {
        OPTIX_LOG(ERROR) << "[OptiX] Failed to load texture '" << path
                  << "': " << stbi_failure_reason() << std::endl;
        return -1;
    }
    int idx = uploadTexture(path, data, static_cast<unsigned int>(w), static_cast<unsigned int>(h));
    stbi_image_free(data);
    return idx;
}

int OptiXWrapper::updateTexture(
    int textureIndex,
    const unsigned char* image_data,
    unsigned int width,
    unsigned int height
) {
    if (textureIndex < 0 || textureIndex >= static_cast<int>(impl->textures.size())) {
        OPTIX_LOG(ERROR) << "[OptiX] Invalid texture index for update: "
                  << textureIndex << std::endl;
        return -1;
    }

    if (image_data == nullptr) {
        OPTIX_LOG(ERROR) << "[OptiX] Texture update image data must not be null" << std::endl;
        return -1;
    }

    TextureData& texture = impl->textures[textureIndex];
    if (texture.cuda_array == nullptr || texture.texture_obj == 0) {
        OPTIX_LOG(ERROR) << "[OptiX] Texture slot " << textureIndex
                  << " is not initialized" << std::endl;
        return -1;
    }

    if (texture.width != width || texture.height != height) {
        OPTIX_LOG(ERROR) << "[OptiX] Texture update dimensions mismatch for slot "
                  << textureIndex << ": expected " << texture.width << "x"
                  << texture.height << ", got " << width << "x" << height
                  << std::endl;
        return -1;
    }

    if (texture.bytes_per_pixel != RGBA8_BYTES_PER_PIXEL) {
        OPTIX_LOG(ERROR) << "[OptiX] Texture update only supports RGBA8 slots; slot "
                  << textureIndex << " has " << texture.bytes_per_pixel
                  << " bytes per pixel" << std::endl;
        return -1;
    }

    try {
        CUDA_CHECK(cudaMemcpy2DToArray(
            texture.cuda_array, 0, 0,
            image_data,
            width * RGBA8_BYTES_PER_PIXEL,
            width * RGBA8_BYTES_PER_PIXEL,
            height,
            cudaMemcpyHostToDevice
        ));
        return 0;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[OptiX] Texture update failed: " << e.what() << std::endl;
        return -1;
    }
}

// ---------------------------------------------------------------------------
// IBL CDF helpers
// ---------------------------------------------------------------------------

// Upload a 1D float array as a point-sampled CUDA texture.
// Appends the cudaArray to arrays for later cleanup.
static cudaTextureObject_t uploadFloat1DTex(
    std::vector<cudaArray_t>& arrays, const float* data, int n) {
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    cudaArray_t arr = nullptr;
    CUDA_CHECK(cudaMallocArray(&arr, &fmt, n));
    // Track immediately so releaseCDFTextures() frees arr even if a later step throws
    arrays.push_back(arr);
    CUDA_CHECK(cudaMemcpy2DToArray(arr, 0, 0, data, n * sizeof(float),
                                   n * sizeof(float), 1,
                                   cudaMemcpyHostToDevice));

    cudaResourceDesc rd{};
    rd.resType         = cudaResourceTypeArray;
    rd.res.array.array = arr;

    cudaTextureDesc td{};
    td.addressMode[0]   = cudaAddressModeClamp;
    td.filterMode       = cudaFilterModePoint;
    td.readMode         = cudaReadModeElementType;
    td.normalizedCoords = 0;

    cudaTextureObject_t tex = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));
    return tex;
}

// Upload a width×height float array as a 2D point-sampled CUDA texture.
// Appends the cudaArray to arrays for later cleanup.
static cudaTextureObject_t uploadFloat2DTex(
    std::vector<cudaArray_t>& arrays, const float* data, int width, int height) {
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    cudaArray_t arr = nullptr;
    CUDA_CHECK(cudaMallocArray(&arr, &fmt, width, height));
    // Track immediately so releaseCDFTextures() frees arr even if a later step throws
    arrays.push_back(arr);
    CUDA_CHECK(cudaMemcpy2DToArray(arr, 0, 0, data, width * sizeof(float),
                                   width * sizeof(float), height,
                                   cudaMemcpyHostToDevice));

    cudaResourceDesc rd{};
    rd.resType         = cudaResourceTypeArray;
    rd.res.array.array = arr;

    cudaTextureDesc td{};
    td.addressMode[0]   = cudaAddressModeClamp;
    td.addressMode[1]   = cudaAddressModeClamp;
    td.filterMode       = cudaFilterModePoint;
    td.readMode         = cudaReadModeElementType;
    td.normalizedCoords = 0;

    cudaTextureObject_t tex = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));
    return tex;
}

void OptiXWrapper::Impl::releaseCDFTextures() {
    auto destroy = [](cudaTextureObject_t& t) {
        if (t) { cudaDestroyTextureObject(t); t = 0; }
    };
    destroy(m_env_cdf_marginal);
    destroy(m_env_cdf_cond);
    destroy(m_env_pdf);
    for (cudaArray_t arr : m_cdf_arrays)
        if (arr) cudaFreeArray(arr);
    m_cdf_arrays.clear();
    m_env_width  = 0;
    m_env_height = 0;
}

void OptiXWrapper::Impl::computeAndUploadEnvMapCDF(
    const float* rgba, int width, int height, int texture) {
    // The sun-excluded texels are black for the sampler: it never draws them and the other
    // strategy's radiance for them is zero too (helpers.cu), so the MIS weights stay consistent.
    const EnvMapCDFData cdf = computeEnvMapCDF(rgba, width, height, config.getIBLSunExclusion());

    releaseCDFTextures();

    m_env_cdf_marginal = uploadFloat1DTex(m_cdf_arrays, cdf.marg_cdf.data(), height);
    m_env_cdf_cond     = uploadFloat2DTex(m_cdf_arrays, cdf.cond_cdf.data(), width, height);
    m_env_pdf          = uploadFloat2DTex(m_cdf_arrays, cdf.pdf.data(),      width, height);
    m_env_width        = width;
    m_env_height       = height;
    m_env_texture      = texture;
}

// The sampling tables are built from the env texture on the device, read back for the rebuild, so
// no host copy of the env map (537 MB at 8k) is kept between renders.
void OptiXWrapper::Impl::rebuildEnvMapCDF() {
    if (m_env_texture < 0 || m_env_texture >= static_cast<int>(textures.size())) return;
    const TextureData& tex = textures[static_cast<size_t>(m_env_texture)];
    if (tex.cuda_array == nullptr) return;
    const size_t row_bytes = static_cast<size_t>(tex.width) * FLOAT_RGBA_BYTES_PER_PIXEL;
    std::vector<float> rgba(static_cast<size_t>(tex.width) * tex.height * 4);
    CUDA_CHECK(cudaMemcpy2DFromArray(rgba.data(), row_bytes, tex.cuda_array, 0, 0, row_bytes,
                                     tex.height, cudaMemcpyDeviceToHost));
    computeAndUploadEnvMapCDF(rgba.data(), static_cast<int>(tex.width),
                              static_cast<int>(tex.height), m_env_texture);
}

template <typename Change>
void OptiXWrapper::Impl::changeSunExclusion(Change change) {
    const EnvExclusionCone before = config.getIBLSunExclusion();
    change(config);
    if (before == config.getIBLSunExclusion()) return;
    try {
        rebuildEnvMapCDF();
    } catch (...) {
        config.setIBLSunExclusion(before);
        throw;
    }
}

void OptiXWrapper::releaseTextures() {
    for (auto& tex : impl->textures) {
        if (tex.texture_obj) {
            cudaDestroyTextureObject(tex.texture_obj);
        }
        if (tex.cuda_array) {
            cudaFreeArray(tex.cuda_array);
        }
    }
    impl->textures.clear();
    impl->texture_name_to_index.clear();
    impl->config.setEnvMapIndex(-1);
    impl->m_env_texture = -1;  // the sampling tables no longer have a texture to be rebuilt from

    // Free device texture objects array
    if (impl->d_texture_objects) {
        cudaFree(reinterpret_cast<void*>(impl->d_texture_objects));
        impl->d_texture_objects = 0;
    }
    // CR-2: reset the count so a re-upload of the same texture count isn't skipped against
    // the now-freed d_texture_objects (same skip-upload null-pointer class as the geometry data).
    impl->last_texture_count = 0;
}

void OptiXWrapper::dispose() {
    if (!impl->initialized) {
        return;
    }

    // Isolate each cleanup step in its own try-catch so a failure in one step
    // does not skip the remaining steps (which would leak GPU resources). The catch-all is
    // required, not just defensive: dispose() runs inside ~OptiXWrapper() (via disposeNative),
    // and a non-std::exception throw escaping a destructor calls std::terminate.
    auto step = [](const char* what, const std::function<void()>& fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            OPTIX_LOG(ERROR) << "[OptiX] Cleanup error during " << what << ": "
                      << e.what() << std::endl;
        } catch (...) {
            OPTIX_LOG(ERROR) << "[OptiX] Unknown cleanup error during " << what << std::endl;
        }
    };

    step("releaseDenoiser", [this] { impl->denoiser_manager.reset(); });
    step("releaseTextures", [this] { releaseTextures(); });
    step("releaseCDFTextures", [this] { impl->releaseCDFTextures(); });
    step("clearAllInstances", [this] { clearAllInstances(); });
    step("freeGASBuffers", [this] {
        for (auto& entry : impl->gas_registry) {
            if (entry.second.gas_buffer) {
                cudaFree(reinterpret_cast<void*>(entry.second.gas_buffer));
            }
            if (entry.second.aabb_buffer) {
                cudaFree(reinterpret_cast<void*>(entry.second.aabb_buffer));
            }
        }
        impl->gas_registry.clear();
    });
    step("pipelineCleanup", [this] {
        impl->pipeline_manager.cleanup(true);
        // BufferManager automatically cleans up buffers via RAII; just reset state.
        impl->pipeline_built = false;
    });
    step("destroyContext", [this] { impl->optix_context.destroy(); });
    step("deviceSynchronize", [] {
        // Synchronize CUDA device to clear any pending errors
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            OPTIX_LOG(ERROR) << "[OptiX] CUDA synchronization warning during dispose: "
                      << cudaGetErrorString(err) << std::endl;
            noteCudaError(err, "dispose");  // a sticky error cannot be cleared (#73)
        }
    });

    // Reset count tracking fields so re-initialize() starts fresh.
    // Without this, stale counts can prevent first-frame uploads after dispose+initialize.
    step("resetCountTracking", [this] {
        impl->last_texture_count = 0;
        impl->last_cylinder_count = 0;
        impl->last_cone_count = 0;
        impl->last_plane_count = 0;
        impl->last_curve_count = 0;
    });

    impl->initialized = false;
}
