#ifndef OPTIX_CONTEXT_H
#define OPTIX_CONTEXT_H

#include <optix.h>
#include <cuda_runtime.h>
#include <mutex>
#include <string>
#include <vector>

// Forward declarations for data structures
#include "OptiXData.h"

/**
 * Low-level OptiX API wrapper.
 *
 * This class provides a thin abstraction over OptiX operations,
 * managing OptiX resources and providing explicit control over
 * the rendering pipeline.
 *
 * All methods take explicit parameters rather than storing state,
 * making this layer stateless and easier to reason about.
 *
 * Responsibilities:
 * - OptiX context lifecycle
 * - Module/pipeline creation and destruction
 * - Geometry acceleration structure (GAS) building
 * - Shader binding table (SBT) management
 * - Ray tracing launch execution
 */
class OptiXContext {
public:
    OptiXContext();
    ~OptiXContext();

    // Context lifecycle
    bool initialize();
    void destroy();
    OptixDeviceContext getContext() const { return context_; }

    // Module management
    OptixModule createModuleFromPTX(
        const std::string& ptx_content,
        const OptixModuleCompileOptions& module_options,
        const OptixPipelineCompileOptions& pipeline_options
    );
    void destroyModule(OptixModule module);

    // Program group management
    OptixProgramGroup createRaygenProgramGroup(
        OptixModule module,
        const char* entry_function_name
    );
    OptixProgramGroup createMissProgramGroup(
        OptixModule module,
        const char* entry_function_name
    );
    OptixProgramGroup createExceptionProgramGroup(
        OptixModule module,
        const char* entry_function_name
    );
    OptixProgramGroup createHitgroupProgramGroup(
        OptixModule module_ch,
        const char* entry_ch,
        OptixModule module_is,
        const char* entry_is
    );

    // Create hitgroup for triangles (uses built-in intersection, no IS shader needed)
    OptixProgramGroup createTriangleHitgroupProgramGroup(
        OptixModule module_ch,
        const char* entry_ch
    );

    // Create hitgroup for round cubic B-spline curves (uses OptiX built-in IS)
    OptixProgramGroup createCurveHitgroupProgramGroup(
        OptixModule module_ch,
        const char* entry_ch,
        OptixModule& builtin_curve_module
    );

    // Create hitgroup with anyhit program (for shadow accumulation through multiple transparent objects)
    OptixProgramGroup createHitgroupProgramGroupWithAH(
        OptixModule module_ch, const char* entry_ch,
        OptixModule module_ah, const char* entry_ah,
        OptixModule module_is, const char* entry_is
    );

    OptixProgramGroup createTriangleHitgroupProgramGroupWithAH(
        OptixModule module_ch, const char* entry_ch,
        OptixModule module_ah, const char* entry_ah
    );

    OptixProgramGroup createCurveHitgroupProgramGroupWithAH(
        OptixModule module_ch, const char* entry_ch,
        OptixModule module_ah, const char* entry_ah,
        OptixModule& builtin_curve_module
    );

    void destroyProgramGroup(OptixProgramGroup program_group);

    // Pipeline management
    OptixPipeline createPipeline(
        const OptixPipelineCompileOptions& pipeline_options,
        const OptixPipelineLinkOptions& link_options,
        OptixProgramGroup* program_groups,
        unsigned int num_program_groups
    );
    void destroyPipeline(OptixPipeline pipeline);

    // Geometry acceleration structure (GAS)
    struct GASBuildResult {
        CUdeviceptr gas_buffer;
        OptixTraversableHandle handle;
        CUdeviceptr aabb_buffer;  // Keep AABB alive for IAS (0 for triangle meshes)
    };

    GASBuildResult buildCustomPrimitiveGAS(
        const OptixAabb& aabb,
        const OptixAccelBuildOptions& build_options
    );

    // Build GAS for triangle mesh
    // Vertices: device pointer to interleaved vertex data (vertex_stride floats per vertex)
    // Indices: device pointer to triangle indices (3 unsigned ints per triangle)
    // vertex_stride: floats per vertex (6 pos+normal, 8 +uv, 9 +alpha, 12 +rgba)
    GASBuildResult buildTriangleGAS(
        CUdeviceptr d_vertices,
        unsigned int num_vertices,
        CUdeviceptr d_indices,
        unsigned int num_triangles,
        const OptixAccelBuildOptions& build_options,
        unsigned int vertex_stride
    );

    GASBuildResult buildCurveGAS(
        CUdeviceptr d_points,
        unsigned int num_points,
        CUdeviceptr d_widths,
        CUdeviceptr d_segment_indices,
        unsigned int num_segments,
        const OptixAccelBuildOptions& build_options
    );

    void destroyGAS(CUdeviceptr gas_buffer);

    // Shader binding table (SBT) helpers
    CUdeviceptr createRaygenSBTRecord(OptixProgramGroup program_group, const RayGenData& data);
    CUdeviceptr createMissSBTRecord(OptixProgramGroup program_group, const MissData& data);
    CUdeviceptr createExceptionSBTRecord(OptixProgramGroup program_group);
    CUdeviceptr createHitgroupSBTRecord(OptixProgramGroup program_group, const HitGroupData& data);
    CUdeviceptr createTriangleHitgroupSBTRecord(OptixProgramGroup program_group, const TriangleHitGroupData& data);
    void freeSBTRecord(CUdeviceptr record);

    // Launch
    void launch(
        OptixPipeline pipeline,
        const OptixShaderBindingTable& sbt,
        CUdeviceptr params_buffer,
        unsigned int width,
        unsigned int height
    );

    // Cache management utilities
    // Get the default OptiX cache directory path for current user
    static std::string getDefaultCachePath();

    // Clear the OptiX cache directory (removes all cached data)
    // Returns true if cache was cleared or didn't exist, false on error
    static bool clearCache();

    // Clear cache at a specific path
    static bool clearCache(const std::string& cache_path);

    // Records a fatal/error OptiX log message. Called from the OptiX log callback, possibly on
    // another thread; launch() folds messages recorded during a launch into its failure.
    void recordOptixError(const std::string& message);

private:
    OptixDeviceContext context_;
    bool initialized_;
    std::mutex optix_errors_mutex_;
    std::vector<std::string> optix_errors_;

    void clearOptixErrors();
    std::vector<std::string> takeOptixErrors();

    // Disable copy
    OptiXContext(const OptiXContext&) = delete;
    OptiXContext& operator=(const OptiXContext&) = delete;
};

#endif // OPTIX_CONTEXT_H
