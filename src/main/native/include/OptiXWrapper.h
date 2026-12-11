#ifndef OPTIX_WRAPPER_H
#define OPTIX_WRAPPER_H

#include <memory>
#include <string>
#include <vector>
#include <optix.h>
#include <cuda_runtime.h>

// Shared data structures for OptiX shaders (used by both C++ and CUDA code)
#include "OptiXData.h"
#include "ICausticsRenderer.h"
#include "NestedDag.h"

/**
 * C++ wrapper for OptiX ray tracing context and rendering.
 * This class encapsulates all OptiX state and provides a simplified
 * interface for the JNI layer.
 *
 * Requires CUDA Toolkit 12.0+ and NVIDIA OptiX SDK 8.0+.
 */
class OptiXWrapper {
public:
    OptiXWrapper();
    ~OptiXWrapper();

    // Initialization
    bool initialize(unsigned int maxInstances = 64);

    // Geometry configuration
    void setSphere(float x, float y, float z, float radius);
    void setSphereColor(float r, float g, float b, float a = 1.0f);
    void setIOR(float ior);
    void setScale(float scale);

    // Triangle mesh support. Appends to the mesh list; returns the new mesh's index.
    int setTriangleMesh(
        const float* vertices,        // Interleaved pos+normal+uv, stride floats per vertex
        unsigned int num_vertices,
        const unsigned int* indices,  // 3 indices per triangle
        unsigned int num_triangles,
        unsigned int vertex_stride    // 6 (no UV), 8 (UV), 9 (UV + alpha) or 12 (UV + rgba) floats
    );
    void setTriangleMeshColor(float r, float g, float b, float a);
    void setTriangleMeshIOR(float ior);
    void clearTriangleMesh();         // Remove mesh (render sphere instead)
    bool hasTriangleMesh() const;     // Check if mesh is set

    // 4D quad mesh upload with GPU-side projection (Sprint 18.3 Cut A).
    // - quads4d: N quads × 4 corners × (x,y,z,w) — 16*num_quads floats.
    // - uvs_or_null: optional N quads × 4 corners × (u,v) — 8*num_quads floats,
    //   or nullptr to use default unit-square UVs.
    // - rotXW_deg / rotYW_deg / rotZW_deg: 4D rotation in degrees, composed
    //   on the host as R_xw * R_yw * R_zw (matches Rotation.scala).
    // - center_{x,y,z}: 3D translation applied after projection.
    // Returns the mesh index (slot in triangle_meshes[]); -1 for bad input or a failed
    // allocation/upload/launch, -2 when the projected vertices couldn't be synchronized or read
    // back (nothing is registered then; #41).
    // The 4D and projected buffers stay resident on the device for the
    // mesh's lifetime so Cut F's updateMesh4DProjection can re-launch the
    // kernel without re-uploading. Generalized: verts_per_face allows
    // non-quad faces (3=tris, 5=pentagons).
    int setProjectedMesh(
        const float* faces_4d,
        int num_faces,
        int verts_per_face,
        const float* uvs_or_null,
        float eyeW, float screenW,
        float rotXW_deg, float rotYW_deg, float rotZW_deg,
        float center_x, float center_y, float center_z
    );

    // Test hook: the next setProjectedMesh behaves as if its readback failed (-2).
    void failNextProjectionReadbackForTest();
    // Test hook (optix-jni#63): the photon targets render() would aim caustics at, as
    // (x, y, z, radius) per target, caustics treated as enabled.
    std::vector<float> causticTargetsForTest();
    // Test hooks for the process-wide CUDA context-lost latch (optix-jni#73): a real sticky
    // error would poison the test process for every later test.
    static void simulateContextLostForTest(const std::string& reason);
    static void clearContextLostForTest();

    // Backward-compatible quad-only alias
    int setTriangleMesh4DQuads(
        const float* quads4d,
        int num_quads,
        const float* uvs_or_null,
        float eyeW, float screenW,
        float rotXW_deg, float rotYW_deg, float rotZW_deg,
        float center_x, float center_y, float center_z
    ) {
        return setProjectedMesh(quads4d, num_quads, 4, uvs_or_null,
            eyeW, screenW, rotXW_deg, rotYW_deg, rotZW_deg,
            center_x, center_y, center_z);
    }

    // Sprint 18.3 Cut F: per-frame update of 4D rotation + projection.
    // Re-launches the projection kernel against the resident 4D buffers,
    // refits the mesh's GAS via OPERATION_UPDATE, and refits the IAS if
    // `use_ias` is true. Returns 0 on success; negative on error
    // (mesh_index out of range, or mesh was not uploaded as 4D-projected).
    int updateMesh4DProjection(
        int mesh_index,
        float eyeW, float screenW,
        float rotXW_deg, float rotYW_deg, float rotZW_deg,
        float center_x, float center_y, float center_z
    );

    // In-place CPU mesh update for the interactive 4D-rotation fast path.
    // Re-uploads vertex and index data to the existing slot `mesh_index`,
    // rebuilds that mesh's GAS, and marks the IAS dirty so it is refitted
    // on the next render() call — without calling clearAllInstances().
    // Returns 0 on success; -1 if mesh_index is out of range or the mesh
    // was uploaded via setTriangleMesh4DQuads (GPU path only).
    int updateCpuTriangleMesh(
        int mesh_index,
        const float* vertices,
        unsigned int num_vertices,
        const unsigned int* indices,
        unsigned int num_triangles,
        unsigned int vertex_stride
    );

    // Attribute-only update of a CPU mesh: copies `vertex_count` vertices, the range starting at
    // `first_vertex`, into the slot's existing vertex buffer. The GAS, the IAS and the device
    // pointers stay as they are and nothing is allocated, so the caller must keep every vertex
    // position (the GAS is not refitted) and the indices; normals, uvs and per-vertex alpha or
    // colour may change. `vertices` holds exactly the range, `vertex_count * vertex_stride`
    // floats, and `vertex_stride` must be the slot's. Returns 0 on success; -1 if mesh_index is
    // out of range or the mesh is GPU-projected (4D); -2 if the stride differs or the range is
    // empty or leaves the mesh (the mesh is unchanged).
    int updateCpuTriangleMeshAttributes(
        int mesh_index,
        const float* vertices,
        unsigned int first_vertex,
        unsigned int vertex_count,
        unsigned int vertex_stride
    );

    // In-place endpoint/radius update for existing cylinder instances (edge-rendered 4D
    // objects rotating interactively): refits each cylinder's single-AABB GAS in place and
    // the IAS once, instead of clearAllInstances() + re-adding every edge. `p0`/`p1` hold
    // 3 floats per cylinder, `radii` one. Validates every entry before changing anything.
    // Returns 0 on success, -1 on invalid input (id out of range or not a cylinder, count
    // < 0, non-finite endpoints, radius <= 0); throws on CUDA/OptiX failure.
    int updateCylinderInstances(
        const int* instance_ids,
        const float* p0,
        const float* p1,
        const float* radii,
        int count
    );

    // Camera configuration
    void setCamera(const float* eye, const float* lookAt, const float* up, float fov);
    void updateImageDimensions(int width, int height);

    // Light configuration
    void setLight(const float* direction, float intensity);  // Backward compatible (converts to single light)
    void setLights(const Light* lights, int count);  // Multiple lights (up to MAX_LIGHTS)

    // Shadow configuration
    void setShadows(bool enabled);
    void setTransparentShadows(bool enabled);  // Sprint 13.2

    // Antialiasing configuration
    void setAntialiasing(bool enabled, int maxDepth, float threshold);

    // Ray depth configuration
    void setMaxRayDepth(int depth);
    void setMinRayWeight(float weight);

    // Caustics (Progressive Photon Mapping) configuration
    void setCaustics(bool enabled, int photonsPerIter, int iterations, float initialRadius, float alpha);
    void setCausticsIntensity(float intensity);

    // Inject a caustics renderer (owned by caller — typically menger-geometry)
    void setCausticsRenderer(ICausticsRenderer* renderer);

    // Background color configuration
    void setBackgroundColor(float r, float g, float b);

    // Fog / depth cue configuration
    void setFog(float density, float r, float g, float b);

    // Environment map configuration
    void setEnvironmentMap(int textureIndex);

    // Tone mapping configuration (0=none, 1=reinhard, 2=aces)
    void setToneMapping(int operatorId, float exposure);

    // IBL configuration
    void setIBL(bool enabled, float strength, int samples);
    // Env texels within half_angle_deg of the direction (x, y, z) to the sun count as black for IBL
    // (the background still shows them); clearIBLSunExclusion() ends that. Both rebuild the env
    // map's sampling tables when an env map is loaded and the exclusion changed.
    void setIBLSunExclusion(float x, float y, float z, float half_angle_deg);
    void clearIBLSunExclusion();

    // Ambient light: samples > 0 weights the fill by occlusion within radius, 0 = constant fill
    void setAmbient(int samples, float radius);
    void setAccumulationFrames(int n);
    void setDenoisingEnabled(bool enabled);
    bool isDenoisingEnabled() const;


    // Procedural texture configuration
    void setProceduralTexture(int instanceId, int proceduralType, float proceduralScale);
    // Row-major 3x4 world -> object-local transform onto the object's [0,1]^3 bounding box.
    void setObjectFrame(int instanceId, const float worldToLocal[12]);

    // PBR map texture configuration (Task 20.7)
    void setMapTextures(int instanceId, int normalTextureIndex, int roughnessTextureIndex,
        int metallicTextureIndex, int aoTextureIndex, int heightTextureIndex);

    // Set image texture for any instance. For geometry types (cone, plane, cylinder, 4D),
    // geometry_data_index holds the geometry buffer index; image texture uses image_texture_index.
    void setImageTexture(int instanceId, int imageTextureIndex);

    // Plane configuration
    void clearPlanes();
    void addPlane(int axis, bool positive, float value);  // default gray checker
    void addPlaneSolidColor(int axis, bool positive, float value, float r, float g, float b);
    void addPlaneCheckerColors(int axis, bool positive, float value,
                               float r1, float g1, float b1,
                               float r2, float g2, float b2);
    // Material-aware plane methods (Sprint 13.1)
    void addPlaneSolidColorWithMaterial(
        int axis, bool positive, float value,
        float r, float g, float b,
        float roughness, float metallic, float specular, float emission,
        int imageTextureIndex);
    void addPlaneCheckerColorsWithMaterial(
        int axis, bool positive, float value,
        float r1, float g1, float b1, float r2, float g2, float b2,
        float roughness, float metallic, float specular, float emission,
        int imageTextureIndex);

    // Texture management
    int uploadTexture(
        const char* name,
        const unsigned char* image_data,
        unsigned int width,
        unsigned int height
    );  // Returns texture index, or -1 on error
    int uploadTextureFloat(
        const char* name,
        const float* float_rgba,
        unsigned int width,
        unsigned int height
    );  // Upload float4 RGBA texture (HDR); returns index or -1
    int updateTexture(
        int textureIndex,
        const unsigned char* image_data,
        unsigned int width,
        unsigned int height
    );  // Update an existing RGBA8 texture slot in place; returns 0 or -1
    int uploadTextureFromFile(const char* path);  // Auto-detect format; HDR → float4, others → uchar4
    void releaseTextures();  // Free all uploaded textures

    // Rendering
    void render(int width, int height, unsigned char* output, RayStats* stats = nullptr);
    // optix-jni#85: one image mixed from `numPasses` renders. In pass p, instance
    // instanceIds[i] is visible iff visible[p * numInstances + i]; the passes' RGBA8 images
    // are summed with `weights` per channel, rounded and clamped to 0..255. Stats are summed
    // (depths: max of max, min of min). Visibility is left as the last pass set it. Returns
    // false (nothing rendered) if an instance id is unknown.
    bool renderMix(int width, int height, const int* instanceIds, int numInstances,
                   const bool* visible, const double* weights, int numPasses,
                   unsigned char* output, RayStats* stats);

    // Statistics
    bool getCausticsStats(CausticsStats* stats);  // Get PPM validation statistics

    // Multi-object instance management (IAS mode)
    // Transform is 4x3 row-major matrix: [m00 m01 m02 m03; m10 m11 m12 m13; m20 m21 m22 m23]
    // where m03, m13, m23 are translation components
    int addSphereInstance(
        const float* transform, float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f
    );
    // Custom-geometry SPI (Task 1.1d): register an external primitive from PTX
    // bytes (returns a runtime geometry-type id) and instance it. See definitions
    // in OptiXWrapper.cpp.
    int registerCustomGeometry(
        const char* ptxBytes, size_t ptxSize,
        const char* isEntry, const char* chEntry,
        const char* shadowChEntry, const char* shadowAhEntry,
        const char* photonChEntry);
    int addCustomGeometryInstance(
        int typeId, const float* aabbMin, const float* aabbMax, const float* transform,
        const void* customData = nullptr, int customDataSize = 0);
    // True if `typeId` is a registered custom type: past the built-ins, before the end of the
    // SBT's hitgroup table (optix-jni#70).
    bool isCustomGeometryType(int typeId) const;
    // Full IAS builds and in-place updates so far (optix-jni#66; for tests).
    void iasUpdateCounts(unsigned long& fullBuilds, unsigned long& inPlaceUpdates) const;
    // Sub-IASes of nested instances (for tests): built so far, held by live nested instances, held
    // as replaced until the next IAS build, and the device bytes of the last two.
    void nestedSubIASStats(unsigned long& built, unsigned long& live, unsigned long& retired,
                           unsigned long& heldBytes) const;
    // Set PBR material on any existing instance (built-in or custom-geometry). Custom
    // instances start with a white default; registrants (e.g. menger-geometry's 4D
    // fractals) call this so their shaders read colour/PBR via getInstanceMaterialPBR
    // exactly like built-ins. Marks the IAS dirty (material re-uploads next render).
    int setInstanceMaterial(
        int instanceId, float r, float g, float b, float a, float ior,
        float roughness, float metallic, float specular, float emission,
        float film_thickness, float cauchy_a, float cauchy_b);
    // Replace an instance's 4x3 row-major transform (same layout as add*Instance).
    // Cheap: marks only the top-level IAS dirty; no GAS is rebuilt. Returns 0, or -1
    // for an unknown instance id.
    int setInstanceTransform(int instanceId, const float* transform);
    // Set how much of a triangle instance is present (0..1, default 1), separate from its
    // material's alpha: coverage c renders c * the instance + (1 - c) * what lies behind it.
    // Marks only the IAS dirty. Returns 0, or -1 for an unknown instance id.
    int setInstanceCoverage(int instanceId, float coverage);
    // Show or hide an instance (default visible). A hidden instance stays in the IAS with
    // visibility mask 0, so no ray hits it (camera, shadow or photon) and no photon is aimed
    // at it; unlike removeInstance it can be shown again, and other instances' ids do not
    // shift. Marks only the IAS dirty. Returns 0, or -1 for an unknown instance id.
    int setInstanceVisible(int instanceId, bool visible);
    // Overwrite a custom instance's per-instance blob in place (Task 1.1c update path).
    // Cheap: patches the CPU blob and, if the GPU buffer already exists, memcpy's just
    // this instance's slot — no GAS/IAS rebuild (custom AABBs are pose-independent, e.g.
    // the 4D projection stays inside x±scale). Used by per-frame projection updates.
    int updateCustomGeometryInstanceData(
        int instanceId, const void* customData, int customDataSize);
    int addTriangleMeshInstance(
        const float* transform, float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        int textureIndex = -1, float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f
    );
    int addCylinderInstance(
        float p0_x, float p0_y, float p0_z,
        float p1_x, float p1_y, float p1_z,
        float radius,
        float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f
    );
    int addConeInstance(
        float apex_x, float apex_y, float apex_z,
        float base_x, float base_y, float base_z,
        float radius,
        float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f
    );
    int addCurveInstance(
        const float* points,
        const float* widths,
        unsigned int num_points,
        float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f
    );
    int addPlaneInstance(
        float normal_x, float normal_y, float normal_z,
        float distance,
        float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f,
        float r2 = 0.0f, float g2 = 0.0f, float b2 = 0.0f,
        int solid_color = 1,
        float checker_size = 1.0f
    );

    // Recursive-IAS Menger sponge (Sprint 18.4).
    // Wraps the most-recently-uploaded triangle mesh (call setTriangleMesh first with a
    // unit cube) in `level` nested IAS layers using the 20 Menger generator transforms.
    // VRAM grows O(level * 20) instead of O(20^level). The scaling factor halves the
    // sponge per recursion (each generator scales by 1/3 and translates by ±1/3 along
    // the Menger keep-positions). Constraint: do not deactivate any instance between
    // this call and render(); the leaf-IAS instances embed the predicted instanceId.
    int addRecursiveIASSpongeInstance(
        int level,
        const float* transform, float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        int textureIndex = -1, float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f
    );

    // Nested IAS from a DAG of distinct nodes (lene/menger#210): one top-level instance whose
    // traversable is the DAG's root. A leaf is an uploaded triangle mesh (any of them, so leaves
    // may differ), an inner node an IAS with one transformed instance per child; each distinct
    // node is built once, however many parents share it. The sub-IASes are (re)built inside
    // render(), when the final instance ids are known, so removing other instances is safe.
    // Throws std::invalid_argument if the DAG is invalid (see nested_ias::validate); returns -1
    // on a native failure, as addRecursiveIASSpongeInstance does.
    int addNestedInstance(
        const nested_ias::Dag& dag,
        const float* transform, float r, float g, float b, float a, float ior,
        float roughness = MaterialDefaults::DEFAULT_ROUGHNESS,
        float metallic = MaterialDefaults::DEFAULT_METALLIC,
        float specular = MaterialDefaults::DEFAULT_SPECULAR, float emission = 0.0f,
        int textureIndex = -1, float film_thickness = 0.0f, float cauchy_a = 0.0f, float cauchy_b = 0.0f
    );

    void removeInstance(int instanceId);
    void clearAllInstances();
    int getInstanceCount() const;
    bool isIASMode() const;
    void setIASMode(bool enabled);  // Switch between single-object and multi-object mode

    // Cleanup
    void dispose();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;

    // Refits the built IAS in place after child GASes changed but instance handles did not.
    // No-op when no IAS has been built yet (the next render builds it).
    void refitIAS();

    // Internal pipeline build helpers
    void buildPipeline();
    void buildGeometryAccelerationStructure();
    void buildTriangleMeshGAS(size_t mesh_index);
    void buildIAS();              // Build Instance Acceleration Structure for multi-object scenes

    // Builds (or keeps) the sub-IASes of every active nested instance for the instance ids the
    // coming buildIAS assigns, and relinks each nested instance to its root.
    void refreshNestedInstances();

    // Build a sub-IAS owning `num_transforms` instances, all pointing to `child_handle`,
    // each tagged with `inherited_instance_id` (so the leaf hit shader resolves to the
    // outer recursive-sponge material slot). Caller retains lifetime ownership; the
    // returned handle is valid until clearAllInstances() / dispose().
    OptixTraversableHandle buildSubIAS(
        OptixTraversableHandle child_handle,
        const float (*transforms)[12],
        unsigned int num_transforms,
        unsigned int inherited_instance_id);
};

#endif // OPTIX_WRAPPER_H
