//==============================================================================
// Triangle Closest Hit Shader
// Handles triangle mesh geometry with interpolated normals
//==============================================================================

/**
 * Interpolated triangle geometry data from hit point.
 */
struct TriangleGeometry {
    float3 hit_point;
    float3 normal;       // Face-aligned normal (points toward ray origin)
    float2 uv_coords;
    float t;             // Ray parameter at hit
    bool entering;       // True if ray is entering the mesh (front face hit)
    float vertex_alpha;  // Interpolated per-vertex alpha (1.0 if not present; strides 9 and 12)
    // Interpolated per-vertex RGBA of a stride-12 mesh (lene/menger#192): multiplies the
    // material's colour and alpha. (1, 1, 1, 1) for every other stride.
    float4 vertex_rgba;
};

/**
 * Per-vertex alpha and RGBA at a barycentric point of a triangle, from the three vertices.
 *
 * Stride 9 carries alpha at offset 8, stride 12 carries rgba at offsets 8..11; both are
 * interpolated like the normals and uvs. Alpha 0 is transparent, 1 opaque.
 *
 * @param alpha Output: per-vertex alpha, 1 for strides below 9
 * @param rgba  Output: the stride-12 colour modulation, (1, 1, 1, 1) for any other stride
 */
__device__ void interpolateVertexColour(
    const float* v0, const float* v1, const float* v2,
    float w, float u, float v, unsigned int stride, float& alpha, float4& rgba
) {
    alpha = 1.0f;
    rgba = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (stride >= VERTEX_STRIDE_WITH_RGBA) {
        const unsigned int o = VERTEX_OFFSET_RGBA;
        rgba = make_float4(
            w * v0[o + 0] + u * v1[o + 0] + v * v2[o + 0],
            w * v0[o + 1] + u * v1[o + 1] + v * v2[o + 1],
            w * v0[o + 2] + u * v1[o + 2] + v * v2[o + 2],
            w * v0[o + 3] + u * v1[o + 3] + v * v2[o + 3]);
        alpha = rgba.w;
    } else if (stride == VERTEX_STRIDE_WITH_ALPHA) {
        alpha = w * v0[VERTEX_OFFSET_ALPHA] + u * v1[VERTEX_OFFSET_ALPHA] + v * v2[VERTEX_OFFSET_ALPHA];
    }
}

/**
 * Get interpolated geometry data from triangle hit.
 *
 * Extracts hit point, interpolated normal, and UV coordinates using
 * barycentric interpolation from the triangle's vertex attributes.
 *
 * @param hit_data Triangle hit group data from SBT
 * @return Interpolated geometry at hit point
 */
__device__ TriangleGeometry getTriangleGeometry(const TriangleHitGroupData* hit_data) {
    TriangleGeometry geom;

    // Get hit point
    geom.t = optixGetRayTmax();
    const float3 ray_origin = optixGetWorldRayOrigin();
    const float3 ray_direction = optixGetWorldRayDirection();
    geom.hit_point = ray_origin + ray_direction * geom.t;

    // Get triangle primitive index and barycentric coordinates
    const unsigned int prim_idx = optixGetPrimitiveIndex();
    const float2 barycentrics = optixGetTriangleBarycentrics();
    const float u = barycentrics.x;
    const float v = barycentrics.y;
    const float w = 1.0f - u - v;

    // Get vertex indices for this triangle
    const unsigned int idx0 = hit_data->indices[prim_idx * 3 + 0];
    const unsigned int idx1 = hit_data->indices[prim_idx * 3 + 1];
    const unsigned int idx2 = hit_data->indices[prim_idx * 3 + 2];

    // Get vertex stride (6 pos+normal, 8 +uv, 9 +alpha, 12 +rgba)
    const unsigned int stride = hit_data->vertex_stride;

    // Vertices are interleaved: [px, py, pz, nx, ny, nz, (u, v, (alpha | r, g, b, a))] = stride floats
    const float* v0 = &hit_data->vertices[idx0 * stride];
    const float* v1 = &hit_data->vertices[idx1 * stride];
    const float* v2 = &hit_data->vertices[idx2 * stride];

    // Interpolate normal using barycentric coordinates
    // Normals are at offset 3 within each vertex
    float3 normal = make_float3(
        w * v0[3] + u * v1[3] + v * v2[3],
        w * v0[4] + u * v1[4] + v * v2[4],
        w * v0[5] + u * v1[5] + v * v2[5]
    );
    // Object space -> world space; see the note in the IAS variant below. Without this an
    // instance rotation moves the geometry but not its normals (Sprint 36 H3.2 round 5).
    normal = normalize(optixTransformNormalFromObjectToWorldSpace(normal));

    // Interpolate UV coordinates if available (stride >= 8)
    geom.uv_coords = make_float2(0.0f, 0.0f);
    if (stride >= VERTEX_STRIDE_WITH_UV) {
        // UVs are at offset 6 within each vertex
        geom.uv_coords = make_float2(
            w * v0[6] + u * v1[6] + v * v2[6],
            w * v0[7] + u * v1[7] + v * v2[7]
        );
    }

    // Per-vertex alpha (stride >= 9) and RGBA (stride 12); opaque white if not present
    interpolateVertexColour(v0, v1, v2, w, u, v, stride, geom.vertex_alpha, geom.vertex_rgba);

    // Determine if ray is entering or exiting (front face = entering)
    geom.entering = (dot(ray_direction, normal) < 0.0f);

    // Flip normal to face incoming ray
    geom.normal = geom.entering ? normal : make_float3(-normal.x, -normal.y, -normal.z);

    return geom;
}

/**
 * Get interpolated geometry using explicit buffer pointers.
 *
 * Used in IAS mode where per-instance buffer pointers are stored
 * in InstanceMaterial instead of the SBT hit group data.
 *
 * @param vertices  Per-instance vertex buffer
 * @param indices   Per-instance index buffer
 * @param vertex_stride  Floats per vertex in the buffer
 * @return Interpolated geometry at hit point
 */
__device__ TriangleGeometry getTriangleGeometry(
    const float* vertices,
    const unsigned int* indices,
    unsigned int vertex_stride
) {
    TriangleGeometry geom;

    geom.t = optixGetRayTmax();
    const float3 ray_origin = optixGetWorldRayOrigin();
    const float3 ray_direction = optixGetWorldRayDirection();
    geom.hit_point = ray_origin + ray_direction * geom.t;

    const unsigned int prim_idx = optixGetPrimitiveIndex();
    const float2 barycentrics = optixGetTriangleBarycentrics();
    const float u = barycentrics.x;
    const float v = barycentrics.y;
    const float w = 1.0f - u - v;

    const unsigned int idx0 = indices[prim_idx * 3 + 0];
    const unsigned int idx1 = indices[prim_idx * 3 + 1];
    const unsigned int idx2 = indices[prim_idx * 3 + 2];

    const unsigned int stride = vertex_stride;

    const float* v0 = &vertices[idx0 * stride];
    const float* v1 = &vertices[idx1 * stride];
    const float* v2 = &vertices[idx2 * stride];

    float3 normal = make_float3(
        w * v0[3] + u * v1[3] + v * v2[3],
        w * v0[4] + u * v1[4] + v * v2[4],
        w * v0[5] + u * v1[5] + v * v2[5]
    );
    // Vertex normals live in OBJECT space. An instance transform (position/rotation/scale, set
    // by TriangleMeshSceneBuilder) is applied to the geometry by OptiX traversal but never to
    // these normals, so they must be carried to world space explicitly — otherwise a rotated
    // object shades and reflects exactly as though it were unrotated (Sprint 36 H3.2 round 5).
    normal = normalize(optixTransformNormalFromObjectToWorldSpace(normal));

    geom.uv_coords = make_float2(0.0f, 0.0f);
    if (stride >= VERTEX_STRIDE_WITH_UV) {
        geom.uv_coords = make_float2(
            w * v0[6] + u * v1[6] + v * v2[6],
            w * v0[7] + u * v1[7] + v * v2[7]
        );
    }

    interpolateVertexColour(v0, v1, v2, w, u, v, stride, geom.vertex_alpha, geom.vertex_rgba);

    geom.entering = (dot(ray_direction, normal) < 0.0f);
    geom.normal = geom.entering
        ? normal
        : make_float3(-normal.x, -normal.y, -normal.z);

    return geom;
}

/**
 * Get material properties for triangle mesh including PBR values.
 *
 * In IAS mode, reads from per-instance materials array.
 * In single-object mode, uses SBT hit group data.
 * Applies texture sampling if available.
 *
 * @param hit_data Triangle hit group data from SBT
 * @param uv_coords UV coordinates for texture sampling
 * @param vertex_stride Vertex stride (determines UV availability)
 * @param vertex_alpha Per-vertex alpha from interpolation (1.0 if not present)
 * @param vertex_rgb Per-vertex colour of a stride-12 mesh ((1, 1, 1) otherwise); multiplies the
 *        colour after the texture
 * @param color Output: RGBA material color (rgb multiplied with vertex_rgb, alpha with vertex_alpha)
 * @param ior Output: Index of refraction
 * @param roughness Output: Roughness (0=mirror, 1=diffuse)
 * @param metallic Output: Metallic (0=dielectric, 1=metal)
 * @param film_thickness Output: Thin-film thickness
 * @param out_emission Output: Emission intensity (0.0-10.0)
 * @param out_cauchy_a Output: Cauchy A coefficient
 * @param out_cauchy_b Output: Cauchy B coefficient
 */
__device__ void getTriangleMaterial(
    const TriangleHitGroupData* hit_data,
    const float2& uv_coords,
    unsigned int vertex_stride,
    float vertex_alpha,
    const float3& vertex_rgb,
    float4& color,
    float& ior,
    float& roughness,
    float& metallic,
    float& specular,
    float& film_thickness,
    float& out_emission,
    float& out_cauchy_a,
    float& out_cauchy_b
) {
    if (params.use_ias && params.instance_materials) {
        // IAS mode: read from per-instance materials array
        const unsigned int instance_id = optixGetInstanceId();
        const InstanceMaterial& mat = params.instance_materials[instance_id];
        color = make_float4(mat.color[0], mat.color[1], mat.color[2], mat.color[3]);
        ior = mat.ior;
        roughness = mat.roughness;
        metallic = mat.metallic;
        specular = mat.specular;
        film_thickness = mat.film_thickness;
        out_emission = mat.emission;
        out_cauchy_a = mat.cauchy_a;
        out_cauchy_b = mat.cauchy_b;

        // Apply texture if available (in IAS mode only)
        if (vertex_stride >= VERTEX_STRIDE_WITH_UV) {
            color = sampleInstanceTexture(color, uv_coords);
        }
    } else {
        // Single-object mode: use SBT hit group data
        color = make_float4(
            hit_data->color[0],
            hit_data->color[1],
            hit_data->color[2],
            hit_data->color[3]
        );
        ior = hit_data->ior;
        // Default PBR values for single-object mode
        roughness = MaterialDefaults::DEFAULT_ROUGHNESS;
        metallic = MaterialDefaults::DEFAULT_METALLIC;
        specular = MaterialDefaults::DEFAULT_SPECULAR;
        film_thickness = 0.0f;
        out_emission = 0.0f;
        out_cauchy_a = ior;
        out_cauchy_b = 0.0f;
    }

    // The per-vertex colour tints the material colour, after the texture lookup
    color.x *= vertex_rgb.x;
    color.y *= vertex_rgb.y;
    color.z *= vertex_rgb.z;

    // Multiply material alpha with per-vertex alpha (for fractional level rendering)
    // vertex_alpha = 1.0 for vertices without alpha channel (stride < 9)
    // For fractional levels: level N has vertex_alpha < 1.0, level N+1 has vertex_alpha = 1.0
    color.w *= vertex_alpha;
}

// The shares of a ray's light that the reflected and the refracted ray of a face can carry, as
// upper bounds, to decide whether tracing them is worth it (TraceDepth::worthTracing). For a thin
// film the reflectance differs per colour channel: the reflected ray takes the largest channel,
// the refracted ray the largest transmitted channel, 1 - the smallest reflectance.
__device__ float2 fresnelShares(
    const float3& ray_direction, const float3& normal, bool entering, float ior, float film_thickness
) {
    if (film_thickness > 0.0f) {
        const float cos_theta = fabsf(dot(ray_direction, normal));
        const float3 rgb = computeThinFilmReflectance(cos_theta, ior, film_thickness);
        return make_float2(fmaxf(rgb.x, fmaxf(rgb.y, rgb.z)), 1.0f - fminf(rgb.x, fminf(rgb.y, rgb.z)));
    }
    const float fresnel = computeFresnelReflectance(ray_direction, normal, entering, ior);
    return make_float2(fresnel, 1.0f - fresnel);
}

//==============================================================================
// Triangle closest hit shader - handles triangle mesh geometry
//==============================================================================
extern "C" __global__ void __closesthit__triangle() {
    // Get triangle hit group data from SBT
    const TriangleHitGroupData* hit_data =
        reinterpret_cast<TriangleHitGroupData*>(
            optixGetSbtDataPointer());

    // In IAS mode, use per-instance buffer pointers
    // In single-object mode, use SBT hit group data
    TriangleGeometry geom;
    unsigned int active_vertex_stride;
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id =
            optixGetInstanceId();
        const InstanceMaterial& mat =
            params.instance_materials[instance_id];
        if (mat.vertices && mat.indices) {
            geom = getTriangleGeometry(
                mat.vertices, mat.indices,
                mat.vertex_stride);
            active_vertex_stride = mat.vertex_stride;
        } else {
            geom = getTriangleGeometry(hit_data);
            active_vertex_stride =
                hit_data->vertex_stride;
        }
    } else {
        geom = getTriangleGeometry(hit_data);
        active_vertex_stride = hit_data->vertex_stride;
    }
    const float3 ray_direction =
        optixGetWorldRayDirection();

    // Get current depth from payload
    const unsigned int depth = TraceDepth::bounce(optixGetPayload_3());

    // Track depth statistics
    if (params.stats) {
        atomicMax(
            &params.stats->max_depth_reached,
            depth + 1);
        atomicMin(
            &params.stats->min_depth_reached,
            depth + 1);
    }

    // Get material properties including PBR values
    float4 mesh_color;
    float mesh_ior, roughness, metallic, specular,
        film_thickness, mesh_emission, cauchy_a, cauchy_b;
    getTriangleMaterial(
        hit_data, geom.uv_coords,
        active_vertex_stride, geom.vertex_alpha,
        make_float3(geom.vertex_rgba.x, geom.vertex_rgba.y, geom.vertex_rgba.z),
        mesh_color, mesh_ior, roughness, metallic,
        specular, film_thickness, mesh_emission, cauchy_a, cauchy_b
    );
    // A thin film is an open sheet, not a solid (optix-jni#113): it has no inside, so every hit is
    // a hit from outside, whatever the winding or normals of the triangle say, and the light that
    // passes it goes straight on (the two surfaces of a film cancel each other's bend) and is not
    // absorbed (a film has no thickness to absorb in). The shading below reads `entering` and the
    // transmission parameters instead of geom.entering and the material's IOR.
    const bool is_film = film_thickness > 0.0f;
    const bool entering = is_film || geom.entering;
    const float transmission_ior = is_film ? MaterialConstants::IOR_VACUUM : mesh_ior;
    const float transmission_cauchy_a = is_film ? MaterialConstants::IOR_VACUUM : cauchy_a;
    const float transmission_cauchy_b = is_film ? 0.0f : cauchy_b;

    // Apply procedural texture modulation
    int proc_type; float proc_scale;
    getInstanceProceduralParams(proc_type, proc_scale);
    if (proc_type != 0)
        mesh_color = applyProceduralTexture(mesh_color, geom.hit_point, geom.normal, proc_type, proc_scale);

    // Apply PBR map textures (Task 20.7)
    geom.normal = applyNormalMap(geom.normal, geom.uv_coords, getInstanceNormalTextureIndex());
    roughness   = applyRoughnessMap(roughness, geom.uv_coords, getInstanceRoughnessTextureIndex());
    metallic   = applyMetallicMap(metallic, geom.uv_coords, getInstanceMetallicTextureIndex());
    applyAOMap(mesh_color, geom.uv_coords, getInstanceAoTextureIndex());
    const SpecularLobe lobe = specularLobe(ray_direction, specular, roughness, metallic);

    writeDenoiseGuides(mesh_color, geom.normal);

    const float mesh_alpha = mesh_color.w;
    const ShadowReceiver receiver = shadowReceiverOf(mesh_alpha, mesh_ior, film_thickness);
    // How much of this instance is present (setInstanceCoverage), separate from mesh_alpha:
    // for a refractive material alpha is Beer-Lambert absorption, so it can't fade an instance.
    const float instance_coverage = getInstanceCoverage();

    // Handle fully transparent triangles
    if (mesh_alpha < ALPHA_FULLY_TRANSPARENT_THRESHOLD) {
        if (!handleFullyTransparent(geom.hit_point, ray_direction, depth))
            handleFullyOpaque(geom.hit_point, geom.normal, mesh_color, mesh_emission, false,
                              receiver);  // nesting limit
        return;
    }

    // Handle fully opaque, fully present triangles with metallic/diffuse blending
    if (mesh_alpha >= ALPHA_FULLY_OPAQUE_THRESHOLD
        && instance_coverage >= ALPHA_FULLY_OPAQUE_THRESHOLD) {
        // Check if material has any metallic component
        if (metallic > 0.0f) {
            // the reflection carries `metallic` of this ray's light
            handleMetallicOpaque(geom.hit_point, ray_direction, geom.normal, mesh_color, metallic, depth,
                                 0.0f, metallic);
            return;
        } else {
            // Fully non-metallic: diffuse shading and the dielectric highlight
            handleFullyOpaque(geom.hit_point, geom.normal, mesh_color, lobe, 0.0f, false, receiver);
            return;
        }
    }

    // Handle coverage alpha (fractional transparency rendering).
    // Two cases use this diffuse-blend path:
    //
    // 1. Per-vertex alpha channel in mesh (stride 9 or 12): merged fractional meshes for
    //    sponge-volume, sponge-surface, and tesseract-sponge. Blend factor = vertex_alpha.
    //
    // 2. IAS mode with fractional material alpha: cube-sponge ghost instances whose base
    //    cube mesh has stride=6 (no per-vertex alpha channel). The ghost alpha is stored in
    //    the per-instance material color.w. Blend factor = mesh_alpha.
    //
    // Without this path, fractional-alpha surfaces fall through to the Fresnel/refraction
    // path. At IOR=1.0 (matte material) that path produces Fresnel=0, so the ghost cubes
    // appear fully transparent regardless of the material alpha value — which is wrong.
    // Refractive materials (IOR > 1.05) must always use the Fresnel/refraction path below,
    // even when their material alpha is low (e.g. glass alpha=0.02). Coverage blend is only
    // for coverage-alpha geometry (fractional sponges, cube-sponge ghosts).
    // Refractive materials (IOR > 1.05) must not use coverage blend — neither for material
    // alpha (glass alpha=0.02 is Beer-Lambert, not coverage) nor for per-vertex alpha (glass
    // sponge skin faces must use the Fresnel/refraction path, not diffuse blend).
    //
    // 3. Instance coverage (setInstanceCoverage) multiplies into both: it fades any instance,
    //    including an opaque material of any IOR (shaded as opaque, then blended) and a
    //    refractive one (refractive blend below), e.g. a fractional 4D sponge's glass hole caps.
    const bool is_refractive = mesh_ior > MaterialConstants::IOR_REFRACTIVE_MIN;  // same threshold used in caustics and IAS setup
    // Strides 9 (alpha) and 12 (rgba) both carry a per-vertex alpha; geom.vertex_alpha is it.
    const bool has_vertex_alpha_channel = active_vertex_stride == VERTEX_STRIDE_WITH_ALPHA
        || active_vertex_stride == VERTEX_STRIDE_WITH_RGBA;
    const bool is_opaque_material = mesh_alpha >= ALPHA_FULLY_OPAQUE_THRESHOLD;
    // Legacy alpha-as-coverage: the stride-9 vertex alpha, or a non-refractive IAS instance's
    // material alpha. A stride-12 mesh multiplies the material alpha, so its coverage is
    // mesh_alpha (material alpha x vertex alpha), as for a stride-8 mesh of that material alpha.
    const bool has_vertex_rgba = active_vertex_stride == VERTEX_STRIDE_WITH_RGBA;
    const float alpha_coverage = has_vertex_rgba ? mesh_alpha
        : has_vertex_alpha_channel ? geom.vertex_alpha
        : (params.use_ias ? mesh_alpha : 1.0f);
    const float coverage_alpha = alpha_coverage * instance_coverage;
    const bool use_coverage_blend = coverage_alpha < ALPHA_FULLY_OPAQUE_THRESHOLD
        && (!is_refractive || is_opaque_material);

    // Refractive skin faces (glass sponge fractional level boundaries) and refractive instances
    // with coverage < 1: blend the Fresnel result with a straight-through continuation ray,
    // coverage * fresnel + (1 - coverage) * through, for a correct partial-presence glass look.
    const float refractive_coverage =
        (has_vertex_alpha_channel ? geom.vertex_alpha : 1.0f) * instance_coverage;
    const bool use_refractive_coverage_blend = is_refractive && !is_opaque_material
        && refractive_coverage < ALPHA_FULLY_OPAQUE_THRESHOLD;

    if (use_coverage_blend) {
        if (depth >= static_cast<unsigned int>(params.max_ray_depth)) {
            // At max depth, just render as opaque to avoid black cutoff
            handleFullyOpaque(geom.hit_point, geom.normal, mesh_color, lobe, 0.0f, false, receiver);
            return;
        }

        // Shade this face as if fully opaque, metallic included: plain diffuse made the fading
        // hole caps of a gold sponge brighter than the opaque metal around them.
        // The reflection ray carries coverage_alpha * metallic of this ray's light; a face whose
        // reflection would be too faint to matter shades as non-metallic (optix-jni#118).
        unsigned int diffuse_r = 0, diffuse_g = 0, diffuse_b = 0;
        const float reflection_weight = coverage_alpha * metallic;
        if (metallic > 0.0f && TraceDepth::worthTracing(reflection_weight))
            computeMetallicColor(geom.hit_point, ray_direction, geom.normal, mesh_color, metallic,
                                 depth, diffuse_r, diffuse_g, diffuse_b, reflection_weight);
        else
            computeOpaqueColor(geom.hit_point, geom.normal, mesh_color, lobe,
                               diffuse_r, diffuse_g, diffuse_b, false, receiver);

        // Trace continuation ray through the face to get what lies behind
        unsigned int through_r = diffuse_r, through_g = diffuse_g, through_b = diffuse_b;
        // Not traced at the nesting limit, nor when it carries too little light to matter
        // (optix-jni#118): through stays = diffuse, i.e. the face is opaque.
        const float through_weight = 1.0f - coverage_alpha;
        if (TraceDepth::worthTracing(through_weight))
            traceContinuationRay(geom.hit_point, ray_direction, depth, through_r, through_g, through_b,
                                 through_weight);

        // Coverage blend: coverage_alpha * diffuse + (1 - coverage_alpha) * through
        const float a = coverage_alpha;
        unsigned int r = static_cast<unsigned int>(fminf(a * static_cast<float>(diffuse_r) + (1.0f - a) * static_cast<float>(through_r), RayTracingConstants::COLOR_BYTE_MAX));
        unsigned int g = static_cast<unsigned int>(fminf(a * static_cast<float>(diffuse_g) + (1.0f - a) * static_cast<float>(through_g), RayTracingConstants::COLOR_BYTE_MAX));
        unsigned int b = static_cast<unsigned int>(fminf(a * static_cast<float>(diffuse_b) + (1.0f - a) * static_cast<float>(through_b), RayTracingConstants::COLOR_BYTE_MAX));
        applyFogInPlace(r, g, b, optixGetRayTmax());
        optixSetPayload_0(r);
        optixSetPayload_1(g);
        optixSetPayload_2(b);
        return;
    }

    if (use_refractive_coverage_blend) {
        if (depth >= static_cast<unsigned int>(params.max_ray_depth)) {
            handleFullyOpaque(geom.hit_point, geom.normal, mesh_color, noSpecularLobe(), 0.0f, false,
                              receiver);
            return;
        }

        // Compute full Fresnel/refraction result for this face. Each ray carries its Fresnel
        // share of the coverage's share of this ray's light; one too faint to matter is not
        // traced and contributes no light (optix-jni#118).
        const float2 shares = fresnelShares(
            ray_direction, geom.normal, geom.entering, mesh_ior, film_thickness);
        const float reflected_weight = shares.x * refractive_coverage;
        const float refracted_weight = shares.y * refractive_coverage;

        unsigned int refl_r = 0, refl_g = 0, refl_b = 0;
        if (TraceDepth::worthTracing(reflected_weight))
            traceReflectedRay(geom.hit_point, ray_direction, geom.normal, depth, refl_r, refl_g, refl_b,
                              reflected_weight);

        unsigned int refr_r = 0, refr_g = 0, refr_b = 0;
        const bool refr_ok = !TraceDepth::worthTracing(refracted_weight) || traceRefractedRay(
            geom.hit_point, ray_direction, geom.normal, entering, depth, transmission_ior,
            transmission_cauchy_a, transmission_cauchy_b,
            refr_r, refr_g, refr_b, refracted_weight
        );
        if (!refr_ok) { refr_r = refl_r; refr_g = refl_g; refr_b = refl_b; }

        float3 refr_color = payloadToFloat3(refr_r, refr_g, refr_b);
        refr_color = applyBeerLambertAbsorption(refr_color, geom.t, entering, mesh_color);

        // The reflected share crossed the same glass (see absorbReflectedOnExit).
        const float3 refl_color = applyBeerLambertAbsorption(
            payloadToFloat3(refl_r, refl_g, refl_b), geom.t, entering, mesh_color);
        float3 fresnel_color;
        if (is_film) {
            const float cos_theta = fabsf(dot(ray_direction, geom.normal));
            const float3 fresnel_rgb = computeThinFilmReflectance(cos_theta, mesh_ior, film_thickness);
            fresnel_color = make_float3(
                fresnel_rgb.x * refl_color.x + (1.0f - fresnel_rgb.x) * refr_color.x,
                fresnel_rgb.y * refl_color.y + (1.0f - fresnel_rgb.y) * refr_color.y,
                fresnel_rgb.z * refl_color.z + (1.0f - fresnel_rgb.z) * refr_color.z
            );
        } else {
            const float fresnel = computeFresnelReflectance(ray_direction, geom.normal, geom.entering, mesh_ior);
            fresnel_color = make_float3(
                fresnel * refl_color.x + (1.0f - fresnel) * refr_color.x,
                fresnel * refl_color.y + (1.0f - fresnel) * refr_color.y,
                fresnel * refl_color.z + (1.0f - fresnel) * refr_color.z
            );
        }
        // Emission contribution
        if (mesh_emission > 0.0f) {
            fresnel_color.x += mesh_emission * mesh_color.x * RayTracingConstants::COLOR_SCALE_FACTOR / RayTracingConstants::COLOR_BYTE_MAX;
            fresnel_color.y += mesh_emission * mesh_color.y * RayTracingConstants::COLOR_SCALE_FACTOR / RayTracingConstants::COLOR_BYTE_MAX;
            fresnel_color.z += mesh_emission * mesh_color.z * RayTracingConstants::COLOR_SCALE_FACTOR / RayTracingConstants::COLOR_BYTE_MAX;
        }

        // Trace continuation ray (straight through — what lies behind the face)
        unsigned int thru_r = 0, thru_g = 0, thru_b = 0;
        // Not traced at the nesting limit, nor when it carries too little light to matter:
        // through = the face's own colour, i.e. opaque.
        const float through_weight = 1.0f - refractive_coverage;
        const bool through_traced = TraceDepth::worthTracing(through_weight) &&
            traceContinuationRay(geom.hit_point, ray_direction, depth, thru_r, thru_g, thru_b,
                                 through_weight);
        const float3 thru_color = through_traced ? payloadToFloat3(thru_r, thru_g, thru_b) : fresnel_color;

        // Blend: coverage * fresnel + (1 - coverage) * through
        const float a = refractive_coverage;
        const float3 blended = make_float3(
            fminf(a * fresnel_color.x + (1.0f - a) * thru_color.x, 1.0f),
            fminf(a * fresnel_color.y + (1.0f - a) * thru_color.y, 1.0f),
            fminf(a * fresnel_color.z + (1.0f - a) * thru_color.z, 1.0f)
        );
        unsigned int tri_r2 = static_cast<unsigned int>(blended.x * RayTracingConstants::COLOR_BYTE_MAX);
        unsigned int tri_g2 = static_cast<unsigned int>(blended.y * RayTracingConstants::COLOR_BYTE_MAX);
        unsigned int tri_b2 = static_cast<unsigned int>(blended.z * RayTracingConstants::COLOR_BYTE_MAX);
        applyFogInPlace(tri_r2, tri_g2, tri_b2, optixGetRayTmax());
        optixSetPayload_0(tri_r2);
        optixSetPayload_1(tri_g2);
        optixSetPayload_2(tri_b2);
        return;
    }

    // Already the result of a bailout bounce — terminate here, do not trace again
    // (Sprint 36 H3.2; see helpers.cu handleMetallicOpaque for the full rationale).
    if (depth > static_cast<unsigned int>(params.max_ray_depth)) {
        handleFullyOpaque(geom.hit_point, geom.normal, mesh_color, mesh_emission, false, receiver);
        return;
    }

    // If max depth reached, trace the one allowed final non-recursive ray
    if (depth == static_cast<unsigned int>(params.max_ray_depth)) {
        traceFinalNonRecursiveRay(geom.hit_point, ray_direction, geom.normal);
        return;
    }

    // Each ray carries its Fresnel share of this ray's light; one too faint to matter is not
    // traced and contributes no light (optix-jni#118).
    const float2 shares = fresnelShares(
        ray_direction, geom.normal, geom.entering, mesh_ior, film_thickness);

    // Trace reflected ray
    unsigned int reflect_r = 0, reflect_g = 0, reflect_b = 0;
    if (TraceDepth::worthTracing(shares.x))
        traceReflectedRay(geom.hit_point, ray_direction, geom.normal, depth, reflect_r, reflect_g, reflect_b,
                          shares.x);

    // Trace refracted ray
    unsigned int refract_r = 0, refract_g = 0, refract_b = 0;
    const bool refraction_occurred = !TraceDepth::worthTracing(shares.y) || traceRefractedRay(
        geom.hit_point, ray_direction, geom.normal, entering, depth, transmission_ior,
        transmission_cauchy_a, transmission_cauchy_b,
        refract_r, refract_g, refract_b, shares.y
    );

    // Handle total internal reflection
    if (!refraction_occurred) {
        refract_r = reflect_r;
        refract_g = reflect_g;
        refract_b = reflect_b;
    }

    // Convert refracted color to float for absorption calculation
    float3 refract_color = payloadToFloat3(refract_r, refract_g, refract_b);

    // Apply Beer-Lambert absorption when exiting (triangles use default distance_scale=1.0)
    refract_color = applyBeerLambertAbsorption(refract_color, geom.t, entering, mesh_color);
    absorbReflectedOnExit(reflect_r, reflect_g, reflect_b, geom.t, entering, mesh_color);

    // Compute Fresnel reflectance (RGB for thin-film, scalar for standard)
    if (is_film) {
        const float cos_theta = fabsf(dot(ray_direction, geom.normal));
        const float3 fresnel_rgb = computeThinFilmReflectance(cos_theta, mesh_ior, film_thickness);
        blendFresnelColorsRGBAndSetPayload(fresnel_rgb, reflect_r, reflect_g, reflect_b, refract_color, mesh_color, mesh_emission);
    } else {
        const float fresnel = computeFresnelReflectance(ray_direction, geom.normal, geom.entering, mesh_ior);
        blendFresnelColorsAndSetPayload(fresnel, reflect_r, reflect_g, reflect_b, refract_color, mesh_color, mesh_emission);
    }
}

// The stride-12 per-vertex RGBA of the current hit, (1, 1, 1, 1) for any other stride, read from
// the same buffers as currentTriangleGeometry. Shadow rays tint and fade by it like camera rays.
__device__ float4 currentVertexRgba() {
    const float* vertices;
    const unsigned int* indices;
    unsigned int stride;
    const InstanceMaterial* mat = (params.use_ias && params.instance_materials)
        ? &params.instance_materials[optixGetInstanceId()] : nullptr;
    if (mat && mat->vertices && mat->indices) {
        vertices = mat->vertices; indices = mat->indices; stride = mat->vertex_stride;
    } else {
        const TriangleHitGroupData* hit_data =
            reinterpret_cast<const TriangleHitGroupData*>(optixGetSbtDataPointer());
        vertices = hit_data->vertices; indices = hit_data->indices; stride = hit_data->vertex_stride;
    }
    if (stride < VERTEX_STRIDE_WITH_RGBA) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    const unsigned int prim_idx = optixGetPrimitiveIndex();
    const float2 barycentrics = optixGetTriangleBarycentrics();
    const float* v0 = &vertices[indices[prim_idx * 3 + 0] * stride];
    const float* v1 = &vertices[indices[prim_idx * 3 + 1] * stride];
    const float* v2 = &vertices[indices[prim_idx * 3 + 2] * stride];
    float alpha;
    float4 rgba;
    interpolateVertexColour(v0, v1, v2, 1.0f - barycentrics.x - barycentrics.y, barycentrics.x,
                            barycentrics.y, stride, alpha, rgba);
    return rgba;
}

// A material colour multiplied by a per-vertex RGBA: rgb tints, alpha scales opacity.
__device__ float4 tintedBy(const float4& colour, const float4& rgba) {
    return make_float4(colour.x * rgba.x, colour.y * rgba.y, colour.z * rgba.z, colour.w * rgba.w);
}

// The current hit's geometry, read as __closesthit__triangle reads it: from the instance's own
// buffers in IAS mode, else from the SBT hit group.
__device__ TriangleGeometry currentTriangleGeometry() {
    if (params.use_ias && params.instance_materials) {
        const InstanceMaterial& mat = params.instance_materials[optixGetInstanceId()];
        if (mat.vertices && mat.indices)
            return getTriangleGeometry(mat.vertices, mat.indices, mat.vertex_stride);
    }
    return getTriangleGeometry(
        reinterpret_cast<const TriangleHitGroupData*>(optixGetSbtDataPointer()));
}

//==============================================================================
// Triangle shadow ray anyhit - accumulates attenuation through transparent meshes
//==============================================================================
extern "C" __global__ void __anyhit__triangle_shadow() {
    // A partly present instance (setInstanceCoverage) casts a correspondingly weaker shadow.
    const float coverage = getInstanceCoverage();

    float4 material_color;
    float material_ior;
    getInstanceMaterial(material_color, material_ior);
    material_color = tintedBy(material_color, currentVertexRgba());

    // Glass that bends the light of the ray's light (caustics off, optix-jni#132) casts the
    // physical shadow of the transparent-shadows model whether or not that mode is on.
    const bool bends_light = glassBendsLight(material_color.w, material_ior);

    // Without transparent shadows the first hit decides (closesthit), except for a partly
    // present instance: stopping the ray there would charge it its coverage and never test what
    // lies behind it. The hole caps of a fractional sponge fade out this way, and light came
    // through the tunnel walls behind them (menger#57).
    const bool partly_present = coverage < FULLY_PRESENT_COVERAGE;
    if (!params.transparent_shadows_enabled && !partly_present && !bends_light) return;

    // A back-face hit is the ray leaving the mesh.
    const bool front_face = optixGetHitKind() != OPTIX_HIT_KIND_TRIANGLE_BACK_FACE;

    const float alpha = shadowOpacity(material_color.w, material_ior) * coverage;
    if (alpha >= 1.0f - RayTracingConstants::SHADOW_OPAQUE_ALPHA_EPSILON) {  // Opaque: a front face is accepted, closesthit shadows fully
        if (!front_face) optixIgnoreIntersection();
        return;
    }

    if (!params.transparent_shadows_enabled && !bends_light) {
        // What the first-hit shadow charged: the surface's opacity, the same in every channel and
        // for either face (a hole cap is a film; the ray crosses each one), but the ray goes on.
        accumulateShadowAttenuation(alpha, make_float4(0.f, 0.f, 0.f, 1.f));
        optixIgnoreIntersection();
        return;
    }

    // Refractive glass with a frame charges what lies between its entry and exit faces; any
    // other transparent mesh its front faces' surface model. Entry and exit come from the
    // vertex normal, as the camera ray's refraction takes them, not from the hit kind: on
    // menger's volume sponge the two disagree for some faces, and a face counted with the wrong
    // sign leaves an entry unpaired (its shadow turned the complementary colour).
    const TriangleGeometry geom = currentTriangleGeometry();
    const float cos_air = fabsf(dot(normalize(optixGetWorldRayDirection()), geom.normal));
    if (!accumulateMeshShadowPath(material_color, material_ior, coverage, geom.entering, cos_air)
        && front_face)
        accumulateTransparentShadow(material_color, alpha, material_ior, coverage);
    if (bends_light) markGlassCrossed();
    optixIgnoreIntersection();
}

//==============================================================================
// Triangle shadow ray closest hit - marks ray as occluded
//==============================================================================
extern "C" __global__ void __closesthit__triangle_shadow() {
    float4 material_color;
    float material_ior;
    getInstanceMaterial(material_color, material_ior);
    material_color = tintedBy(material_color, currentVertexRgba());
    setShadowPayload(shadowOpacity(material_color.w, material_ior) * getInstanceCoverage(), material_color);
}
