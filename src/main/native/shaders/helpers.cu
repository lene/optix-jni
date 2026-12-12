#include "../include/EnvMapMapping.h"
#include "../include/SpectralColor.h"
#include "../include/TraceDepthPacking.h"

// Beer-Lambert Law: I(d) = I₀ · exp(-α · d)
// Where:
//   I₀ = initial intensity
//   α = absorption coefficient (derived from color RGB and alpha)
//   d = distance traveled through medium
//
// Alpha interpretation (standard graphics convention):
//   alpha=1.0 → fully opaque (maximum absorption)
//   alpha=0.0 → fully transparent (no absorption)
//
// Color interpretation (RGB):
//   Each channel controls wavelength-dependent absorption
//   RGB(1,1,1) → no color tint (white/gray when opaque)
//   RGB(1,0,0) → absorbs green/blue, shows red (red tinted when opaque)

//==============================================================================
// Trace depth payload (payload 3)
//==============================================================================

// Payload 3 of a radiance ray carries three values, laid out by include/TraceDepthPacking.h
// (host-testable): the bounce depth that params.max_ray_depth budgets (reflections/refractions),
// how many optixTrace calls are nested on the stack for this ray (including its own), and the
// ray's weight. Pass-through rays (transparent and coverage-blended faces) deliberately don't
// spend bounces, so only the nesting count bounds them; before this, nothing did, and a ray
// crossing enough see-through faces (a fractional sponge) nested past the pipeline's compiled
// maxTraceDepth -- undefined behaviour, observed as intermittent CUDA 700/719 (usability review
// 2026-09, F11). Every radiance trace from a hit or miss program now goes through
// canNest()/child(), and one level is kept free for the child hit's shadow ray. Hit programs
// read the bounce depth with bounce(optixGetPayload_3()).
//
// The weight is the product of the blend factors of all branches above the ray (1.0 for a primary
// ray). A branch whose weight would fall below params.min_ray_weight is not traced
// (worthTracing): without that, a stack of L semi-transparent metallic faces cost rays in the
// order of L^max_ray_depth, because each face traces a reflection ray AND a pass-through ray
// (optix-jni#118).
namespace TraceDepth {
    // Only valid inside the closest-hit / miss program of a radiance ray.
    __forceinline__ __device__ bool canNest() {
        return nesting(optixGetPayload_3()) + 2u <= PIPELINE_MAX_TRACE_DEPTH;
    }
    // The payload of a ray traced from this hit, carrying `weight_factor` of this ray's weight.
    __forceinline__ __device__ unsigned int child(unsigned int bounce_depth, float weight_factor = 1.0f) {
        return childOf(optixGetPayload_3(), bounce_depth, weight_factor);
    }
    // Whether a branch carrying `weight_factor` of this ray's weight is heavy enough to trace.
    __forceinline__ __device__ bool worthTracing(float weight_factor) {
        return weight(optixGetPayload_3()) * weight_factor >= params.min_ray_weight;
    }
}

//==============================================================================
// Shadow Payload Helper
//==============================================================================

/**
 * Add optical depth to a shadow ray. While the ray traverses, payloads 0-2 hold the optical
 * depth tau per channel (transmission = exp(-tau)); __miss__shadow turns it into attenuation.
 * A sum does not depend on the order any-hit sees the hits in, so a mesh can add -sigma * t at
 * each entry face and +sigma * t at each exit face and get sigma times the length inside it
 * (accumulateMeshShadowPath). A product of exp(+sigma * t) factors could overflow first.
 */
__device__ void addShadowDepth(float3 tau) {
    optixSetPayload_0(__float_as_uint(__uint_as_float(optixGetPayload_0()) + tau.x));
    optixSetPayload_1(__float_as_uint(__uint_as_float(optixGetPayload_1()) + tau.y));
    optixSetPayload_2(__float_as_uint(__uint_as_float(optixGetPayload_2()) + tau.z));
}

/**
 * Accumulate shadow attenuation through a transparent surface: per channel the ray keeps
 * 1 - alpha * (1 - color_ch) of its light (the old screen blend, as optical depth).
 *
 * @param alpha Material opacity [0,1]
 * @param color Material RGBA color (RGB used for per-wavelength attenuation)
 */
__device__ float surfaceShadowDepth(float alpha, float channel) {
    return -logf(fmaxf(1.0f - alpha * (1.0f - channel), SHADOW_MIN_TRANSMISSION));
}

__device__ void accumulateShadowAttenuation(float alpha, const float4& color) {
    addShadowDepth(make_float3(surfaceShadowDepth(alpha, color.x),
                               surfaceShadowDepth(alpha, color.y),
                               surfaceShadowDepth(alpha, color.z)));
}

/** The attenuation (0 = lit, 1 = blocked) a ray's accumulated optical depth leaves. A negative
 * total only arises when the ray ends inside a mesh (a light inside glass): counted as none. */
__device__ float shadowAttenuationFromDepth(float tau) {
    return 1.0f - expf(-fmaxf(tau, 0.0f));
}

/**
 * With caustics on, the light a refractive object lets through reaches the floor as photons, so
 * the direct shadow of the light those photons come from must block all of it: letting the direct
 * light through as well counted it twice (menger#150: caustics plus direct reached 1.16 of the
 * bare floor). A non-refractive transparent object (tinted film, IOR <= 1.05) casts no caustic,
 * and a shadow ray to another light or an ambient/IBL ray is not covered by photons; those keep
 * their transparent shadow. Only valid in a shadow program (reads the ray's payload 3).
 */
__device__ bool causticsCarryTransmittedLight(float ior) {
    return (optixGetPayload_3() & SBTConstants::SHADOW_FLAG_PHOTON_LIGHT) != 0u
        && ior > MaterialConstants::IOR_REFRACTIVE_MIN;
}

/**
 * Glass: a refractive (IOR above IOR_REFRACTIVE_MIN) material that is not opaque and not a thin
 * film. An opaque object blocks the light, and a film is a sheet that light passes straight
 * through (optix-jni#113), neither bends it out of its shadow. One definition for the glass a
 * shadow ray crosses (glassBendsLight) and the glass a shadow ray starts on (shadowReceiverOf).
 */
__device__ bool isGlassMaterial(float alpha, float ior, float film_thickness) {
    return ior > MaterialConstants::IOR_REFRACTIVE_MIN
        && alpha < 1.0f - RayTracingConstants::SHADOW_OPAQUE_ALPHA_EPSILON
        && film_thickness <= 0.0f;
}

/**
 * Without caustics, a shadow ray is a straight line, but glass bends the light that crosses it:
 * the share it bends out of the shadow lands elsewhere, and only photons could say where
 * (optix-jni#132). A shadow ray to a light, with caustics off, carries SHADOW_FLAG_GLASS_BENDS_LIGHT;
 * it is then charged the Fresnel and absorption losses of the glass it crosses and, once, the
 * light bent away (GlassShadowConstants::RETENTION), unless it starts on glass itself (see
 * ShadowReceiver). Ambient-occlusion rays and rays with caustics on do not carry the flag.
 * Only valid in a shadow program (reads the ray's payload 3 and the hit instance).
 */
__device__ bool glassBendsLight(float alpha, float ior) {
    if ((optixGetPayload_3() & SBTConstants::SHADOW_FLAG_GLASS_BENDS_LIGHT) == 0u) return false;
    const float film_thickness = params.use_ias && params.instance_materials
        ? params.instance_materials[optixGetInstanceId()].film_thickness : 0.0f;
    return isGlassMaterial(alpha, ior, film_thickness);
}

/** The ray crossed glass that bends the light: __miss__shadow charges the bent-away share. */
__device__ void markGlassCrossed() {
    optixSetPayload_3(optixGetPayload_3() | SBTConstants::SHADOW_FLAG_CROSSED_GLASS);
}

/** Optical depth of the light a ray's glass bent out of the shadow, 0 if it crossed none. */
__device__ float bentLightDepth() {
    return (optixGetPayload_3() & SBTConstants::SHADOW_FLAG_CROSSED_GLASS) != 0u
        ? -logf(GlassShadowConstants::RETENTION) : 0.0f;
}

/** The opacity of an occluder's shadow, `alpha` unless caustics carry the light through it. */
__device__ float shadowOpacity(float alpha, float ior) {
    return causticsCarryTransmittedLight(ior) ? 1.0f : alpha;
}

/**
 * Compute effective shadow opacity for a material.
 *
 * For dielectrics (IOR > 1.0), the shadow should reflect Fresnel surface losses,
 * not the near-zero surface alpha used for sphere-outline visibility.  Clear glass
 * (IOR 1.5, alpha 0.02) blocks ~8% of direct light, not 2%.
 *
 * Formula: F₀ = ((ior-1)/(ior+1))² — Fresnel normal-incidence reflectance.
 * Transmission through two surfaces: T = (1-F₀)².
 * Shadow = 1 - T = 1 - (1-F₀)², floored by the material alpha (honours tinted glass).
 *
 * @param alpha Material surface alpha [0,1]
 * @param ior   Index of refraction
 * @return Effective shadow opacity for direct-light attenuation
 */
__device__ float effectiveShadowAlpha(float alpha, float ior) {
    if (causticsCarryTransmittedLight(ior)) return 1.0f;
    if (ior <= 1.0f) return alpha;  // Metal or non-refractive — use alpha as-is
    const float f0      = (ior - 1.0f) / (ior + 1.0f);
    const float fresnel = 1.0f - (1.0f - f0 * f0) * (1.0f - f0 * f0);
    return fmaxf(fresnel, alpha);  // Floor: at least Fresnel; tinted glass can go higher
}

/**
 * Set a shadow ray's attenuation when it stops at an occluder (the shadow closest-hit).
 *
 * The same in every channel: the occluder's opacity. With transparent shadows the any-hit
 * programs pass every transparent surface on (their colour goes into the optical depth, see
 * addShadowDepth), so a closest-hit is only ever reached for an opaque occluder, which blocks
 * all light. Charging it (1 - colour) per channel, as this did, let an opaque cyan sphere pass
 * green and blue and an opaque grey floor pass 31% of a light it blocks (menger, 2026-10-23).
 *
 * Attenuation semantics: 0.0 = channel passes through, 1.0 = channel fully blocked.
 *
 * @param alpha Occluder opacity [0,1] (0=transparent, 1=opaque)
 * @param color Unused; kept because custom-geometry shaders built against this file (menger's
 *              4D IFS programs) call the two-argument form.
 */
__device__ void setShadowPayload(float alpha, const float4& /* color */) {
    optixSetPayload_0(__float_as_uint(alpha));
    optixSetPayload_1(__float_as_uint(alpha));
    optixSetPayload_2(__float_as_uint(alpha));
}

//==============================================================================
// Shadow Ray Tracing Helper
//==============================================================================

/**
 * What a shadow ray goes to; decides how glass in its way is charged.
 *  - LIGHT: a light caustic photons are not emitted from (see glassBendsLight)
 *  - PHOTON_LIGHT: the light caustic photons are emitted from; with caustics on, the photons already
 *    carry its light through a refractive object (see causticsCarryTransmittedLight)
 *  - SKY: a distributed light (the sky of an environment map): glass bends light out of its shadow but
 *    other directions of the sky bend as much into it, so it keeps the plain transparent shadow
 */
enum class ShadowRayTarget { LIGHT, PHOTON_LIGHT, SKY };

/**
 * What the shadow ray starts on; decides whether the glass in its way is charged the retention.
 *  - SOLID: any surface but glass (opaque of any IOR, metals, a non-refractive tint, a thin film)
 *  - GLASS: a surface for which isGlassMaterial is true, shaded by direct light where the ray depth
 *    runs out, or by a primitive (cylinder) that shades every material as a solid. Its shadow rays
 *    carry no SHADOW_FLAG_GLASS_BENDS_LIGHT: the glass in their way shadows as it did before
 *    optix-jni#132 (alpha opacity with plain shadows, Fresnel and absorption with transparent
 *    shadows) and is not charged GlassShadowConstants::RETENTION. The retention was measured
 *    against a diffuse floor, and pbrt's glass has no direct-light term to darken.
 */
enum class ShadowReceiver { SOLID, GLASS };

/** The receiver of the shadow rays of a surface with this material. */
__device__ ShadowReceiver shadowReceiverOf(float alpha, float ior, float film_thickness) {
    return isGlassMaterial(alpha, ior, film_thickness) ? ShadowReceiver::GLASS : ShadowReceiver::SOLID;
}

/**
 * Trace a shadow ray to determine visibility between hit point and light.
 *
 * Casts a shadow ray from the surface toward the light source to check
 * for occlusion. Handles transparent surfaces with Beer-Lambert absorption.
 * Returns per-channel (RGB) shadow factors for colored transparent shadows.
 *
 * @param hit_point Surface position where shadow ray originates
 * @param normal Surface normal (for offset to avoid self-intersection)
 * @param light_dir Direction to light source (normalized)
 * @param target What the ray goes to (see ShadowRayTarget)
 * @param receiver What the ray starts on (see ShadowReceiver)
 * @return float3 per-channel shadow factors in range [0, 1] where 0=fully shadowed, 1=fully lit
 */
__device__ float3 traceShadowRay(
    const float3& hit_point,
    const float3& normal,
    const float3& light_dir,
    ShadowRayTarget target = ShadowRayTarget::LIGHT,
    ShadowReceiver receiver = ShadowReceiver::SOLID
) {
    const float3 shadow_origin = hit_point + normal * SHADOW_RAY_OFFSET;
    unsigned int shadow_p0 = 0, shadow_p1 = 0, shadow_p2 = 0;
    unsigned int shadow_p3 = 0u;
    if (params.caustics.enabled) {
        if (target == ShadowRayTarget::PHOTON_LIGHT) shadow_p3 = SBTConstants::SHADOW_FLAG_PHOTON_LIGHT;
    } else if (target != ShadowRayTarget::SKY && receiver != ShadowReceiver::GLASS) {
        shadow_p3 = SBTConstants::SHADOW_FLAG_GLASS_BENDS_LIGHT;
    }

    optixTrace(
        params.handle,
        shadow_origin,
        light_dir,
        SHADOW_RAY_OFFSET,
        SHADOW_RAY_MAX_DISTANCE,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        params.sbt_base_offset + SBTConstants::RAY_TYPE_SHADOW,
        SBTConstants::STRIDE_RAY_TYPES,
        SBTConstants::MISS_SHADOW,
        shadow_p0, shadow_p1, shadow_p2, shadow_p3
    );

    const float3 shadow_factor = make_float3(
        SBTConstants::SHADOW_FACTOR_FULLY_LIT - __uint_as_float(shadow_p0),
        SBTConstants::SHADOW_FACTOR_FULLY_LIT - __uint_as_float(shadow_p1),
        SBTConstants::SHADOW_FACTOR_FULLY_LIT - __uint_as_float(shadow_p2)
    );

    if (params.stats) {
        atomicAdd(&params.stats->shadow_rays, 1ULL);
        atomicAdd(&params.stats->total_rays, 1ULL);
    }

    return shadow_factor;
}

//==============================================================================
// Lighting Calculation Helpers
//==============================================================================

/**
 * Create an orthonormal tangent basis from a surface normal.
 * Used to sample points on area light disks.
 *
 * @param n  Input normal (must be normalized)
 * @param t  Output tangent vector
 * @param b  Output bitangent vector
 */
__device__ void createONBFromNormal(const float3& n, float3& t, float3& b) {
    if (fabsf(n.x) > fabsf(n.z))
        t = normalize(make_float3(-n.y, n.x, 0.0f));
    else
        t = normalize(make_float3(0.0f, -n.z, n.y));
    b = cross(n, t);
}

/**
 * Sample a point on an area light disk using stratified + pixel-hash jitter.
 *
 * Divides the disk into equal-area radial strata (one per sample), then applies
 * a per-pixel hash so adjacent pixels get different jitter — no structured noise.
 * Deterministic: same pixel + same sample index always returns the same point.
 *
 * @param center       Disk center in world space
 * @param t            Disk tangent vector (from createONBFromNormal)
 * @param b            Disk bitangent vector
 * @param radius       Disk radius in world units
 * @param sample_idx   Sample index [0, total_samples)
 * @param total_samples Total number of samples
 * @param pixel        Launch index (pixel coordinates) used as hash seed
 * @return             Sampled world-space point on the disk
 */
__device__ float3 sampleDiskPoint(
    const float3& center, const float3& t, const float3& b,
    float radius, int sample_idx, int total_samples, uint2 pixel
) {
    const unsigned int seed = pixel.x * 1973u + pixel.y * 9277u
                            + static_cast<unsigned int>(sample_idx) * 26699u;
    const float u = static_cast<float>(seed ^ (seed >> 16)) / 4294967296.0f;
    const float v = static_cast<float>((seed * 2654435761u) ^ (seed >> 13)) / 4294967296.0f;
    // Equal-area stratification: sqrt maps uniform-in-area to radius
    const float r = radius * sqrtf((static_cast<float>(sample_idx) + u)
                                   / static_cast<float>(total_samples));
    const float theta = 2.0f * M_PI * v;
    return center + r * (cosf(theta) * t + sinf(theta) * b);
}

/**
 * Trace multiple shadow rays to a disk area light and return the per-channel average.
 *
 * Each ray is cast to a stratified sample on the disk surface. Shadow factors are
 * accumulated via the full anyhit chain (colored shadows remain intact) and averaged
 * per-channel across all samples.
 *
 * @param hit_point  Shaded surface point
 * @param normal     Surface normal at hit_point
 * @param light      Area light (must have type == AREA, shape == DISK)
 * @param target     See traceShadowRay
 * @param receiver   See traceShadowRay
 * @return           Per-channel average shadow factor (0=fully shadowed, 1=fully lit)
 */
__device__ float3 traceAreaLightShadow(
    const float3& hit_point,
    const float3& normal,
    const Light& light,
    ShadowRayTarget target = ShadowRayTarget::LIGHT,
    ShadowReceiver receiver = ShadowReceiver::SOLID
) {
    const float3 disk_center = make_float3(light.position[0], light.position[1], light.position[2]);
    const float3 disk_normal = make_float3(light.normal[0], light.normal[1], light.normal[2]);
    float3 t, b;
    createONBFromNormal(disk_normal, t, b);

    const uint2 pixel = make_uint2(optixGetLaunchIndex().x, optixGetLaunchIndex().y);
    float3 total_shadow = make_float3(0.0f, 0.0f, 0.0f);
    const int n = light.shadow_samples;

    for (int s = 0; s < n; ++s) {
        const float3 sample_pt = sampleDiskPoint(disk_center, t, b, light.radius, s, n, pixel);
        const float3 to_sample = sample_pt - hit_point;
        const float dist = length(to_sample);
        if (dist < RayTracingConstants::RAY_PARALLEL_THRESHOLD) continue;
        const float3 dir = to_sample / dist;
        total_shadow = total_shadow + traceShadowRay(hit_point, normal, dir, target, receiver);
    }
    // Per-channel average — preserves colored shadow tinting
    return total_shadow / static_cast<float>(n);
}

/**
 * Calculate light direction and attenuation for directional light.
 */
__device__ void getDirectionalLightParams(
    const Light& light,
    float3& light_dir,
    float& attenuation
) {
    // light.direction is the direction the light TRAVELS (e.g. (0,-1,0) shines straight down),
    // the same convention caustic photon emission (emitDirectionalPhoton) uses. Shading and
    // shadow rays need the direction TO the light, i.e. its negation. This function used to
    // read the field as "toward the light" while photon emission read it as the travel
    // direction, so every scene lit its surfaces from the opposite side to its caustics.
    light_dir = normalize(make_float3(
        -light.direction[0],
        -light.direction[1],
        -light.direction[2]
    ));
    attenuation = 1.0f;  // No distance falloff for directional lights
}

/**
 * Calculate light direction and attenuation for point light.
 */
__device__ void getPointLightParams(
    const Light& light,
    const float3& hit_point,
    float3& light_dir,
    float& attenuation
) {
    const float3 light_pos = make_float3(
        light.position[0],
        light.position[1],
        light.position[2]
    );
    const float3 to_light = light_pos - hit_point;
    const float distance = length(to_light);
    light_dir = to_light / distance;  // Normalize

    // Inverse-square law: I = I₀ / (1 + d²)
    attenuation = 1.0f / (1.0f + distance * distance);
}

/**
 * Calculate diffuse term (Lambertian: N · L).
 */
__device__ float calculateDiffuseTerm(
    const float3& normal,
    const float3& light_dir,
    bool double_sided
) {
    if (double_sided) {
        // Double-sided surface (e.g., plane): use absolute value
        const float raw_ndotl = dot(normal, light_dir);
        return fabsf(raw_ndotl);
    } else {
        // Single-sided surface (e.g., sphere): clamp to [0, ∞)
        return fmaxf(0.0f, dot(normal, light_dir));
    }
}

//==============================================================================
// Direct-light specular of opaque dielectrics (optix-jni#105)
//==============================================================================

/**
 * Map perceptual roughness [0,1] to GGX alpha (Disney/UE4 remap: alpha = roughness^2).
 * Keeps roughness perceptually linear -- roughness=0.3 vs 0.5 are visibly, not marginally,
 * different. Shared by the opaque-dielectric highlight (ggxSpecular) and the caustics photon
 * pass's GGX sampling (caustics_ppm.cu), so `roughness` reads the same in both.
 */
__device__ float alphaFromRoughness(float roughness) {
    return roughness * roughness;
}

/**
 * The specular lobe of an opaque dielectric: everything its direct-light highlight needs
 * besides the light. A lobe with specular 0 reflects nothing at any angle, so a surface shaded
 * with it looks exactly as it did before this term existed.
 */
struct SpecularLobe {
    float3 to_viewer;  // unit vector from the hit point back along the incoming ray
    float specular;    // 0..1; normal-incidence reflectance DIELECTRIC_F0_PER_SPECULAR * specular
    float roughness;   // perceptual 0..1; GGX alpha = alphaFromRoughness(roughness)
};

/**
 * The lobe a material is shaded with. Only a dielectric has one: a metal (metallic > 0) keeps
 * the reflection-only look of handleMetallicOpaque wherever a shader falls back to diffuse
 * shading for it (max depth, a cone or cylinder seen in a reflection).
 */
__device__ SpecularLobe specularLobe(
    const float3& ray_direction, float specular, float roughness, float metallic
) {
    const float dielectric_specular = metallic > 0.0f ? 0.0f : specular;
    return SpecularLobe{normalize(ray_direction) * -1.0f, dielectric_specular, roughness};
}

/** The lobe of a surface shaded diffuse only (metals' diffuse share, custom callers). */
__device__ SpecularLobe noSpecularLobe() {
    return SpecularLobe{make_float3(0.0f, 0.0f, 0.0f), 0.0f, 1.0f};
}

/**
 * GGX (Trowbridge-Reitz) microfacet highlight of one light on an opaque dielectric: the
 * Cook-Torrance BRDF with the height-correlated Smith visibility term (Heitz 2014) and Schlick
 * Fresnel, times N.L -- the factor the light's radiance (colour * intensity * attenuation *
 * shadow) is multiplied by. 0 for a light or a viewer below the surface.
 *
 * Units: calculateSurfaceLighting shades diffuse as albedo * E, i.e. the Lambert BRDF albedo/pi
 * lit by pi * E. The specular BRDF is lit by the same pi * E, so the highlight keeps the
 * proportion to the diffuse the two BRDFs give it.
 *
 * Fresnel: plain Schlick, F = F0 + (1 - F0) * (1 - V.H)^5 with F0 = 0.08 * specular (Disney).
 * With F90 = 1 even F0 = 0 would reflect at grazing angles, so a specular-0 surface must not
 * evaluate this: calculateSurfaceLighting skips the lobe then (has_specular).
 *
 * @param normal    Unit surface normal on the viewer's side
 * @param to_light  Unit direction from the surface to the light
 */
__device__ float ggxSpecular(
    const float3& normal, const float3& to_light, const SpecularLobe& lobe
) {
    const float n_dot_l = dot(normal, to_light);
    const float n_dot_v = dot(normal, lobe.to_viewer);
    if (n_dot_l <= 0.0f || n_dot_v <= 0.0f) return 0.0f;

    const float3 half_vector = normalize(to_light + lobe.to_viewer);
    const float n_dot_h = fmaxf(dot(normal, half_vector), 0.0f);
    const float v_dot_h = fmaxf(dot(lobe.to_viewer, half_vector), 0.0f);

    const float alpha = alphaFromRoughness(fmaxf(lobe.roughness, MIN_SPECULAR_ROUGHNESS));
    const float alpha_sq = alpha * alpha;

    const float d_denom = n_dot_h * n_dot_h * (alpha_sq - 1.0f) + 1.0f;
    const float distribution = alpha_sq / (M_PIf * d_denom * d_denom);

    const float smith_v = n_dot_l * sqrtf(n_dot_v * n_dot_v * (1.0f - alpha_sq) + alpha_sq);
    const float smith_l = n_dot_v * sqrtf(n_dot_l * n_dot_l * (1.0f - alpha_sq) + alpha_sq);
    const float visibility = 0.5f / (smith_v + smith_l);

    const float f0 = DIELECTRIC_F0_PER_SPECULAR * lobe.specular;
    const float grazing = 1.0f - v_dot_h;
    const float grazing_sq = grazing * grazing;
    const float fresnel = f0 + (1.0f - f0) * grazing_sq * grazing_sq * grazing;

    return M_PIf * distribution * visibility * fresnel * n_dot_l;
}

// ---------------------------------------------------------------------------
// Pseudo-random number generation (tea4 + LCG from NVIDIA OptiX samples)
// ---------------------------------------------------------------------------

static __forceinline__ __device__ unsigned int tea4(unsigned int v0, unsigned int v1) {
    unsigned int s0 = 0u;
    for (int n = 0; n < 4; ++n) {
        s0  += 0x9e3779b9u;
        v0  += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
        v1  += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);
    }
    return v0;
}

static __forceinline__ __device__ float lcg(unsigned int& prev) {
    prev = 1664525u * prev + 1013904223u;
    return static_cast<float>(prev & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

// ---------------------------------------------------------------------------
// IBL: importance-sample the env map using pre-computed CDF textures.
// Returns env radiance * ibl_strength; sets light_dir_out and pdf_out.
// Call only when params.ibl_enabled and params.env_cdf_marginal != 0.
// ---------------------------------------------------------------------------

// Solid-angle PDF of the env-map strategy for the texel (col, row): the luminance share of the
// texel divided by its solid angle. Piecewise constant over the texel. Zero at the poles, where
// sin(theta) vanishes.
static __device__ float envTexelPdf(int col, int row) {
    const float v         = (static_cast<float>(row) + 0.5f) / static_cast<float>(params.env_height);
    const float sin_theta = envUvSinTheta(v);  // pdf Jacobian
    // env_pdf uses normalizedCoords=0 (pixel coords); use (col, row) not (u, v).
    const float lum_pdf   = tex2D<float>(params.env_pdf,
                                         static_cast<float>(col) + 0.5f,
                                         static_cast<float>(row) + 0.5f);
    const float area      = static_cast<float>(params.env_width * params.env_height);
    // Solid-angle PDF: lum_pdf * W * H / (2π² * sin_theta)
    return (sin_theta > 1.0e-4f)
        ? lum_pdf * area / (2.0f * M_PIf * M_PIf * sin_theta)
        : 0.0f;
}

// The texel of the env map that `dir` (a unit vector) lies in.
static __device__ int2 envTexelAtDirection(const float3& dir) {
    const float2 uv = envDirToUv(dir);
    return make_int2(
        min(max(static_cast<int>(uv.x * static_cast<float>(params.env_width)), 0), params.env_width - 1),
        min(max(static_cast<int>(uv.y * static_cast<float>(params.env_height)), 0), params.env_height - 1));
}

// The env-map strategy's PDF for the direction `dir`: that of the texel it lies in.
static __device__ float envPdfAtDirection(const float3& dir) {
    const int2 texel = envTexelAtDirection(dir);
    return envTexelPdf(texel.x, texel.y);
}

// Whether the env texel (col, row) is inside the sun exclusion cone (setIBLSunExclusion).
static __device__ bool envTexelExcluded(int col, int row) {
    return envTexelInCone(col, row, params.env_width, params.env_height,
                          params.ibl_exclude_dir, params.ibl_exclude_cos);
}

// Env radiance of the texel `dir` lies in, times ibl_strength. Read at the texel's centre, not
// filtered: the env-map strategy only ever draws texels, so its PDF is zero where a filtered read
// would blur light beyond the edge of a bright texel, and the cosine strategy would count that light
// with weight 1 on top of the texel itself (a +10 % bias on a small bright patch).
static __device__ float3 envRadianceAtDirection(const float3& dir) {
    const int2   texel_index = envTexelAtDirection(dir);
    if (envTexelExcluded(texel_index.x, texel_index.y)) return make_float3(0.0f, 0.0f, 0.0f);
    const float4 texel = tex2D<float4>(
        params.env_map_texture,
        (static_cast<float>(texel_index.x) + 0.5f) / static_cast<float>(params.env_width),
        (static_cast<float>(texel_index.y) + 0.5f) / static_cast<float>(params.env_height));
    return make_float3(texel.x, texel.y, texel.z) * params.ibl_strength;
}

// Salts the cosine strategy's random numbers apart from the env-map strategy's.
constexpr unsigned int IBL_COSINE_SEED_SALT = 0x9E3779B9u;

// Per-pixel seed: varies across pixels, accumulation frames, and IBL samples.
// Multiplicative stride (ibl_samples) ensures no aliasing between frame and
// sample dimensions when accumulation > 1 is eventually enabled.
// +1u avoids key2=0 when frame_seed_offset=0 and sample_index=0.
static __device__ unsigned int iblSeed(int sample_index, unsigned int salt) {
    const uint3 idx = optixGetLaunchIndex();
    return tea4(
        idx.x + idx.y * static_cast<unsigned int>(params.image_width),
        params.frame_seed_offset * static_cast<unsigned int>(params.ibl_samples)
            + static_cast<unsigned int>(sample_index) + 1u + salt);
}

static __device__ float3 sampleEnvLight(float3& light_dir_out, float& pdf_out,
                                         int sample_index) {
    unsigned int seed = iblSeed(sample_index, 0u);

    // 1. Sample row v from marginal CDF (binary search on 1D texture)
    const float xi_v = lcg(seed);
    int lo = 0, hi = params.env_height - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (tex1D<float>(params.env_cdf_marginal,
                         static_cast<float>(mid) + 0.5f) < xi_v)
            lo = mid + 1;
        else
            hi = mid;
    }
    const int   row = lo;
    const float v   = (static_cast<float>(row) + 0.5f)
                    / static_cast<float>(params.env_height);

    // 2. Sample column u from conditional CDF for this row
    const float xi_u = lcg(seed);
    lo = 0; hi = params.env_width - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (tex2D<float>(params.env_cdf_cond,
                         static_cast<float>(mid)  + 0.5f,
                         static_cast<float>(row)  + 0.5f) < xi_u)
            lo = mid + 1;
        else
            hi = mid;
    }
    const int   col = lo;
    const float u   = (static_cast<float>(col) + 0.5f)
                    / static_cast<float>(params.env_width);

    // 3. Convert (u,v) → world-space direction. Must be the exact inverse of the
    // background's mapping (envDirToUv, EnvMapMapping.h) — optix-jni#112.
    light_dir_out = envUvToDir(u, v);

    // 4. Env map radiance at (u,v); none inside the sun exclusion cone (the CDF never picks it)
    const float4 texel   = envTexelExcluded(col, row)
        ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
        : tex2D<float4>(params.env_map_texture, u, v);

    // 5. Solid-angle PDF of the texel
    pdf_out = envTexelPdf(col, row);

    return make_float3(texel.x, texel.y, texel.z) * params.ibl_strength;
}

// ---------------------------------------------------------------------------
// Ambient occlusion (optix-jni#106): weights the ambient fill by sky visibility
// ---------------------------------------------------------------------------

// Seed key distinct from the IBL sampler's (which keys on frame and sample index) and the
// stride between accumulation frames.
constexpr unsigned int AO_SEED_KEY = 0xA0A0A0A0u;
constexpr unsigned int AO_FRAME_SEED_STRIDE = 7919u;
constexpr float AO_GOLDEN_RATIO_CONJUGATE = 0.6180339887f;  // low-discrepancy step in [0, 1)

// Hashes the position bits. A hit point differs between antialiasing subsamples, bounces and
// objects, so the pixel index alone would give them all the same samples.
static __forceinline__ __device__ unsigned int hashPosition(const float3& p) {
    return (__float_as_uint(p.x) * 73856093u) ^ (__float_as_uint(p.y) * 19349663u)
         ^ (__float_as_uint(p.z) * 83492791u);
}

// Seed for one hit's samples: varies per pixel, per hit point and per accumulation frame, and is
// the same every time the same frame is rendered.
static __device__ unsigned int ambientSeed(const float3& hit_point) {
    const uint3 idx = optixGetLaunchIndex();
    return tea4(idx.x + idx.y * static_cast<unsigned int>(params.image_width),
                hashPosition(hit_point) + params.frame_seed_offset * AO_FRAME_SEED_STRIDE
                    + AO_SEED_KEY);
}

// Columns of the strata grid for n samples: the largest divisor of n up to sqrt(n), so that
// columns * rows == n (16 gives 4x4). A prime n has one column; ambientOcclusion then spreads
// the first coordinate by a golden-ratio sequence instead of giving every ray one elevation.
static __forceinline__ __device__ int aoStrataColumns(int n) {
    int columns = static_cast<int>(sqrtf(static_cast<float>(n)));
    while (n % columns != 0) --columns;
    return columns;
}

static __forceinline__ __device__ float fractionalPart(float x) { return x - floorf(x); }

// Cosine-weighted direction around n for the unit-square point (u1, u2).
static __device__ float3 cosineHemisphereDir(const float3& n, float u1, float u2) {
    const float r = sqrtf(u1), phi = 2.0f * M_PIf * u2;
    float3 t, b;
    createONBFromNormal(n, t, b);
    return normalize(t * (r * cosf(phi)) + b * (r * sinf(phi)) + n * sqrtf(fmaxf(0.0f, 1.0f - u1)));
}

// ---------------------------------------------------------------------------
// IBL: the second strategy, cosine-weighted about the normal, and the combination of both
// ---------------------------------------------------------------------------

// A direction cosine-weighted about `normal` (pdf cos/pi), the sample_index-th of this pixel and frame.
static __device__ float3 sampleCosineDirection(const float3& normal, int sample_index) {
    unsigned int seed = iblSeed(sample_index, IBL_COSINE_SEED_SALT);
    const float u1 = lcg(seed), u2 = lcg(seed);
    return cosineHemisphereDir(normal, u1, u2);
}

// Radiance of one IBL candidate direction toward the surface, weighted by the balance heuristic:
// every candidate, whichever strategy drew it, contributes L cos / (pdf_env + pdf_cosine)
// (Veach 1997, one sample per strategy). Summed over one env candidate and one cosine candidate this
// is an unbiased estimate of the integral of L cos over the hemisphere, whose variance is low
// wherever either strategy is: the env-map strategy at a small bright sun, the cosine strategy on
// a smooth sky the sun would otherwise starve of samples. Returns 0 for a candidate that cannot
// light the surface.
static __device__ float3 iblCandidateLighting(
    const float3& hit_point, const float3& normal, const float3& dir, const float3& radiance,
    float pdf_env, float pdf_cosine, bool skip_shadows
) {
    const float cos_theta = fmaxf(0.0f, dot(dir, normal));
    const float pdf_sum = pdf_env + pdf_cosine;
    if (cos_theta < 1.0e-6f || pdf_sum < 1.0e-6f) return make_float3(0.0f, 0.0f, 0.0f);
    if (radiance.x <= 0.0f && radiance.y <= 0.0f && radiance.z <= 0.0f)
        return make_float3(0.0f, 0.0f, 0.0f);  // no light along dir: spare the shadow ray

    const float3 fully_lit = make_float3(1.0f, 1.0f, 1.0f);
    const float3 shadow_factor = (params.shadows_enabled && !skip_shadows)
        ? traceShadowRay(hit_point, normal, dir, ShadowRayTarget::SKY)
        : fully_lit;
    return radiance * shadow_factor * (cos_theta / pdf_sum);
}

// Visibility (0..1) of the sky within tmax along dir: a shadow ray, ended by the nearest opaque
// hit; transparent hits attenuate it by their shadow attenuation.
// Traced like traceShadowRay, without TERMINATE_ON_FIRST_HIT unless the host says every occluder
// of the scene blocks all light (params.occlusion_terminate_on_first_hit, OcclusionRays.h): that
// flag ends the ray at the first opaque hit traversal happens to meet, not the nearest, so which
// transparent hits the any-hit program has charged by then depends on the order the BVH is walked.
// A refitted IAS and a rebuilt one walk it differently, and an object moved in place rendered
// differently from the same scene built fresh (optix-jni#121). With nothing transparent or partly
// covered to charge, every hit gives the same answer and the first one saves the rest of the walk
// (and lets a custom intersection program exit early: optix-jni#145).
// The any-hit programs stay enabled: with transparent shadows on, they also decide which hits
// count at all (back faces of a mesh, the exit of a sphere), and a custom primitive's may do more.
static __device__ float traceOcclusionRay(const float3& origin, const float3& dir, float tmax) {
    unsigned int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    const unsigned int ray_flags = params.occlusion_terminate_on_first_hit
        ? OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT : OPTIX_RAY_FLAG_NONE;
    optixTrace(params.handle, origin, dir, SHADOW_RAY_OFFSET, tmax, 0.0f, OptixVisibilityMask(255),
               ray_flags,
               params.sbt_base_offset + SBTConstants::RAY_TYPE_SHADOW,
               SBTConstants::STRIDE_RAY_TYPES, SBTConstants::MISS_SHADOW, p0, p1, p2, p3);
    // Counted in the total only: these are not rays toward a light, and shadow_rays is zero
    // when shadows are off.
    if (params.stats) {
        atomicAdd(&params.stats->total_rays, 1ULL);
    }
    const float attenuation = (__uint_as_float(p0) + __uint_as_float(p1) + __uint_as_float(p2))
                            / 3.0f;
    return SBTConstants::SHADOW_FACTOR_FULLY_LIT - attenuation;
}

// Share of the cosine-weighted hemisphere above the surface that is open within ao_radius.
// Stratified over a grid of strata shifted by a random offset per hit (a Cranley-Patterson
// rotation): every direction is still uniformly distributed, so the estimate is unbiased, and
// the pattern does not repeat from pixel to pixel. 1.0 exactly when nothing is in the way.
static __device__ float ambientOcclusion(const float3& hit_point, const float3& normal) {
    unsigned int seed = ambientSeed(hit_point);
    const float shift_u = lcg(seed), shift_v = lcg(seed);
    const int samples = params.ambient_ao_samples;
    const int columns = aoStrataColumns(samples);
    const int rows = samples / columns;
    const float3 origin = hit_point + normal * SHADOW_RAY_OFFSET;
    const float tmax = fminf(params.ambient_ao_radius, SHADOW_RAY_MAX_DISTANCE);
    float visible = 0.0f;
    for (int s = 0; s < samples; ++s) {
        const float u1 = (columns == 1 && samples > 1)
            ? fractionalPart(shift_u + static_cast<float>(s) * AO_GOLDEN_RATIO_CONJUGATE)
            : fractionalPart((static_cast<float>(s % columns) + 0.5f) / columns + shift_u);
        const float u2 = fractionalPart((static_cast<float>(s / columns) + 0.5f) / rows + shift_v);
        visible += traceOcclusionRay(origin, cosineHemisphereDir(normal, u1, u2), tmax);
    }
    return visible / static_cast<float>(samples);
}

// The ambient fill of a surface point: the constant fill, weighted by its occlusion unless the
// constant model is selected or shadow rays are skipped.
static __device__ float3 ambientLight(const float3& hit_point, const float3& normal,
                                      bool double_sided, bool skip_shadows) {
    const float3 fill = make_float3(AMBIENT_LIGHT_FACTOR, AMBIENT_LIGHT_FACTOR, AMBIENT_LIGHT_FACTOR);
    if (params.ambient_ao_samples == 0 || skip_shadows) return fill;
    // A double-sided surface (a plane) is lit on the side the ray came from.
    const float3 open_side = double_sided && dot(normal, optixGetWorldRayDirection()) > 0.0f
        ? normal * -1.0f : normal;
    return fill * ambientOcclusion(hit_point, open_side);
}

/**
 * Light reaching a surface point, split by how it is applied to the surface: `diffuse`
 * multiplies the surface colour, `specular` (an opaque dielectric's highlight) is added to it
 * untinted.
 */
struct SurfaceLighting {
    float3 diffuse;   // ambient + direct + IBL, range [0, ∞)
    float3 specular;  // direct-light highlight, range [0, ∞); 0 for a lobe with specular 0
};

/** True when the environment map lights the scene (image-based lighting): no constant ambient. */
__device__ bool imageBasedLightingActive() {
    return params.ibl_enabled && params.env_cdf_marginal != 0;
}

/** The share of a surface's shading that direct light takes: the rest is the constant ambient
 * fill, and with image-based lighting there is none. */
__device__ float directLightBlend() {
    return imageBasedLightingActive() ? 1.0f : RenderingConstants::DIFFUSE_BLEND_FACTOR;
}

/**
 * Calculate total lighting contribution from all lights in scene.
 *
 * Accumulates lighting from multiple light sources (directional, point and area),
 * with support for shadows, distance attenuation, and ambient lighting. Each direct light also
 * gives the lobe's highlight (ggxSpecular), under the same shadow and attenuation as its
 * diffuse share; ambient and IBL light give none.
 *
 * @param hit_point Surface position to light
 * @param normal Surface normal (normalized)
 * @param lobe Specular lobe of the surface (noSpecularLobe() for diffuse only)
 * @param double_sided If true, use absolute value of NdotL (for planes); the highlight still
 *                     shows only where the viewer and the light are on the same side
 * @param skip_shadows If true, skip shadow ray tracing (no built-in shader does any more; shadow
 *                     rays never recurse, so it is a shading choice, not a guard)
 * @param receiver What the surface is for its shadow rays to the lights (see ShadowReceiver)
 * @return Diffuse light (ambient + direct + IBL) and the untinted highlight, each in [0, ∞)
 *
 * Limit: an area light's highlight is evaluated toward the disk centre only (its shadow is
 * sampled over the disk), so a large disk mirrors as a dot, not as the disk's shape.
 */
__device__ SurfaceLighting calculateSurfaceLighting(
    const float3& hit_point,
    const float3& normal,
    const SpecularLobe& lobe,
    bool double_sided = false,
    bool skip_shadows = false,
    ShadowReceiver receiver = ShadowReceiver::SOLID
) {
    float3 total_lighting = make_float3(0.f, 0.f, 0.f);
    float3 total_specular = make_float3(0.f, 0.f, 0.f);
    // With image-based lighting the environment is the sky: there is no constant ambient fill (and
    // no occlusion rays for it), and lights, IBL and highlights are not scaled by the blend factor,
    // which only exists to make room for the fill.
    const bool iblActive = imageBasedLightingActive();
    const bool has_specular = lobe.specular > 0.0f;
    // A double-sided surface may be given the normal facing away from the viewer.
    const float3 specular_normal = double_sided && dot(normal, lobe.to_viewer) < 0.0f
        ? normal * -1.0f
        : normal;

    // Accumulate contribution from each light
    for (int light_idx = 0; light_idx < params.num_lights; ++light_idx) {
        const Light& light = params.lights[light_idx];

        // Calculate light direction and attenuation based on light type
        float3 light_dir;
        float attenuation;

        if (light.type == LightType::DIRECTIONAL) {
            getDirectionalLightParams(light, light_dir, attenuation);
        } else if (light.type == LightType::POINT) {
            getPointLightParams(light, hit_point, light_dir, attenuation);
        } else if (light.type == LightType::AREA) {
            // Direction and attenuation use disk center (N·L diffuse term, and the highlight:
            // it is a single GGX lobe toward the centre, so a large disk mirrors as a dot).
            // The actual shadow sampling is stratified over the disk surface below.
            const float3 to_center = make_float3(
                light.position[0], light.position[1], light.position[2]
            ) - hit_point;
            const float dist = length(to_center);
            light_dir = to_center / dist;
            attenuation = 1.0f / (1.0f + dist * dist);  // Inverse-square to disk center
        }

        // Calculate diffuse term (Lambertian: N · L)
        const float ndotl = calculateDiffuseTerm(normal, light_dir, double_sided);

        // Skip lights that don't contribute (sub-pixel threshold)
        if (ndotl <= MIN_LIGHTING_THRESHOLD) {
            continue;
        }

        // Trace shadow ray(s).
        // Area lights cast N stratified rays to the disk surface; others cast one ray.
        const float3 fully_lit = make_float3(SBTConstants::SHADOW_FACTOR_FULLY_LIT,
                                             SBTConstants::SHADOW_FACTOR_FULLY_LIT,
                                             SBTConstants::SHADOW_FACTOR_FULLY_LIT);
        // Caustic photons are emitted from the first light only (caustics_ppm.cu).
        const ShadowRayTarget target =
            light_idx == 0 ? ShadowRayTarget::PHOTON_LIGHT : ShadowRayTarget::LIGHT;
        const float3 shadow_factor = (params.shadows_enabled && !skip_shadows)
            ? (light.type == LightType::AREA
                ? traceAreaLightShadow(hit_point, normal, light, target, receiver)
                : traceShadowRay(hit_point, normal, light_dir, target, receiver))
            : fully_lit;

        // Accumulate light contribution
        const float3 light_color = make_float3(
            light.color[0],
            light.color[1],
            light.color[2]
        );

        // Per-channel shadow attenuation: colored shadows tint the light contribution
        const float3 shadowed_contribution = make_float3(
            light_color.x * light.intensity * attenuation * ndotl * shadow_factor.x,
            light_color.y * light.intensity * attenuation * ndotl * shadow_factor.y,
            light_color.z * light.intensity * attenuation * ndotl * shadow_factor.z
        );
        total_lighting = total_lighting + shadowed_contribution;

        if (has_specular) {
            const float highlight = light.intensity * attenuation
                * ggxSpecular(specular_normal, light_dir, lobe);
            total_specular = total_specular + light_color * shadow_factor * highlight;
        }
    }

    // IBL contribution: per sample, one direction drawn from the env map by luminance and one
    // cosine-weighted about the normal, combined by multiple importance sampling.
    if (iblActive) {
        float3 ibl_sum = make_float3(0.0f, 0.0f, 0.0f);
        for (int s = 0; s < params.ibl_samples; ++s) {
            float3       env_dir;
            float        env_pdf;
            const float3 env_radiance = sampleEnvLight(env_dir, env_pdf, s);
            if (env_pdf >= 1.0e-6f) {  // else a degenerate sample
                const float cosine_pdf = fmaxf(0.0f, dot(env_dir, normal)) / M_PIf;
                ibl_sum = ibl_sum + iblCandidateLighting(
                    hit_point, normal, env_dir, env_radiance, env_pdf, cosine_pdf, skip_shadows);
            }

            const float3 cosine_dir = sampleCosineDirection(normal, s);
            const float  cosine_pdf = fmaxf(0.0f, dot(cosine_dir, normal)) / M_PIf;
            ibl_sum = ibl_sum + iblCandidateLighting(
                hit_point, normal, cosine_dir, envRadianceAtDirection(cosine_dir),
                envPdfAtDirection(cosine_dir), cosine_pdf, skip_shadows);
        }
        // The estimate is the irradiance E of the env map. A Lambertian surface of albedo a
        // returns a * E / pi, so a matte surface under a uniform env of radiance L returns a * L,
        // as bright as the env map it faces.
        total_lighting = total_lighting
            + ibl_sum * (kEnvInvPi / static_cast<float>(params.ibl_samples));
    }

    // Add ambient lighting (prevents pure black shadows), except under image-based lighting
    const float3 ambient = iblActive ? make_float3(0.0f, 0.0f, 0.0f)
                                     : ambientLight(hit_point, normal, double_sided, skip_shadows);
    const float blend = directLightBlend();

    // Combine: ambient + direct light weighted by DIFFUSE_BLEND_FACTOR (ambient + blend = 1); with
    // image-based lighting no ambient and a blend of 1.
    // Not energy conserving against the highlight: the diffuse is not reduced by (1 - F), so a
    // strong highlight adds light on top of it. The highlight takes the same direct-light share.
    return SurfaceLighting{
        ambient + total_lighting * blend,
        total_specular * blend
    };
}

/** Diffuse-only lighting (calculateSurfaceLighting without a highlight), range [0, ∞). */
__device__ float3 calculateLighting(
    const float3& hit_point,
    const float3& normal,
    bool double_sided = false,
    bool skip_shadows = false
) {
    return calculateSurfaceLighting(hit_point, normal, noSpecularLobe(), double_sided, skip_shadows)
        .diffuse;
}

//==============================================================================
// Spectral Dispersion — CIE XYZ color matching + Cauchy IOR (Sprint 32)
// The CIE colour matching and heroWavelengthToRGB live in include/SpectralColor.h, shared
// with the host tests (optix-jni#126).
//==============================================================================

//==============================================================================
// Adaptive Antialiasing Helpers
//==============================================================================

/**
 * Calculate Euclidean color distance between two RGB colors.
 *
 * Computes the L2 norm in RGB color space for edge detection.
 * Higher values indicate greater color difference.
 *
 * @param c1 First color (RGB, 0-255)
 * @param c2 Second color (RGB, 0-255)
 * @return Euclidean distance normalized to [0, 1] range (max distance √3 ≈ 1.732)
 */
__device__ float colorDistance(
    const unsigned int r1, const unsigned int g1, const unsigned int b1,
    const unsigned int r2, const unsigned int g2, const unsigned int b2
) {
    // Normalize to [0, 1] range
    const float fr1 = static_cast<float>(r1) / COLOR_BYTE_MAX;
    const float fg1 = static_cast<float>(g1) / COLOR_BYTE_MAX;
    const float fb1 = static_cast<float>(b1) / COLOR_BYTE_MAX;

    const float fr2 = static_cast<float>(r2) / COLOR_BYTE_MAX;
    const float fg2 = static_cast<float>(g2) / COLOR_BYTE_MAX;
    const float fb2 = static_cast<float>(b2) / COLOR_BYTE_MAX;

    // Compute Euclidean distance
    const float dr = fr1 - fr2;
    const float dg = fg1 - fg2;
    const float db = fb1 - fb2;

    // Return normalized distance (max distance in RGB cube is sqrt(3))
    return sqrtf(dr * dr + dg * dg + db * db) / SQRT_3;
}

/**
 * The wavelength payload (payload 10) for a ray traced from a closest-hit program that does not
 * refract: the current ray's wavelength, sign included (SpectralColor.h). Every optixTrace from
 * a closest-hit program passes all 11 payload values; with fewer, the rest are undefined in the
 * callee and the ray loses its wavelength.
 */
__device__ unsigned int spectralPayloadForChild() {
    return __float_as_uint(spectralChildPayload(__uint_as_float(optixGetPayload_10()), false));
}

/**
 * Trace a single ray and return the RGB color.
 *
 * Helper function to trace a ray through the scene and get back the color.
 *
 * @param ray_origin Ray origin point
 * @param ray_direction Ray direction (normalized)
 * @param r Output: red channel (0-255)
 * @param g Output: green channel (0-255)
 * @param b Output: blue channel (0-255)
 * @param hero_lambda_nm The pixel's hero wavelength (spectralHeroLambda): every sample of a pixel
 *        carries it, so dispersive glass has its fringes under antialiasing too
 */
__device__ void traceRay(
    const float3& ray_origin,
    const float3& ray_direction,
    unsigned int& r,
    unsigned int& g,
    unsigned int& b,
    float hero_lambda_nm
) {
    unsigned int depth = TraceDepth::primary();
    unsigned int z4 = 0u, z5 = 0u, z6 = 0u, z7 = 0u, z8 = 0u, z9 = 0u;
    unsigned int p10 = __float_as_uint(hero_lambda_nm);
    optixTrace(
        params.handle,
        ray_origin,
        ray_direction,
        0.0f,
        MAX_RAY_DISTANCE,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        params.sbt_base_offset + SBTConstants::RAY_TYPE_PRIMARY, SBTConstants::STRIDE_RAY_TYPES, SBTConstants::MISS_PRIMARY,  // ray_type=0 (primary), stride=2, miss_index=0
        r, g, b, depth,
        z4, z5, z6, z7, z8, z9, p10
    );

    // Track AA ray statistics (this function is only called from AA subdivision)
    if (params.stats) {
        atomicAdd(&params.stats->aa_rays, 1ULL);
        atomicAdd(&params.stats->total_rays, 1ULL);
    }
}

/**
 * Stack entry for iterative adaptive antialiasing.
 * OptiX doesn't support recursive device functions, so we use an explicit stack.
 */
struct AAStackEntry {
    float center_u;
    float center_v;
    float half_size;
    int depth;
};

// Maximum stack size: at max depth 4 with 3×3 subdivision, we'd need at most 9^4 entries
// but we process breadth-first so max stack size is 9 * max_depth = 36
constexpr int AA_STACK_SIZE = 64;

/**
 * Sample 3x3 grid within a pixel region and detect edges.
 *
 * Traces 9 rays in a grid pattern and computes the maximum color difference
 * between adjacent samples to detect edges requiring further subdivision.
 *
 * @param center_u Center U coordinate in normalized device coordinates
 * @param center_v Center V coordinate in normalized device coordinates
 * @param half_size Half-width of current pixel/sub-pixel in NDC
 * @param camera_u Camera right vector
 * @param camera_v Camera up vector
 * @param camera_w Camera forward vector
 * @param ray_origin Camera position
 * @param hero_lambda_nm The pixel's hero wavelength, carried by every sample ray
 * @param samples Output: 9x3 array of RGB samples (0-255 per channel)
 * @param step Output: grid step size (for subdivision positioning)
 * @return Maximum color difference between adjacent samples [0, 1]
 */
__device__ float sampleGridAndDetectEdges(
    float center_u,
    float center_v,
    float half_size,
    const float3& camera_u,
    const float3& camera_v,
    const float3& camera_w,
    const float3& ray_origin,
    float hero_lambda_nm,
    unsigned int samples[9][3],
    float& step
) {
    float max_diff = 0.0f;

    // Grid positions: -1, 0, +1 (in units of half_size/1.5 for 3×3 subdivision)
    step = half_size / RayTracingConstants::AA_GRID_SUBDIVISION_DIVISOR;

    for (int iy = 0; iy < RayTracingConstants::AA_SUBDIVISION_FACTOR; ++iy) {
        for (int ix = 0; ix < RayTracingConstants::AA_SUBDIVISION_FACTOR; ++ix) {
            const int idx = iy * RayTracingConstants::AA_SUBDIVISION_FACTOR + ix;

            // Calculate sample position
            const float u = center_u + (ix - 1) * step;
            const float v = center_v + (iy - 1) * step;

            // Construct ray direction
            const float3 ray_dir = normalize(camera_u * u + camera_v * v + camera_w);

            // Trace ray
            traceRay(ray_origin, ray_dir, samples[idx][0], samples[idx][1], samples[idx][2], hero_lambda_nm);

            // Check color difference with neighbors for edge detection
            if (ix > 0) {
                const int left_idx = iy * RayTracingConstants::AA_SUBDIVISION_FACTOR + (ix - 1);
                const float diff = colorDistance(
                    samples[idx][0], samples[idx][1], samples[idx][2],
                    samples[left_idx][0], samples[left_idx][1], samples[left_idx][2]
                );
                max_diff = fmaxf(max_diff, diff);
            }

            if (iy > 0) {
                const int top_idx = (iy - 1) * RayTracingConstants::AA_SUBDIVISION_FACTOR + ix;
                const float diff = colorDistance(
                    samples[idx][0], samples[idx][1], samples[idx][2],
                    samples[top_idx][0], samples[top_idx][1], samples[top_idx][2]
                );
                max_diff = fmaxf(max_diff, diff);
            }
        }
    }

    return max_diff;
}

/**
 * Iteratively subdivide pixel into 3×3 grid with adaptive sampling.
 * Uses explicit stack instead of recursion (required for OptiX).
 *
 * @param center_u Center U coordinate in normalized device coordinates
 * @param center_v Center V coordinate in normalized device coordinates
 * @param half_size Half-width of current pixel/sub-pixel in NDC
 * @param depth Current recursion depth (0 = top level)
 * @param camera_u Camera right vector
 * @param camera_v Camera up vector
 * @param camera_w Camera forward vector
 * @param ray_origin Camera position
 * @param hero_lambda_nm The pixel's hero wavelength, carried by every sample ray
 * @param sum_r Output: accumulated red (will be divided by sample count)
 * @param sum_g Output: accumulated green
 * @param sum_b Output: accumulated blue
 * @param sample_count Output: number of samples accumulated
 */
__device__ void subdividePixel(
    float init_center_u,
    float init_center_v,
    float init_half_size,
    int init_depth,
    const float3& camera_u,
    const float3& camera_v,
    const float3& camera_w,
    const float3& ray_origin,
    float hero_lambda_nm,
    unsigned long long& sum_r,
    unsigned long long& sum_g,
    unsigned long long& sum_b,
    unsigned int& sample_count
) {
    // Explicit stack for iterative processing
    AAStackEntry stack[AA_STACK_SIZE];
    int stack_top = 0;

    // Push initial entry
    stack[stack_top++] = {init_center_u, init_center_v, init_half_size, init_depth};

    while (stack_top > 0) {
        // Pop entry from stack
        const AAStackEntry entry = stack[--stack_top];
        const float center_u = entry.center_u;
        const float center_v = entry.center_v;
        const float half_size = entry.half_size;
        const int depth = entry.depth;

        // Sample 3×3 grid and detect edges
        unsigned int samples[9][3];  // RGB for each of 9 samples
        float step;
        const float max_diff = sampleGridAndDetectEdges(
            center_u, center_v, half_size,
            camera_u, camera_v, camera_w, ray_origin, hero_lambda_nm,
            samples, step
        );

        // Edge detected and can recurse further?
        const bool should_subdivide = (max_diff > params.aa_threshold) && (depth < params.aa_max_depth);
        const bool stack_has_space = stack_top + RayTracingConstants::AA_SUBPIXEL_COUNT <= AA_STACK_SIZE;

        if (should_subdivide && stack_has_space) {
            // Push 9 sub-pixel tasks onto stack
            const float new_half_size = half_size / static_cast<float>(RayTracingConstants::AA_SUBDIVISION_FACTOR);

            for (int iy = 0; iy < RayTracingConstants::AA_SUBDIVISION_FACTOR; ++iy) {
                for (int ix = 0; ix < RayTracingConstants::AA_SUBDIVISION_FACTOR; ++ix) {
                    const float sub_u = center_u + (ix - 1) * step;
                    const float sub_v = center_v + (iy - 1) * step;

                    stack[stack_top++] = {sub_u, sub_v, new_half_size, depth + 1};
                }
            }
        } else {
            // Track when subdivision was skipped due to stack overflow
            if (should_subdivide && !stack_has_space && params.stats) {
                atomicAdd(&params.stats->aa_stack_overflows, 1ULL);
            }
            // No edge, max depth reached, or stack full - accumulate these 9 samples
            for (int i = 0; i < RayTracingConstants::AA_SUBPIXEL_COUNT; ++i) {
                sum_r += samples[i][0];
                sum_g += samples[i][1];
                sum_b += samples[i][2];
                sample_count++;
            }
        }
    }
}

//==============================================================================
// Shared Physics Functions (used by both sphere and triangle hit shaders)
//==============================================================================

/**
 * Handle fully transparent surface (alpha < threshold).
 * Ray continues through as if surface doesn't exist.
 *
 * @param hit_point Surface intersection point
 * @param ray_direction Incoming ray direction
 * @param depth Current bounce depth (not incremented for pass-through)
 * @param weight_factor Share of this ray's weight the continuation ray carries (see TraceDepth)
 * @return false, without tracing, when the nesting limit is reached (see TraceDepth); the
 *         caller then shades the face as opaque instead
 */
__device__ bool handleFullyTransparent(
    const float3& hit_point,
    const float3& ray_direction,
    unsigned int depth,
    float weight_factor = 1.0f
) {
    if (!TraceDepth::canNest()) return false;
    const float3 continue_origin = hit_point + ray_direction * CONTINUATION_RAY_OFFSET;
    unsigned int continue_r = 0, continue_g = 0, continue_b = 0;
    unsigned int next_depth = TraceDepth::child(depth, weight_factor);  // pass-through: no bounce spent
    unsigned int z4 = 0u, z5 = 0u, z6 = 0u, z7 = 0u, z8 = 0u, z9 = 0u;
    unsigned int p10 = spectralPayloadForChild();  // the continuation ray keeps the wavelength

    optixTrace(
        params.handle,
        continue_origin,
        ray_direction,  // Continue in same direction
        CONTINUATION_RAY_OFFSET,
        MAX_RAY_DISTANCE,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        params.sbt_base_offset + SBTConstants::RAY_TYPE_PRIMARY, SBTConstants::STRIDE_RAY_TYPES, SBTConstants::MISS_PRIMARY,  // ray_type=0 (primary), stride=2, miss_index=0
        continue_r, continue_g, continue_b, next_depth,
        z4, z5, z6, z7, z8, z9, p10
    );

    optixSetPayload_0(continue_r);
    optixSetPayload_1(continue_g);
    optixSetPayload_2(continue_b);
    return true;
}

/**
 * Trace a continuation ray through a surface and return the color.
 *
 * Similar to handleFullyTransparent, but returns color via output parameters
 * instead of setting payloads. Used for coverage alpha blending.
 *
 * @param hit_point Surface intersection point
 * @param ray_direction Incoming ray direction
 * @param depth Current bounce depth (not incremented for pass-through)
 * @param r/g/b Output: color from continuation ray (0-255); untouched when not traced
 * @param weight_factor Share of this ray's weight the continuation ray carries (see TraceDepth)
 * @return false, without tracing, when the nesting limit is reached (see TraceDepth); the
 *         caller then treats the face as opaque
 */
// Small tmin for coverage-alpha continuation rays.
// Must be smaller than the skin face offset (SKIN_NORMAL_OFFSET in SpongeByVolume) so the
// continuation ray can reach the sponge face sitting just behind the skin face.
// Using 0.0001f (10x smaller than CONTINUATION_RAY_OFFSET) to allow hitting the sponge
// face at ~0.003 distance while still avoiding self-intersection on the skin face itself.
constexpr float COVERAGE_CONTINUATION_OFFSET = 0.0001f;

__device__ bool traceContinuationRay(
    const float3& hit_point,
    const float3& ray_direction,
    unsigned int depth,
    unsigned int& r,
    unsigned int& g,
    unsigned int& b,
    float weight_factor = 1.0f
) {
    if (!TraceDepth::canNest()) return false;
    const float3 continue_origin = hit_point + ray_direction * COVERAGE_CONTINUATION_OFFSET;
    unsigned int next_depth = TraceDepth::child(depth, weight_factor);  // pass-through: no bounce spent
    unsigned int z4 = 0u, z5 = 0u, z6 = 0u, z7 = 0u, z8 = 0u, z9 = 0u;
    unsigned int p10 = spectralPayloadForChild();

    optixTrace(
        params.handle,
        continue_origin,
        ray_direction,
        COVERAGE_CONTINUATION_OFFSET,
        MAX_RAY_DISTANCE,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        params.sbt_base_offset + SBTConstants::RAY_TYPE_PRIMARY, SBTConstants::STRIDE_RAY_TYPES, SBTConstants::MISS_PRIMARY,
        r, g, b, next_depth,
        z4, z5, z6, z7, z8, z9, p10
    );
    return true;
}

// Tone-mapping operator ids — MUST match SceneConverter.ToneMapOp (Scala side).
constexpr int TONEMAP_REINHARD = 1;
constexpr int TONEMAP_ACES     = 2;

__device__ float3 applyToneMapping(float3 c) {
    const float e = params.tonemap_exposure;
    if (params.tonemap_operator == TONEMAP_REINHARD) {
        // Reinhard: c*e / (1 + c*e)
        c.x = c.x * e / (1.0f + c.x * e);
        c.y = c.y * e / (1.0f + c.y * e);
        c.z = c.z * e / (1.0f + c.z * e);
    } else if (params.tonemap_operator == TONEMAP_ACES) {
        // ACES filmic approximation (Narkowicz 2015)
        c.x *= e; c.y *= e; c.z *= e;
        const float a = 2.51f, b2 = 0.03f, cc = 2.43f, d = 0.59f, e2 = 0.14f;
        c.x = fminf((c.x*(a*c.x+b2))/(c.x*(cc*c.x+d)+e2), 1.0f);
        c.y = fminf((c.y*(a*c.y+b2))/(c.y*(cc*c.y+d)+e2), 1.0f);
        c.z = fminf((c.z*(a*c.z+b2))/(c.z*(cc*c.z+d)+e2), 1.0f);
    } else {
        c.x = fminf(c.x, 1.0f);
        c.y = fminf(c.y, 1.0f);
        c.z = fminf(c.z, 1.0f);
    }
    return c;
}

// A scene's tone mapping covers the whole image. It is applied once where a radiance first becomes
// a display value (optix-jni#112): to a lit surface here, to an env-map background in the miss
// program, and to a caustic where it is added to the image. The payload colours that travel
// between shaders are display values (8 bits per channel), so a reflection or a refraction
// carries the mapped colour of what it saw, and the shaders that mix them never map it again.
// With no tone mapping the lit radiance is returned as it was, to be clamped by the caller: the
// render is bit-for-bit what it was before tone mapping covered surfaces.
__device__ float3 toneMapLitRadiance(const float3& radiance) {
    return params.tonemap_operator == 0 ? radiance : applyToneMapping(radiance);
}

/** A surface colour lit by `lighting`, colour * diffuse light + the untinted highlight, tone mapped. */
__device__ float3 litSurfaceColor(const float4& material_color, const SurfaceLighting& lighting) {
    return toneMapLitRadiance(make_float3(
        material_color.x * lighting.diffuse.x + lighting.specular.x,
        material_color.y * lighting.diffuse.y + lighting.specular.y,
        material_color.z * lighting.diffuse.z + lighting.specular.z
    ));
}

/**
 * Compute the lit colour of an opaque surface: diffuse plus the lobe's direct-light highlight.
 * Returns RGB color values (0-255 range) without setting payload.
 *
 * @param hit_point Surface intersection point
 * @param normal Surface normal (pointing toward ray origin)
 * @param material_color RGBA material color
 * @param lobe Specular lobe (noSpecularLobe() for diffuse only)
 * @param r Output: Red component (0-255)
 * @param g Output: Green component (0-255)
 * @param b Output: Blue component (0-255)
 * @param double_sided See calculateSurfaceLighting
 * @param receiver See calculateSurfaceLighting
 */
__device__ void computeOpaqueColor(
    const float3& hit_point,
    const float3& normal,
    const float4& material_color,
    const SpecularLobe& lobe,
    unsigned int& r,
    unsigned int& g,
    unsigned int& b,
    bool double_sided = false,
    ShadowReceiver receiver = ShadowReceiver::SOLID
) {
    const float3 lit_color = litSurfaceColor(
        material_color,
        calculateSurfaceLighting(hit_point, normal, lobe, double_sided, false, receiver));

    r = static_cast<unsigned int>(fminf(lit_color.x * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));
    g = static_cast<unsigned int>(fminf(lit_color.y * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));
    b = static_cast<unsigned int>(fminf(lit_color.z * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));
}

/**
 * Compute diffuse lighting color for opaque surface (computeOpaqueColor without a highlight).
 * Used for blending metallic and diffuse contributions.
 *
 * @param hit_point Surface intersection point
 * @param normal Surface normal (pointing toward ray origin)
 * @param material_color RGBA material color
 * @param diffuse_r Output: Red component (0-255)
 * @param diffuse_g Output: Green component (0-255)
 * @param diffuse_b Output: Blue component (0-255)
 */
__device__ void computeDiffuseColor(
    const float3& hit_point,
    const float3& normal,
    const float4& material_color,
    unsigned int& diffuse_r,
    unsigned int& diffuse_g,
    unsigned int& diffuse_b,
    bool double_sided = false
) {
    computeOpaqueColor(hit_point, normal, material_color, noSpecularLobe(),
                       diffuse_r, diffuse_g, diffuse_b, double_sided);
}

/**
 * Add emission to RGB color values (0-255 range).
 * Emission is multiplied by the material color to preserve color while adding glow.
 *
 * @param r/g/b Input/output: RGB values (0-255)
 * @param color Material color (0.0-1.0)
 * @param emission Emission intensity (0.0-10.0)
 */
__device__ void addEmissionToColor(
    unsigned int& r, unsigned int& g, unsigned int& b,
    const float4& color,
    float emission
) {
    if (emission > 0.0f) {
        float emissive_r = emission * color.x * RayTracingConstants::COLOR_SCALE_FACTOR;
        float emissive_g = emission * color.y * RayTracingConstants::COLOR_SCALE_FACTOR;
        float emissive_b = emission * color.z * RayTracingConstants::COLOR_SCALE_FACTOR;

        r = min(r + static_cast<unsigned int>(emissive_r), 255u);
        g = min(g + static_cast<unsigned int>(emissive_g), 255u);
        b = min(b + static_cast<unsigned int>(emissive_b), 255u);
    }
}

/**
 * Apply exponential fog in-place to integer RGB color.
 * fog_factor = exp(-fog_density * t); blends toward fog color.
 * No-op when fog_density <= 0.
 *
 * @param r/g/b Integer color channels (0-255), modified in place
 * @param t     Ray hit distance
 */
__device__ inline void applyFogInPlace(unsigned int& r, unsigned int& g, unsigned int& b, float t) {
    if (params.fog_density <= 0.0f) return;
    const float fog_factor = expf(-params.fog_density * t);
    const float inv_fog   = 1.0f - fog_factor;
    r = static_cast<unsigned int>(fminf(static_cast<float>(r) * fog_factor + params.fog_r * RayTracingConstants::COLOR_BYTE_MAX * inv_fog, RayTracingConstants::COLOR_BYTE_MAX));
    g = static_cast<unsigned int>(fminf(static_cast<float>(g) * fog_factor + params.fog_g * RayTracingConstants::COLOR_BYTE_MAX * inv_fog, RayTracingConstants::COLOR_BYTE_MAX));
    b = static_cast<unsigned int>(fminf(static_cast<float>(b) * fog_factor + params.fog_b * RayTracingConstants::COLOR_BYTE_MAX * inv_fog, RayTracingConstants::COLOR_BYTE_MAX));
}

/**
 * Handle fully opaque surface (alpha >= threshold).
 * Solid surface with diffuse shading and the lobe's direct-light highlight.
 *
 * @param hit_point Surface intersection point
 * @param normal Surface normal (pointing toward ray origin)
 * @param material_color RGBA material color
 * @param lobe Specular lobe of the material (specularLobe(ray_direction, specular, roughness,
 *             metallic))
 * @param emission Emission intensity (0.0-10.0)
 * @param double_sided See calculateSurfaceLighting
 * @param receiver See calculateSurfaceLighting: GLASS for a glass material shaded here because
 *                 the ray depth ran out
 */
__device__ void handleFullyOpaque(
    const float3& hit_point,
    const float3& normal,
    const float4& material_color,
    const SpecularLobe& lobe,
    float emission = 0.0f,
    bool double_sided = false,
    ShadowReceiver receiver = ShadowReceiver::SOLID
) {
    unsigned int r, g, b;
    computeOpaqueColor(hit_point, normal, material_color, lobe, r, g, b, double_sided, receiver);
    addEmissionToColor(r, g, b, material_color, emission);
    applyFogInPlace(r, g, b, optixGetRayTmax());
    optixSetPayload_0(r);
    optixSetPayload_1(g);
    optixSetPayload_2(b);
}

/**
 * Handle fully opaque surface with diffuse shading only: the overload above with no highlight.
 * Kept with this signature for shaders compiled against it, e.g. menger-geometry's 4D
 * programs built against optix-jni 0.5.0's helpers.cu.
 */
__device__ void handleFullyOpaque(
    const float3& hit_point,
    const float3& normal,
    const float4& material_color,
    float emission = 0.0f,
    bool double_sided = false,
    ShadowReceiver receiver = ShadowReceiver::SOLID
) {
    handleFullyOpaque(hit_point, normal, material_color, noSpecularLobe(), emission, double_sided,
                      receiver);
}

/**
 * Trace final non-recursive ray when max depth is reached.
 * Avoids black artifacts from depth cutoff by tracing one more reflection.
 *
 * @param hit_point Surface intersection point
 * @param ray_direction Incoming ray direction
 * @param normal Surface normal (pointing toward ray origin)
 */
__device__ void traceFinalNonRecursiveRay(
    const float3& hit_point,
    const float3& ray_direction,
    const float3& normal
) {
    // Shares the reflect() helper (VectorMath.h) with traceReflectedRay. A previous
    // independent, fabsf()-based reimplementation here flipped the sign for front-facing
    // hits, producing near-identity "reflect" directions instead of a real reflection
    // (Sprint 36 H3.2) — the duplication itself was the hazard, not just the typo.
    const float3 reflect_dir = reflect(ray_direction, normal);

    unsigned int final_r = 0, final_g = 0, final_b = 0;
    if (!TraceDepth::canNest()) {
        optixSetPayload_0(final_r);
        optixSetPayload_1(final_g);
        optixSetPayload_2(final_b);
        return;
    }
    // One past max_ray_depth: marks this ray's result as the single allowed bailout bounce
    // already spent. Every closest-hit shader's depth-cutoff check must treat depth >
    // max_ray_depth as terminal (no further optixTrace) rather than re-entering this bailout
    // — otherwise a bailout ray landing on another reflective/refractive surface re-triggers
    // it, chaining nested optixTrace calls past OptiX's compiled recursion limit (Sprint 36 H3.2).
    unsigned int final_depth =
        TraceDepth::child(static_cast<unsigned int>(params.max_ray_depth) + 1);
    const float3 final_origin = hit_point + reflect_dir * CONTINUATION_RAY_OFFSET;
    unsigned int z4 = 0u, z5 = 0u, z6 = 0u, z7 = 0u, z8 = 0u, z9 = 0u;
    unsigned int p10 = spectralPayloadForChild();

    optixTrace(
        params.handle,
        final_origin,
        reflect_dir,
        CONTINUATION_RAY_OFFSET,
        MAX_RAY_DISTANCE,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        params.sbt_base_offset + SBTConstants::RAY_TYPE_PRIMARY, SBTConstants::STRIDE_RAY_TYPES, SBTConstants::MISS_PRIMARY,  // ray_type=0 (primary), stride=2, miss_index=0
        final_r, final_g, final_b, final_depth,
        z4, z5, z6, z7, z8, z9, p10
    );

    optixSetPayload_0(final_r);
    optixSetPayload_1(final_g);
    optixSetPayload_2(final_b);
}

/**
 * Fresnel reflectance of a camera ray at a dielectric surface: exact and unpolarised
 * (fresnelReflectanceExact, VectorMath.h), with total internal reflection on the way out
 * (traceRefractedRay then reflects too). It was Schlick's
 * approximation without its (1 - R0) factor, over-reflecting towards grazing angles by up to
 * R0 and never reaching 1 inside the glass (found in the pbrt-v4 comparison, 2026-10-23).
 *
 * @param ray_direction Incoming ray direction
 * @param normal Surface normal (pointing toward ray origin)
 * @param entering True if ray is entering the medium
 * @param material_ior Index of refraction of the material
 * @return Fresnel reflectance coefficient [0, 1]
 */
__device__ float computeFresnelReflectance(
    const float3& ray_direction,
    const float3& normal,
    bool entering,
    float material_ior
) {
    const float n1 = entering ? MaterialConstants::IOR_VACUUM : material_ior;
    const float n2 = entering ? material_ior : MaterialConstants::IOR_VACUUM;
    return fresnelReflectanceExact(fabsf(dot(normalize(ray_direction), normal)), n1, n2);
}

//==============================================================================
// Thin-Film Interference (Airy Reflectance)
//==============================================================================

// CIE 1931 2° observer XYZ color matching functions, sampled at 16 wavelengths
// from 380nm to 780nm (26.67nm spacing). Used to convert spectral reflectance to RGB.
__device__ __constant__ float CIE_WAVELENGTHS[16] = {
    380.0f, 406.7f, 433.3f, 460.0f, 486.7f, 513.3f, 540.0f, 566.7f,
    593.3f, 620.0f, 646.7f, 673.3f, 700.0f, 726.7f, 753.3f, 780.0f
};

__device__ __constant__ float CIE_X[16] = {
    0.0014f, 0.0146f, 0.0913f, 0.2900f, 0.0966f, 0.0175f, 0.2080f, 0.5820f,
    0.9163f, 1.0263f, 0.7570f, 0.4256f, 0.1842f, 0.0563f, 0.0152f, 0.0026f
};

__device__ __constant__ float CIE_Y[16] = {
    0.0000f, 0.0004f, 0.0045f, 0.0380f, 0.1360f, 0.3240f, 0.6310f, 0.9149f,
    0.9786f, 0.8310f, 0.5520f, 0.2990f, 0.1300f, 0.0392f, 0.0104f, 0.0017f
};

__device__ __constant__ float CIE_Z[16] = {
    0.0065f, 0.0709f, 0.4652f, 1.5220f, 0.5688f, 0.0746f, 0.0087f, 0.0017f,
    0.0008f, 0.0003f, 0.0001f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f
};

/**
 * Convert CIE XYZ color to linear sRGB using D65 illuminant matrix.
 */
__device__ float3 xyzToLinearRGB(float X, float Y, float Z) {
    return make_float3(
         3.2406f * X - 1.5372f * Y - 0.4986f * Z,
        -0.9689f * X + 1.8758f * Y + 0.0415f * Z,
         0.0557f * X - 0.2040f * Y + 1.0570f * Z
    );
}

/**
 * Compute thin-film interference reflectance using the Airy formula.
 *
 * Models a free-standing film (air/film/air) producing wavelength-dependent
 * Fresnel reflectance that creates iridescent colors (soap bubbles, oil slicks).
 *
 * Physics:
 *   1. Snell's law: sin(θ_t) = sin(θ_i) / n_film
 *   2. Phase difference: δ = 4π · n_film · d · cos(θ_t) / λ
 *   3. Fresnel coefficient at air/film interface (averaged s+p polarizations)
 *   4. Airy reflectance: R(λ) = 2r²(1 - cos δ) / (1 + r⁴ - 2r² cos δ)
 *
 * Samples 16 wavelengths across 380-780nm, converted to RGB via CIE 1931 XYZ.
 *
 * @param cos_theta_i Cosine of incidence angle (dot of ray with normal)
 * @param film_ior Refractive index of the film
 * @param thickness_nm Film thickness in nanometers
 * @return RGB reflectance (each channel 0.0-1.0)
 */
__device__ float3 computeThinFilmReflectance(
    float cos_theta_i,
    float film_ior,
    float thickness_nm
) {
    // Clamp cosine to valid range
    cos_theta_i = fmaxf(cos_theta_i, RayTracingConstants::THIN_FILM_COSINE_CLAMP_MIN);

    const float sin_theta_i = sqrtf(1.0f - cos_theta_i * cos_theta_i);

    // Snell's law: sin(θ_t) = sin(θ_i) / n_film
    const float sin_theta_t = sin_theta_i / film_ior;
    // Check for total internal reflection (shouldn't happen for air→film, but be safe)
    if (sin_theta_t >= 1.0f) {
        return make_float3(1.0f, 1.0f, 1.0f);
    }
    const float cos_theta_t = sqrtf(1.0f - sin_theta_t * sin_theta_t);

    // Fresnel coefficients at air/film interface (n1=1.0 air, n2=film_ior)
    const float n1 = 1.0f;
    const float n2 = film_ior;
    const float rs = (n1 * cos_theta_i - n2 * cos_theta_t) / (n1 * cos_theta_i + n2 * cos_theta_t);
    const float rp = (n2 * cos_theta_i - n1 * cos_theta_t) / (n2 * cos_theta_i + n1 * cos_theta_t);
    // Average of s and p polarizations
    const float r = 0.5f * (rs + rp);
    const float r2 = r * r;
    const float r4 = r2 * r2;

    // Integrate spectral reflectance weighted by CIE color matching functions
    float X = 0.0f, Y = 0.0f, Z = 0.0f;
    const float delta_lambda = 26.67f;  // nm spacing between samples

    for (int i = 0; i < 16; i++) {
        const float lambda = CIE_WAVELENGTHS[i];

        // Phase difference: δ = 4π · n_film · d · cos(θ_t) / λ
        const float delta = 4.0f * M_PIf * film_ior * thickness_nm * cos_theta_t / lambda;
        const float cos_delta = cosf(delta);

        // Airy formula: R(λ) = 2r²(1 - cos δ) / (1 + r⁴ - 2r² cos δ)
        const float denom = 1.0f + r4 - 2.0f * r2 * cos_delta;
        const float R_lambda = (denom > RayTracingConstants::THIN_FILM_AIRY_DENOM_GUARD)
            ? 2.0f * r2 * (1.0f - cos_delta) / denom
            : 0.0f;

        // Accumulate XYZ weighted by spectral reflectance
        X += R_lambda * CIE_X[i] * delta_lambda;
        Y += R_lambda * CIE_Y[i] * delta_lambda;
        Z += R_lambda * CIE_Z[i] * delta_lambda;
    }

    // Normalize: divide by integral of Y (luminance) over visible spectrum
    // For our 16 CIE_Y samples × 26.67nm spacing, sum ≈ 106.5
    const float Y_integral = RayTracingConstants::CIE_Y_INTEGRAL_NORM;
    X /= Y_integral;
    Y /= Y_integral;
    Z /= Y_integral;

    // Convert XYZ to linear sRGB
    float3 rgb = xyzToLinearRGB(X, Y, Z);

    // Clamp to [0, 1] — out-of-gamut colors get clamped
    rgb.x = fmaxf(0.0f, fminf(1.0f, rgb.x));
    rgb.y = fmaxf(0.0f, fminf(1.0f, rgb.y));
    rgb.z = fmaxf(0.0f, fminf(1.0f, rgb.z));

    return rgb;
}

//==============================================================================
// RGB Fresnel Color Blending (for thin-film interference)
//==============================================================================

/**
 * Blend reflected and refracted colors using per-channel RGB Fresnel and set payloads.
 *
 * Like blendFresnelColorsAndSetPayload but takes float3 fresnel_rgb instead of scalar,
 * enabling wavelength-dependent reflectance from thin-film interference.
 *
 * @param fresnel_rgb Per-channel Fresnel reflectance [0, 1] per R/G/B
 * @param reflect_r/g/b Reflected ray color (0-255)
 * @param refract_color Refracted ray color after Beer-Lambert (0.0-1.0 per channel)
 * @param material_color Material color for emission tinting
 * @param emission Emission intensity (0.0-10.0)
 */
__device__ void blendFresnelColorsRGBAndSetPayload(
    const float3& fresnel_rgb,
    unsigned int reflect_r,
    unsigned int reflect_g,
    unsigned int reflect_b,
    const float3& refract_color,
    const float4& material_color = make_float4(1.0f, 1.0f, 1.0f, 1.0f),
    float emission = 0.0f
) {
    // Convert reflected color to normalized float
    const float3 reflect_color = make_float3(
        static_cast<float>(reflect_r) / RayTracingConstants::COLOR_BYTE_MAX,
        static_cast<float>(reflect_g) / RayTracingConstants::COLOR_BYTE_MAX,
        static_cast<float>(reflect_b) / RayTracingConstants::COLOR_BYTE_MAX
    );

    // Blend using per-channel Fresnel coefficients
    const float3 final_color = make_float3(
        fresnel_rgb.x * reflect_color.x + (1.0f - fresnel_rgb.x) * refract_color.x,
        fresnel_rgb.y * reflect_color.y + (1.0f - fresnel_rgb.y) * refract_color.y,
        fresnel_rgb.z * reflect_color.z + (1.0f - fresnel_rgb.z) * refract_color.z
    );

    // Convert to integer
    unsigned int r = static_cast<unsigned int>(fminf(final_color.x * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));
    unsigned int g = static_cast<unsigned int>(fminf(final_color.y * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));
    unsigned int b = static_cast<unsigned int>(fminf(final_color.z * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));

    // Add emission
    addEmissionToColor(r, g, b, material_color, emission);
    applyFogInPlace(r, g, b, optixGetRayTmax());

    // Set payloads
    optixSetPayload_0(r);
    optixSetPayload_1(g);
    optixSetPayload_2(b);
}

/**
 * Trace reflected ray and return color components.
 *
 * @param hit_point Surface intersection point
 * @param ray_direction Incoming ray direction
 * @param normal Surface normal (pointing toward ray origin)
 * @param depth Current recursion depth
 * @param reflect_r/g/b Output: reflected ray color (0-255)
 * @param weight_factor Share of this ray's weight the reflected ray carries (see TraceDepth)
 */
__device__ void traceReflectedRay(
    const float3& hit_point,
    const float3& ray_direction,
    const float3& normal,
    unsigned int depth,
    unsigned int& reflect_r,
    unsigned int& reflect_g,
    unsigned int& reflect_b,
    float weight_factor = 1.0f
) {
    const float3 reflect_dir = reflect(ray_direction, normal);

    if (params.stats) {
        atomicAdd(&params.stats->reflected_rays, 1ULL);
        atomicAdd(&params.stats->total_rays, 1ULL);
    }

    if (!TraceDepth::canNest()) {  // nesting limit: no light from beyond it
        reflect_r = reflect_g = reflect_b = 0;
        return;
    }
    const float3 reflect_origin = hit_point + reflect_dir * CONTINUATION_RAY_OFFSET;
    unsigned int next_depth = TraceDepth::child(depth + 1, weight_factor);
    unsigned int p10 = spectralPayloadForChild();  // Pass wavelength through
    unsigned int z4 = 0u, z5 = 0u, z6 = 0u, z7 = 0u, z8 = 0u, z9 = 0u;

    optixTrace(
        params.handle,
        reflect_origin,
        reflect_dir,
        CONTINUATION_RAY_OFFSET,
        MAX_RAY_DISTANCE,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        params.sbt_base_offset + SBTConstants::RAY_TYPE_PRIMARY, SBTConstants::STRIDE_RAY_TYPES, SBTConstants::MISS_PRIMARY,
        reflect_r, reflect_g, reflect_b, next_depth,
        z4, z5, z6, z7, z8, z9, p10
    );
}

/**
 * Trace refracted ray using Snell's law.
 * Returns false if total internal reflection occurs.
 *
 * @param hit_point Surface intersection point
 * @param ray_direction Incoming ray direction
 * @param normal Surface normal (pointing toward ray origin)
 * @param entering True if ray is entering the medium
 * @param depth Current recursion depth
 * @param material_ior Index of refraction of the material (base ior, used if cauchy_b==0)
 * @param cauchy_a Cauchy A coefficient (0 = no dispersion)
 * @param cauchy_b Cauchy B coefficient (0 = no dispersion)
 * @param refract_r/g/b Output: refracted ray color (0-255)
 * @param weight_factor Share of this ray's weight the refracted ray carries (see TraceDepth)
 * @return True if refraction occurred, false if total internal reflection
 */
__device__ bool traceRefractedRay(
    const float3& hit_point,
    const float3& ray_direction,
    const float3& normal,
    bool entering,
    unsigned int depth,
    float material_ior,
    float cauchy_a,
    float cauchy_b,
    unsigned int& refract_r,
    unsigned int& refract_g,
    unsigned int& refract_b,
    float weight_factor = 1.0f
) {
    // Compute IOR — with spectral dispersion if cauchy_b != 0
    float n_mat;
    const float lambda_payload = __uint_as_float(optixGetPayload_10());
    const float lambda_nm = spectralLambdaNm(lambda_payload);  // 0: no wavelength (SpectralColor.h)
    if (cauchy_b > 0.0f && lambda_nm > 0.0f) {
        // Cauchy IOR: n(λ) = A + B/λ² (λ in nm, B in nm²)
        n_mat = cauchy_a + cauchy_b / (lambda_nm * lambda_nm);
    } else {
        // Not dispersive, or the wavelength is not yet set: use the base ior this bounce
        n_mat = material_ior;
    }
    const float n1 = entering ? 1.0f : n_mat;
    const float n2 = entering ? n_mat : 1.0f;
    const float eta = n1 / n2;
    const float cos_theta = fabsf(dot(ray_direction, normal));
    const float k = 1.0f - eta * eta * (1.0f - cos_theta * cos_theta);

    if (k < 0.0f) {
        return false;  // Total internal reflection
    }

    if (params.stats) {
        atomicAdd(&params.stats->refracted_rays, 1ULL);
        atomicAdd(&params.stats->total_rays, 1ULL);
        if (cauchy_b > 0.0f) {
            atomicAdd(&params.stats->spectral_rays, 1ULL);
        }
    }

    const float coeff = eta * cos_theta - sqrtf(k);
    const float3 refract_dir = make_float3(
        eta * ray_direction.x + coeff * normal.x,
        eta * ray_direction.y + coeff * normal.y,
        eta * ray_direction.z + coeff * normal.z
    );

    if (!TraceDepth::canNest()) {  // nesting limit: no light from beyond it
        refract_r = refract_g = refract_b = 0;
        return true;
    }
    const float3 refract_origin = hit_point + refract_dir * CONTINUATION_RAY_OFFSET;
    unsigned int next_depth = TraceDepth::child(depth + 1, weight_factor);
    // Pass the wavelength through; once this refraction owns the tint, rays below it do not tint again.
    const bool tint_here = cauchy_b > 0.0f && spectralTintOwed(lambda_payload);
    unsigned int p10 = __float_as_uint(spectralChildPayload(lambda_payload, tint_here));
    unsigned int z4 = 0u, z5 = 0u, z6 = 0u, z7 = 0u, z8 = 0u, z9 = 0u;

    optixTrace(
        params.handle,
        refract_origin,
        refract_dir,
        CONTINUATION_RAY_OFFSET,
        MAX_RAY_DISTANCE,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        params.sbt_base_offset + SBTConstants::RAY_TYPE_PRIMARY, SBTConstants::STRIDE_RAY_TYPES, SBTConstants::MISS_PRIMARY,
        refract_r, refract_g, refract_b, next_depth,
        z4, z5, z6, z7, z8, z9, p10
    );

    // Apply the hero-wavelength spectral tint to the refracted colour: the CIE response of this
    // ray's λ, once per path. The first dispersive refraction on the path tints everything
    // traced below it, which already includes the refraction out of a solid; tinting at both
    // interfaces squared the tint, and the mean of the squared tint is not white (optix-jni#126).
    if (tint_here) {
        const float3 tint = heroWavelengthToRGB(lambda_nm);
        refract_r = static_cast<unsigned int>(static_cast<float>(refract_r) * tint.x + 0.5f);
        refract_g = static_cast<unsigned int>(static_cast<float>(refract_g) * tint.y + 0.5f);
        refract_b = static_cast<unsigned int>(static_cast<float>(refract_b) * tint.z + 0.5f);
    }

    return true;
}

/**
 * Colour of a surface with blended metallic/diffuse shading, without emission or fog.
 *
 * Combines reflection (metallic component) with diffuse shading (non-metallic component)
 * using the formula: final = metallic * tinted_reflection + (1-metallic) * diffuse
 *
 * This implements physically-based rendering where metallic materials reflect their
 * environment tinted by their color (e.g., gold reflects with yellow tint, copper with
 * orange tint), while non-metallic portions show standard diffuse lighting.
 * Traces a reflection ray, so the caller must be below the max ray depth.
 *
 * @param hit_point Surface hit point
 * @param ray_direction Incoming ray direction
 * @param normal Surface normal (facing toward ray)
 * @param material_color Material RGBA color
 * @param metallic Metallic value [0,1] (0=fully diffuse, 1=fully metallic)
 * @param depth Current ray depth
 * @param r,g,b Output colour, 0..255 per channel
 * @param weight_factor Share of this ray's weight the reflection ray carries (see TraceDepth);
 *        callers pass what the reflection contributes to the final colour, `metallic` times
 *        any coverage
 */
__device__ void computeMetallicColor(
    const float3& hit_point,
    const float3& ray_direction,
    const float3& normal,
    const float4& material_color,
    float metallic,
    unsigned int depth,
    unsigned int& r, unsigned int& g, unsigned int& b,
    float weight_factor = 1.0f
) {
    // Trace reflection ray (metallic component)
    unsigned int reflect_r = 0, reflect_g = 0, reflect_b = 0;
    traceReflectedRay(hit_point, ray_direction, normal, depth, reflect_r, reflect_g, reflect_b,
                      weight_factor);

    // Tint reflected color by material color (colored metals like gold, copper)
    const float3 tint = make_float3(material_color.x, material_color.y, material_color.z);
    const float tinted_r = static_cast<float>(reflect_r) * tint.x;
    const float tinted_g = static_cast<float>(reflect_g) * tint.y;
    const float tinted_b = static_cast<float>(reflect_b) * tint.z;

    // Compute diffuse component (non-metallic)
    unsigned int diffuse_r = 0, diffuse_g = 0, diffuse_b = 0;
    computeDiffuseColor(hit_point, normal, material_color, diffuse_r, diffuse_g, diffuse_b);

    // Blend: final = metallic * reflection + (1 - metallic) * diffuse
    r = static_cast<unsigned int>(fminf(metallic * tinted_r + (1.0f - metallic) * static_cast<float>(diffuse_r), RayTracingConstants::COLOR_BYTE_MAX));
    g = static_cast<unsigned int>(fminf(metallic * tinted_g + (1.0f - metallic) * static_cast<float>(diffuse_g), RayTracingConstants::COLOR_BYTE_MAX));
    b = static_cast<unsigned int>(fminf(metallic * tinted_b + (1.0f - metallic) * static_cast<float>(diffuse_b), RayTracingConstants::COLOR_BYTE_MAX));
}

/**
 * Handle metallic opaque surface: computeMetallicColor plus emission and fog, written to the
 * payload; at the max ray depth it falls back to the final non-recursive ray.
 *
 * @param emission Emission intensity (0.0-10.0)
 * @param weight_factor Share of this ray's weight the reflection ray carries (see TraceDepth)
 */
__device__ void handleMetallicOpaque(
    const float3& hit_point,
    const float3& ray_direction,
    const float3& normal,
    const float4& material_color,
    float metallic,
    unsigned int depth,
    float emission = 0.0f,
    float weight_factor = 1.0f
) {
    // Already the result of a bailout bounce (traceFinalNonRecursiveRay) — terminate here with
    // plain diffuse shading rather than tracing again, or a metal-on-metal cavity chains nested
    // optixTrace calls past OptiX's compiled recursion limit (Sprint 36 H3.2).
    if (depth > static_cast<unsigned int>(params.max_ray_depth)) {
        handleFullyOpaque(hit_point, normal, material_color, emission);
        return;
    }

    // At max depth: trace the one allowed final non-recursive ray
    if (depth == static_cast<unsigned int>(params.max_ray_depth)) {
        traceFinalNonRecursiveRay(hit_point, ray_direction, normal);
        return;
    }

    unsigned int r = 0, g = 0, b = 0;
    computeMetallicColor(hit_point, ray_direction, normal, material_color, metallic, depth, r, g, b,
                         weight_factor);

    // Add emission
    addEmissionToColor(r, g, b, material_color, emission);
    applyFogInPlace(r, g, b, optixGetRayTmax());

    optixSetPayload_0(r);
    optixSetPayload_1(g);
    optixSetPayload_2(b);
}

/**
 * Apply Beer-Lambert absorption to refracted light when exiting a medium.
 *
 * STANDARD GRAPHICS ALPHA CONVENTION:
 * alpha=0.0 -> fully transparent (no absorption)
 * alpha=1.0 -> fully opaque (maximum absorption)
 *
 * @param refract_color Refracted ray color (normalized 0.0-1.0)
 * @param distance Distance traveled through the medium
 * @param entering True if ray is entering the medium (no absorption on entry)
 * @param material_color RGBA material color
 * @param distance_scale Optional scale factor for distance (e.g., sphere_scale for spheres)
 * @return Color after Beer-Lambert absorption
 */
__device__ float3 applyBeerLambertAbsorption(
    const float3& refract_color,
    float distance,
    bool entering,
    const float4& material_color,
    float distance_scale = 1.0f
) {
    if (entering) {
        return refract_color;  // No absorption when entering
    }

    const float3 glass_color = make_float3(
        material_color.x,
        material_color.y,
        material_color.z
    );
    const float glass_alpha = material_color.w;

    const float absorption_scale = BEER_LAMBERT_ABSORPTION_SCALE;
    const float3 extinction_constant = make_float3(
        -logf(fmaxf(glass_color.x, COLOR_CHANNEL_MIN_SAFE_VALUE)) * glass_alpha * absorption_scale,
        -logf(fmaxf(glass_color.y, COLOR_CHANNEL_MIN_SAFE_VALUE)) * glass_alpha * absorption_scale,
        -logf(fmaxf(glass_color.z, COLOR_CHANNEL_MIN_SAFE_VALUE)) * glass_alpha * absorption_scale
    );

    const float3 beer_attenuation = make_float3(
        expf(-extinction_constant.x * distance * distance_scale),
        expf(-extinction_constant.y * distance * distance_scale),
        expf(-extinction_constant.z * distance * distance_scale)
    );

    return refract_color * beer_attenuation;
}

//==============================================================================
// Fresnel Color Blending Helper
//==============================================================================

/**
 * Blend reflected and refracted colors using Fresnel coefficient and set payloads.
 *
 * This is the final step of glass/transparent material rendering:
 * 1. Convert integer color payloads to normalized floats
 * 2. Apply Beer-Lambert absorption to refracted color (caller handles this first)
 * 3. Blend colors using Fresnel: final = fresnel * reflect + (1 - fresnel) * refract
 * 4. Add emission if present
 * 5. Convert back to integer and set output payloads
 *
 * @param fresnel Fresnel reflectance coefficient [0, 1]
 * @param reflect_r/g/b Reflected ray color (0-255)
 * @param refract_color Refracted ray color after Beer-Lambert (0.0-1.0 per channel)
 * @param material_color Material color for emission tinting
 * @param emission Emission intensity (0.0-10.0)
 */
__device__ void blendFresnelColorsAndSetPayload(
    float fresnel,
    unsigned int reflect_r,
    unsigned int reflect_g,
    unsigned int reflect_b,
    const float3& refract_color,
    const float4& material_color = make_float4(1.0f, 1.0f, 1.0f, 1.0f),
    float emission = 0.0f
) {
    // Convert reflected color to normalized float
    const float3 reflect_color = make_float3(
        static_cast<float>(reflect_r) / RayTracingConstants::COLOR_BYTE_MAX,
        static_cast<float>(reflect_g) / RayTracingConstants::COLOR_BYTE_MAX,
        static_cast<float>(reflect_b) / RayTracingConstants::COLOR_BYTE_MAX
    );

    // Blend using Fresnel coefficient
    const float3 final_color = make_float3(
        fresnel * reflect_color.x + (1.0f - fresnel) * refract_color.x,
        fresnel * reflect_color.y + (1.0f - fresnel) * refract_color.y,
        fresnel * reflect_color.z + (1.0f - fresnel) * refract_color.z
    );

    // Convert to integer
    unsigned int r = static_cast<unsigned int>(fminf(final_color.x * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));
    unsigned int g = static_cast<unsigned int>(fminf(final_color.y * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));
    unsigned int b = static_cast<unsigned int>(fminf(final_color.z * RayTracingConstants::COLOR_BYTE_MAX, RayTracingConstants::COLOR_BYTE_MAX));

    // Add emission
    addEmissionToColor(r, g, b, material_color, emission);
    applyFogInPlace(r, g, b, optixGetRayTmax());

    // Set payloads
    optixSetPayload_0(r);
    optixSetPayload_1(g);
    optixSetPayload_2(b);
}

/**
 * Convert integer color payload to normalized float color.
 *
 * @param r/g/b Integer color channels (0-255)
 * @return Normalized float3 color (0.0-1.0 per channel)
 */
__device__ float3 payloadToFloat3(unsigned int r, unsigned int g, unsigned int b) {
    return make_float3(
        static_cast<float>(r) / RayTracingConstants::COLOR_BYTE_MAX,
        static_cast<float>(g) / RayTracingConstants::COLOR_BYTE_MAX,
        static_cast<float>(b) / RayTracingConstants::COLOR_BYTE_MAX
    );
}

/**
 * Beer-Lambert absorption of the reflected colour (0-255, in place) at a surface the ray leaves.
 *
 * The light reflected back into the glass crossed the same glass on its way here as the light
 * that refracts out, so both lose the same share over `distance`. Absorbing only the refracted
 * part let the reflected share through unabsorbed; with exact Fresnel that share is all of it
 * under total internal reflection.
 */
__device__ void absorbReflectedOnExit(
    unsigned int& r, unsigned int& g, unsigned int& b,
    float distance, bool entering, const float4& material_color, float distance_scale = 1.0f
) {
    if (entering) return;
    const float3 c = applyBeerLambertAbsorption(
        payloadToFloat3(r, g, b), distance, entering, material_color, distance_scale);
    r = static_cast<unsigned int>(c.x * RayTracingConstants::COLOR_BYTE_MAX + 0.5f);
    g = static_cast<unsigned int>(c.y * RayTracingConstants::COLOR_BYTE_MAX + 0.5f);
    b = static_cast<unsigned int>(c.z * RayTracingConstants::COLOR_BYTE_MAX + 0.5f);
}

__device__ void writeDenoiseGuides(const float4& albedo, const float3& world_normal) {
    if (!params.write_denoise_guides || optixGetPayload_3() != 0u) {
        return;
    }

    const float3 camera_u = normalize(make_float3(
        params.camera_u[0],
        params.camera_u[1],
        params.camera_u[2]
    ));
    const float3 camera_v = normalize(make_float3(
        params.camera_v[0],
        params.camera_v[1],
        params.camera_v[2]
    ));
    const float3 camera_w = normalize(make_float3(
        params.camera_w[0],
        params.camera_w[1],
        params.camera_w[2]
    ));
    const float3 normal = normalize(world_normal);
    const float3 camera_normal = make_float3(
        dot(normal, camera_u),
        dot(normal, camera_v),
        dot(normal, camera_w)
    );

    optixSetPayload_4(__float_as_uint(fmaxf(albedo.x, 0.0f)));
    optixSetPayload_5(__float_as_uint(fmaxf(albedo.y, 0.0f)));
    optixSetPayload_6(__float_as_uint(fmaxf(albedo.z, 0.0f)));
    optixSetPayload_7(__float_as_uint(camera_normal.x));
    optixSetPayload_8(__float_as_uint(camera_normal.y));
    optixSetPayload_9(__float_as_uint(camera_normal.z));
}

//==============================================================================
// Instance Material Helper (IAS Mode)
//==============================================================================

/**
 * Get material properties for the current hit instance.
 *
 * In IAS mode, reads from per-instance material array using optixGetInstanceId().
 * In single-object mode, falls back to global sphere parameters.
 *
 * @param color Output: RGBA color (0-1 range)
 * @param ior Output: Index of refraction
 */
__device__ void getInstanceMaterial(float4& color, float& ior) {
    if (params.use_ias && params.instance_materials) {
        // IAS mode: read from per-instance materials array
        const unsigned int instance_id = optixGetInstanceId();
        const InstanceMaterial& mat = params.instance_materials[instance_id];
        color = make_float4(mat.color[0], mat.color[1], mat.color[2], mat.color[3]);
        ior = mat.ior;
    } else {
        // Single-object mode: use global sphere parameters
        color = make_float4(
            params.sphere_color[0],
            params.sphere_color[1],
            params.sphere_color[2],
            params.sphere_color[3]
        );
        ior = params.sphere_ior;
    }
}

/** How much of the current hit instance is present (setInstanceCoverage), 1 outside IAS mode. */
__device__ float getInstanceCoverage() {
    if (params.use_ias && params.instance_materials)
        return params.instance_materials[optixGetInstanceId()].coverage;
    return 1.0f;
}

/**
 * Get material properties including PBR values for the current hit instance.
 *
 * In IAS mode, reads from per-instance material array using optixGetInstanceId().
 * In single-object mode, falls back to global sphere parameters with default PBR values.
 *
 * @param color Output: RGBA color (0-1 range)
 * @param ior Output: Index of refraction
 * @param roughness Output: Roughness (0=mirror, 1=diffuse)
 * @param metallic Output: Metallic (0=dielectric, 1=metal)
 * @param specular Output: Specular intensity
 * @param emission Output: Emission intensity (0.0-10.0)
 * @param film_thickness Output: Thin-film thickness in nm (0 = no thin-film)
 * @param cauchy_a Output: Cauchy A coefficient (0 = no dispersion)
 * @param cauchy_b Output: Cauchy B coefficient (0 = no dispersion)
 */
__device__ void getInstanceMaterialPBR(
    float4& color, float& ior, float& roughness, float& metallic, float& specular, float& emission,
    float& film_thickness, float& cauchy_a, float& cauchy_b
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
        emission = mat.emission;
        film_thickness = mat.film_thickness;
        cauchy_a = mat.cauchy_a;
        cauchy_b = mat.cauchy_b;
    } else {
        // Single-object mode: use global sphere parameters with default PBR values
        color = make_float4(
            params.sphere_color[0],
            params.sphere_color[1],
            params.sphere_color[2],
            params.sphere_color[3]
        );
        ior = params.sphere_ior;
        roughness = MaterialDefaults::DEFAULT_ROUGHNESS;  // Default middle roughness
        metallic = MaterialDefaults::DEFAULT_METALLIC;    // Default non-metallic (dielectric)
        specular = MaterialDefaults::DEFAULT_SPECULAR;    // Default specular intensity
        emission = 0.0f;  // Default no emission
        film_thickness = 0.0f;  // Default no thin-film
        cauchy_a = ior;
        cauchy_b = 0.0f;  // Default no dispersion
    }
}

/**
 * Get texture index for the current hit instance.
 *
 * In IAS mode, reads from per-instance material array using optixGetInstanceId().
 * Returns -1 if no texture is assigned or not in IAS mode.
 *
 * @return Texture index or -1 if no texture
 */
__device__ int getInstanceTextureIndex() {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        return params.instance_materials[instance_id].image_texture_index;
    }
    return -1;  // No texture in single-object mode
}

__device__ int getInstanceNormalTextureIndex() {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        return params.instance_materials[instance_id].normal_texture_index;
    }
    return -1;
}

__device__ int getInstanceRoughnessTextureIndex() {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        return params.instance_materials[instance_id].roughness_texture_index;
    }
    return -1;
}

__device__ int getInstanceMetallicTextureIndex() {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        return params.instance_materials[instance_id].metallic_texture_index;
    }
    return -1;
}

__device__ int getInstanceAoTextureIndex() {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        return params.instance_materials[instance_id].ao_texture_index;
    }
    return -1;
}

__device__ int getInstanceHeightTextureIndex() {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        return params.instance_materials[instance_id].height_texture_index;
    }
    return -1;
}

/**
 * Returns the image_texture_index for the current instance.
 * Equivalent to getInstanceTextureIndex(); kept for call-site clarity in geometry shaders.
 */
__device__ int getInstanceImageTextureIndex() {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        return params.instance_materials[instance_id].image_texture_index;
    }
    return -1;
}

//==============================================================================
// Procedural Noise Library
//==============================================================================

// PCG hash — high-quality 3D integer hash
__device__ static inline uint3 pcg3d(uint3 v) {
    v.x = v.x * 1664525u + 1013904223u;
    v.y = v.y * 1664525u + 1013904223u;
    v.z = v.z * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v.x ^= v.x >> 16u; v.y ^= v.y >> 16u; v.z ^= v.z >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

__device__ static inline float hashFloat3(float3 p) {
    uint3 u = pcg3d(make_uint3(__float_as_uint(p.x),
                               __float_as_uint(p.y),
                               __float_as_uint(p.z)));
    return (u.x & 0xFFFFFFu) * (1.f / 16777216.f);
}

// Value noise — trilinear interpolation with smoothstep
__device__ float valueNoise3D(float3 p) {
    float3 i = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
    float3 f = p - i;
    float3 u = make_float3(f.x*f.x*(3.f-2.f*f.x),
                           f.y*f.y*(3.f-2.f*f.y),
                           f.z*f.z*(3.f-2.f*f.z));
    float v000 = hashFloat3(i + make_float3(0,0,0));
    float v100 = hashFloat3(i + make_float3(1,0,0));
    float v010 = hashFloat3(i + make_float3(0,1,0));
    float v110 = hashFloat3(i + make_float3(1,1,0));
    float v001 = hashFloat3(i + make_float3(0,0,1));
    float v101 = hashFloat3(i + make_float3(1,0,1));
    float v011 = hashFloat3(i + make_float3(0,1,1));
    float v111 = hashFloat3(i + make_float3(1,1,1));
    float x00 = v000 + u.x * (v100 - v000);
    float x10 = v010 + u.x * (v110 - v010);
    float x01 = v001 + u.x * (v101 - v001);
    float x11 = v011 + u.x * (v111 - v011);
    float y0  = x00  + u.y * (x10  - x00);
    float y1  = x01  + u.y * (x11  - x01);
    return y0 + u.z * (y1 - y0);
}

// Gradient noise — remapped value noise in [-1, 1]
__device__ float gradNoise3D(float3 p) {
    return valueNoise3D(p) * 2.f - 1.f;
}

// Fractal Brownian Motion
__device__ float fbm3D(float3 p, int octaves, float lacunarity, float gain) {
    float value = 0.f, amp = 0.5f;
    for (int k = 0; k < octaves; ++k) {
        value += amp * valueNoise3D(p);
        p      = p * lacunarity;
        amp   *= gain;
    }
    return value;
}

// Worley (cellular) noise — F1 distance to nearest feature point
__device__ float worleyNoise3D(float3 p) {
    float3 i = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
    float3 f = p - i;
    float minDist = 8.f;
    for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
        float3 neighbor = i + make_float3((float)dx, (float)dy, (float)dz);
        uint3 h = pcg3d(make_uint3(__float_as_uint(neighbor.x),
                                   __float_as_uint(neighbor.y),
                                   __float_as_uint(neighbor.z)));
        float3 jitter = make_float3(
            (h.x & 0xFFFFFFu) * (1.f / 16777216.f),
            (h.y & 0xFFFFFFu) * (1.f / 16777216.f),
            (h.z & 0xFFFFFFu) * (1.f / 16777216.f));
        float3 diff = f - (make_float3((float)dx, (float)dy, (float)dz) + jitter);
        float d = dot(diff, diff);
        if (d < minDist) minDist = d;
    }
    return sqrtf(minDist);
}

// Wood grain — concentric rings along Z distorted by fBm
__device__ float woodPattern(float3 p) {
    float grain = p.z * 8.f + 5.f * fbm3D(p, 4, 2.f, 0.5f);
    return 0.5f + 0.5f * sinf(grain);
}

// Marble veins — sinusoidal vein along X distorted by fBm
__device__ float marblePattern(float3 p) {
    float vein = p.x * 4.f + 4.f * fbm3D(p, 6, 2.f, 0.5f);
    return 0.5f + 0.5f * sinf(vein);
}

// Layered noise — high-contrast multi-octave fBm
__device__ float layeredNoise(float3 p) {
    float n = fbm3D(p, 6, 2.f, 0.5f);
    return fminf(n * n * 2.f, 1.f);
}

// XYZ-to-RGB: replace color with position-derived RGB (|x|,|y|,|z| mod 1, edge-inclusive →
// R,G,B). See VectorMath.h's wrapFractionEdgeInclusive for why this isn't plain fmodf.
__device__ float4 xyzToRGB(float3 p, float alpha) {
    return make_float4(
        wrapFractionEdgeInclusive(p.x),
        wrapFractionEdgeInclusive(p.y),
        wrapFractionEdgeInclusive(p.z),
        alpha
    );
}

// Heat map: maps scalar t in [0,1] to blue->cyan->green->yellow->red gradient
__device__ float4 heatmapColor(float t, float alpha) {
    t = fminf(fmaxf(t, 0.f), 1.f);
    float r = fminf(fmaxf(1.5f - fabsf(t * 4.f - 3.f), 0.f), 1.f);
    float g = fminf(fmaxf(1.5f - fabsf(t * 4.f - 2.f), 0.f), 1.f);
    float b = fminf(fmaxf(1.5f - fabsf(t * 4.f - 1.f), 0.f), 1.f);
    return make_float4(r, g, b, alpha);
}

// Triplanar FBM: sample fBm along each axis, blend by abs(normal) weights
__device__ float triplanarNoise(float3 p, float3 normal) {
    float3 w = make_float3(fabsf(normal.x), fabsf(normal.y), fabsf(normal.z));
    float wsum = w.x + w.y + w.z + 1e-6f;
    w = make_float3(w.x / wsum, w.y / wsum, w.z / wsum);
    float nx = fbm3D(make_float3(p.y, p.z, 0.f), 4, 2.f, 0.5f);
    float ny = fbm3D(make_float3(p.x, p.z, 0.f), 4, 2.f, 0.5f);
    float nz = fbm3D(make_float3(p.x, p.y, 0.f), 4, 2.f, 0.5f);
    return nx * w.x + ny * w.y + nz * w.z;
}

// Spherical UV from outward normal: u=longitude [0,1], v=latitude [0,1]
__device__ float2 sphereUV(float3 n) {
    float u = 0.5f + atan2f(n.z, n.x) * (0.5f / M_PIf);
    float v = 0.5f - asinf(fminf(fmaxf(n.y, -1.f), 1.f)) * (1.f / M_PIf);
    return make_float2(u, v);
}

// The current instance's object frame (setObjectFrame), or nullptr when it has none.
__device__ const float* instanceObjectFrame() {
    if (!(params.use_ias && params.instance_materials)) return nullptr;
    const InstanceMaterial& mat = params.instance_materials[optixGetInstanceId()];
    return mat.has_object_frame ? mat.object_frame : nullptr;
}

// `world_pos` in the object's own frame: its bounding box spans [0,1]^3 and the frame follows
// the object's position, size and rotation (optix-jni#61, F63: xyz_rgb was world-fixed and
// mirrored at 0). False, `local` untouched, when the instance has no frame.
__device__ bool objectLocalPosition(float3 world_pos, float3& local) {
    const float* f = instanceObjectFrame();
    if (f == nullptr) return false;
    local = make_float3(
        f[0] * world_pos.x + f[1] * world_pos.y + f[2]  * world_pos.z + f[3],
        f[4] * world_pos.x + f[5] * world_pos.y + f[6]  * world_pos.z + f[7],
        f[8] * world_pos.x + f[9] * world_pos.y + f[10] * world_pos.z + f[11]);
    return true;
}

// Mean path length of a ray through the object (F67): the mean chord of a convex body is
// 4V/S, which is 2/3 of the bounding-box extent for a cube and for a sphere alike. The extent is
// 1 / the frame's scale along x (the frame maps the box onto [0,1]). 0 without a frame.
__device__ float objectMeanChord() {
    const float* f = instanceObjectFrame();
    if (f == nullptr) return 0.f;
    const float scale = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    return scale > 0.f ? (2.f / 3.f) / scale : 0.f;
}

// Procedural texture dispatcher — modulates base_color RGB by noise value (types 1-7,10)
// or replaces color entirely (types 8, 9, 11)
__device__ float4 applyProceduralTexture(const float4& base_color, float3 world_pos,
                                          float3 surface_normal,
                                          int proc_type, float proc_scale) {
    float3 p = world_pos * proc_scale;
    float n;
    switch (proc_type) {
        case 11: {
            // Object-local xyz -> rgb: each colour once over the object at scale 1, no mirroring.
            float3 local;
            if (!objectLocalPosition(world_pos, local)) return xyzToRGB(p, base_color.w);
            local = make_float3(fminf(fmaxf(local.x, 0.f), 1.f), fminf(fmaxf(local.y, 0.f), 1.f),
                                fminf(fmaxf(local.z, 0.f), 1.f));
            return xyzToRGB(local * proc_scale, base_color.w);
        }
        case 1:  n = valueNoise3D(p);                   break;
        case 2:  n = fbm3D(p, 4, 2.f, 0.5f);           break;
        case 3:  n = fminf(worleyNoise3D(p), 1.f);      break;
        case 4:  n = (gradNoise3D(p) + 1.f) * 0.5f;    break;
        case 5:  n = woodPattern(p);                    break;
        case 6:  n = marblePattern(p);                  break;
        case 7:  n = layeredNoise(p);                   break;
        case 8:  return xyzToRGB(p, base_color.w);
        case 9:  return heatmapColor(fbm3D(p, 4, 2.f, 0.5f), base_color.w);
        case 10: n = triplanarNoise(p, surface_normal); break;
        default: return base_color;
    }
    return make_float4(base_color.x * n, base_color.y * n,
                       base_color.z * n, base_color.w);
}

// Get procedural texture parameters for current instance
__device__ void getInstanceProceduralParams(int& proc_type, float& proc_scale) {
    if (params.use_ias && params.instance_materials) {
        const unsigned int instance_id = optixGetInstanceId();
        const InstanceMaterial& mat = params.instance_materials[instance_id];
        proc_type  = mat.procedural_type;
        proc_scale = mat.procedural_scale;
    } else {
        proc_type  = 0;
        proc_scale = 1.0f;
    }
}

/**
 * A shadow ray passing a transparent surface (optix-jni#61, F67): tints by the colour the
 * camera sees there -- the procedural colour if the instance has one, not only the material
 * colour -- and, for a refractive material on an instance with an object frame, by the colour
 * seen THROUGH the object: Beer-Lambert absorption over its mean chord (objectMeanChord), the
 * same extinction applyBeerLambertAbsorption uses for camera rays, times the Fresnel
 * transmission of its two surfaces. A glass that looks red casts a red shadow; before, the
 * tint was alpha * (1 - colour), next to nothing for glass (alpha 0.02).
 *
 * Without a frame, or for a non-refractive material, keeps the surface model:
 * accumulateShadowAttenuation(fallback_alpha, colour).
 *
 * A triangle mesh charges the glass a ray actually crosses instead (accumulateMeshShadowPath).
 *
 * @param color          Material colour (alpha = absorption for refractive materials)
 * @param fallback_alpha The caller's surface-model shadow alpha
 * @param ior            Index of refraction
 * @param coverage       How much of the instance is present (setInstanceCoverage)
 */
__device__ float4 shadowHitColour(float4 color) {
    int proc_type; float proc_scale;
    getInstanceProceduralParams(proc_type, proc_scale);
    if (proc_type == 0) return color;
    const float3 dir = optixGetWorldRayDirection();
    const float3 hit = optixGetWorldRayOrigin() + optixGetRayTmax() * dir;
    return applyProceduralTexture(color, hit, make_float3(-dir.x, -dir.y, -dir.z),
                                  proc_type, proc_scale);
}

// Fresnel transmission of one surface at normal incidence.
__device__ float surfaceTransmission(float ior) {
    const float f0 = (ior - 1.0f) / (ior + 1.0f);
    return 1.0f - f0 * f0;
}

// Exact unpolarised Fresnel transmission of one air-glass surface for light meeting it from the
// air side at cos_air (as caustics_ppm's photons get it). No total internal reflection: from air
// light always gets in.
__device__ float surfaceTransmissionAt(float cos_air, float ior) {
    return 1.0f - fresnelReflectanceExact(cos_air, MaterialConstants::IOR_VACUUM, ior);
}

// Beer-Lambert extinction per unit length, as applyBeerLambertAbsorption uses for camera rays.
// Without transparent shadows the shadow is not coloured: the same extinction in every channel,
// the mean of the three (glass whose shadow reaches here without that option is refractive,
// optix-jni#132).
__device__ float3 shadowExtinction(const float4& color) {
    const float k = color.w * BEER_LAMBERT_ABSORPTION_SCALE;
    const float3 sigma = make_float3(-logf(fmaxf(color.x, COLOR_CHANNEL_MIN_SAFE_VALUE)) * k,
                                     -logf(fmaxf(color.y, COLOR_CHANNEL_MIN_SAFE_VALUE)) * k,
                                     -logf(fmaxf(color.z, COLOR_CHANNEL_MIN_SAFE_VALUE)) * k);
    if (params.transparent_shadows_enabled) return sigma;
    const float grey = (sigma.x + sigma.y + sigma.z) / 3.0f;
    return make_float3(grey, grey, grey);
}

__device__ void accumulateTransparentShadow(float4 color, float fallback_alpha, float ior,
                                            float coverage) {
    color = shadowHitColour(color);
    const float chord = objectMeanChord();
    if (ior <= 1.0f || chord <= 0.f) {
        // Not coloured without transparent shadows: the opacity alone, as the first-hit shadow had it.
        const float4 tint = params.transparent_shadows_enabled ? color : make_float4(0.f, 0.f, 0.f, 1.f);
        accumulateShadowAttenuation(fallback_alpha, tint);
        return;
    }
    const float surfaces = surfaceTransmission(ior) * surfaceTransmission(ior);
    const float3 sigma = shadowExtinction(color);
    const float3 through = make_float3(surfaces * expf(-sigma.x * chord),
                                       surfaces * expf(-sigma.y * chord),
                                       surfaces * expf(-sigma.z * chord));
    // accumulateShadowAttenuation(a, c) blocks a * (1 - c) per channel; with a = coverage and
    // c = the transmitted colour that is coverage * (1 - through), the same screen blend.
    accumulateShadowAttenuation(coverage, make_float4(through.x, through.y, through.z, 1.f));
}

/**
 * A shadow ray crossing a face of a refractive triangle mesh with an object frame (usability
 * review 2026-10, session 5, F111, menger#128). Each face adds the Fresnel loss of its surface,
 * and Beer-Lambert absorption over the glass between entry and exit: -sigma * t at an entry
 * face, +sigma * t at an exit face. The sum is sigma times the length inside the glass, whatever
 * order any-hit reports the faces in. A ray through a sponge crosses many thin walls; charging
 * the whole-object chord at every front face over-counted them, and charging it once for the
 * whole sponge made the shadow vanish.
 *
 * t is measured from where the ray passes nearest the object's centre, not from its origin: the
 * same sum with smaller numbers. With a procedural colour sigma differs between entry and exit,
 * and this bounds the error by sigma's change times the object's size.
 * ponytail: an open refractive mesh (a sheet) has no inside; its crossings are charged around the
 * centre, an approximation. A closedness flag per mesh would make it exact.
 *
 * The Fresnel loss is exact at the ray's angle to the face, taken on the air side for an exit face
 * too: the shadow ray is not refracted, and a parallel-sided wall turns light back to the angle it
 * came in at, so both its surfaces lose the air-side share (at 45 degrees ~5% each against the 4%
 * of normal incidence; a sponge's shadow ray crosses many).
 *
 * @param cos_air |cos| of the angle between the shadow ray and the face's normal
 * @return false (nothing charged) without a frame or for a non-refractive material
 */
__device__ bool accumulateMeshShadowPath(float4 color, float ior, float coverage, bool entering,
                                         float cos_air) {
    const float* f = instanceObjectFrame();
    if (ior <= 1.0f || f == nullptr) return false;
    const float3 sigma = shadowExtinction(shadowHitColour(color));
    // The frame is local = A * world + b with A = k * R^T, so the centre, local (0.5, 0.5, 0.5),
    // is at A^T * (0.5 - b) / k^2.
    const float k2 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
    const float3 b = make_float3(0.5f - f[3], 0.5f - f[7], 0.5f - f[11]);
    const float3 centre = make_float3((f[0] * b.x + f[4] * b.y + f[8] * b.z) / k2,
                                      (f[1] * b.x + f[5] * b.y + f[9] * b.z) / k2,
                                      (f[2] * b.x + f[6] * b.y + f[10] * b.z) / k2);
    const float3 o = optixGetWorldRayOrigin();
    const float3 d = optixGetWorldRayDirection();
    const float t = optixGetRayTmax() - dot(centre - o, d) / dot(d, d);
    const float signed_t = entering ? -t : t;
    const float fresnel =
        -logf(fmaxf(surfaceTransmissionAt(cos_air, ior), SHADOW_MIN_TRANSMISSION));
    addShadowDepth(make_float3(coverage * (sigma.x * signed_t + fresnel),
                               coverage * (sigma.y * signed_t + fresnel),
                               coverage * (sigma.z * signed_t + fresnel)));
    return true;
}

//==============================================================================

/**
 * Sample texture color for the current instance at given UV coordinates.
 *
 * If the instance has a valid texture, samples it and multiplies with base color.
 * This allows textures to be tinted by the material color.
 *
 * @param base_color The base material color (RGBA)
 * @param uv UV coordinates (0-1 range, will wrap)
 * @return Final color (base_color * texture_color, or just base_color if no texture)
 */
__device__ float4 sampleInstanceTexture(const float4& base_color, const float2& uv) {
    const int tex_index = getInstanceTextureIndex();

    // No texture or invalid index - return base color unchanged
    if (tex_index < 0 || !params.textures || tex_index >= static_cast<int>(params.num_textures)) {
        return base_color;
    }

    // Sample the texture (tex2D returns normalized float4 for cudaReadModeNormalizedFloat)
    const cudaTextureObject_t tex = params.textures[tex_index];
    const float4 tex_color = tex2D<float4>(tex, uv.x, uv.y);

    // Multiply texture color with base color (allows tinting)
    return make_float4(
        base_color.x * tex_color.x,
        base_color.y * tex_color.y,
        base_color.z * tex_color.z,
        base_color.w * tex_color.w
    );
}

// Sample a texture by explicit index (used for normal/roughness maps).
__device__ float4 sampleTextureByIndex(int tex_index, const float2& uv) {
    if (tex_index < 0 || !params.textures || tex_index >= static_cast<int>(params.num_textures))
        return make_float4(0.5f, 0.5f, 1.0f, 1.0f);  // Flat normal default
    const cudaTextureObject_t tex = params.textures[tex_index];
    return tex2D<float4>(tex, uv.x, uv.y);
}

/**
 * Sample normal map and return a perturbed world-space normal.
 *
 * Decodes tangent-space normal from RGB [0,1] → [-1,1].
 * Constructs an orthonormal tangent frame from geometric_normal using
 * Gram-Schmidt, then transforms the tangent-space normal to world space.
 *
 * @param geometric_normal  Geometric surface normal (world space, normalised)
 * @param uv                UV coordinates
 * @param normal_tex_index  Texture index for normal map (-1 = no map)
 * @return Perturbed normal (world space, normalised), or geometric_normal if no map
 */
__device__ float3 applyNormalMap(const float3& geometric_normal, const float2& uv, int normal_tex_index) {
    if (normal_tex_index < 0 || !params.textures || normal_tex_index >= static_cast<int>(params.num_textures))
        return geometric_normal;

    const float4 raw = sampleTextureByIndex(normal_tex_index, uv);
    // Decode: [0,1]^3 → [-1,1]^3
    float3 ts_normal = make_float3(
        raw.x * 2.0f - 1.0f,
        raw.y * 2.0f - 1.0f,
        raw.z * 2.0f - 1.0f
    );
    ts_normal = normalize(ts_normal);

    // Build tangent frame via Gram-Schmidt (works for any surface normal)
    float3 up = fabsf(geometric_normal.y) < 0.99f
        ? make_float3(0.0f, 1.0f, 0.0f)
        : make_float3(1.0f, 0.0f, 0.0f);
    float3 tangent   = normalize(up - geometric_normal * dot(up, geometric_normal));
    float3 bitangent = cross(geometric_normal, tangent);

    // Transform tangent-space normal to world space
    return normalize(
        tangent   * ts_normal.x +
        bitangent * ts_normal.y +
        geometric_normal * ts_normal.z
    );
}

/**
 * Sample roughness map and return overriding roughness value.
 *
 * Uses the R channel of the texture.
 *
 * @param material_roughness  Fallback roughness from material
 * @param uv                  UV coordinates
 * @param roughness_tex_index Texture index for roughness map (-1 = no map)
 * @return Roughness value in [0,1]
 */
__device__ float applyRoughnessMap(float material_roughness, const float2& uv, int roughness_tex_index) {
    if (roughness_tex_index < 0 || !params.textures || roughness_tex_index >= static_cast<int>(params.num_textures))
        return material_roughness;
    const float4 raw = sampleTextureByIndex(roughness_tex_index, uv);
    return raw.x;  // R channel = roughness
}

__device__ float applyMetallicMap(float material_metallic, const float2& uv, int metallic_tex_index) {
    if (metallic_tex_index < 0 || !params.textures || metallic_tex_index >= static_cast<int>(params.num_textures))
        return material_metallic;
    const float4 raw = sampleTextureByIndex(metallic_tex_index, uv);
    return raw.x;  // R channel = metallic (0=dielectric, 1=metal)
}

__device__ void applyAOMap(float4& color, const float2& uv, int ao_tex_index) {
    if (ao_tex_index < 0 || !params.textures || ao_tex_index >= static_cast<int>(params.num_textures))
        return;
    const float4 raw = sampleTextureByIndex(ao_tex_index, uv);
    color.x *= raw.x; // R channel = AO multiplier
    color.y *= raw.x;
    color.z *= raw.x;
}

//==============================================================================
// Custom Sphere Intersection Program
// From NVIDIA OptiX SDK 9.0 sphere.cu
// Uses normalized direction + length correction for numerical stability
//==============================================================================
//
// DESIGN DECISION: This function (92 lines) intentionally NOT refactored.
//
// This intersection program is adapted from the NVIDIA OptiX SDK and follows
// their established patterns for numerical stability. Extracting helpers would:
// 1. Risk introducing bugs in a well-tested algorithm
// 2. Make it harder to compare with SDK reference implementation
// 3. Provide minimal benefit (the algorithm is inherently monolithic)
//
// The numerical refinement step (lines 533-547 in SDK) requires access to
// intermediate values that would complicate any extracted helper interface.
//==============================================================================
extern "C" __global__ void __intersection__sphere()
{
    const HitGroupData* hit_data = reinterpret_cast<HitGroupData*>(optixGetSbtDataPointer());

    // For IAS mode: Use object-space ray (OptiX transforms ray into object space)
    // For single-object mode: Use world-space ray
    const float3 ray_orig = params.use_ias ? optixGetObjectRayOrigin() : optixGetWorldRayOrigin();
    const float3 ray_dir  = params.use_ias ? optixGetObjectRayDirection() : optixGetWorldRayDirection();
    const float  ray_tmin = optixGetRayTmin();
    const float  ray_tmax = optixGetRayTmax();

    // For IAS mode, use unit sphere at origin (transform matrix handles position/scale)
    // For single-object mode, use sphere parameters from SBT
    float3 center;
    float radius;
    if (params.use_ias) {
        center = make_float3(0.0f, 0.0f, 0.0f);
        radius = 1.0f;
    } else {
        center = make_float3(
            hit_data->sphere_center[0],
            hit_data->sphere_center[1],
            hit_data->sphere_center[2]
        );
        radius = hit_data->sphere_radius;
    }

    // SDK approach: normalize ray direction and track length separately
    // This provides better numerical stability
    const float3 O = ray_orig - center;
    const float  l = 1.0f / length(ray_dir);  // Inverse length
    const float3 D = ray_dir * l;             // Normalized direction

    // Ray-sphere intersection with normalized direction
    float b    = dot(O, D);
    float c    = dot(O, O) - radius * radius;
    float disc = b * b - c;

    if (disc > 0.0f)
    {
        float sdisc        = sqrtf(disc);
        float root1        = (-b - sdisc);  // Near intersection (in normalized space)
        float root11       = 0.0f;
        bool  check_second = true;

        // Numerical refinement for large distances (SDK feature)
        const bool do_refine = fabsf(root1) > (SPHERE_INTERSECTION_REFINEMENT_THRESHOLD * radius);
        if (do_refine)
        {
            // Refine root1 for better accuracy
            float3 O1 = O + root1 * D;
            b         = dot(O1, D);
            c         = dot(O1, O1) - radius * radius;
            disc      = b * b - c;

            if (disc > 0.0f)
            {
                sdisc  = sqrtf(disc);
                root11 = (-b - sdisc);
            }
        }

        // Report near intersection (entry)
        float  t;
        float3 normal;
        t = (root1 + root11) * l;  // Convert back to real t using inverse length
        if (t > ray_tmin && t < ray_tmax)
        {
            normal = (O + (root1 + root11) * D) / radius;  // Outward normal
            if (optixReportIntersection(t, 0,
                __float_as_uint(normal.x),
                __float_as_uint(normal.y),
                __float_as_uint(normal.z),
                __float_as_uint(radius)))
                check_second = false;
        }

        // Report far intersection (exit)
        if (check_second)
        {
            float root2 = (-b + sdisc) + (do_refine ? root1 : 0);
            t           = root2 * l;  // Convert back to real t
            normal      = (O + root2 * D) / radius;  // Outward normal
            if (t > ray_tmin && t < ray_tmax)
                optixReportIntersection(t, 1,  // hit_kind = 1 for EXIT
                    __float_as_uint(normal.x),
                    __float_as_uint(normal.y),
                    __float_as_uint(normal.z),
                    __float_as_uint(radius));
        }
    }
}
