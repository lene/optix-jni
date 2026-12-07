#ifndef RENDER_CONFIG_H
#define RENDER_CONFIG_H

// This header is only included by .cpp files, so it's safe to include OptiXData.h
// (OptiXData.h has CUDA-specific syntax that won't work if transitively included in other headers)
#if !defined(__CUDACC__) && !defined(__align__)
#define __align__(n)  alignas(n)
#endif

#include <cmath>
#include <limits>

#include "EnvMapMapping.h"
#include "OptiXData.h"
#include "OptiXConstants.h"

static constexpr float kDegreesToRadians = 0.017453292519943295f;

/**
 * Encapsulates all rendering configuration options.
 * Manages shadows, antialiasing, caustics, plane appearance, and image dimensions.
 *
 * Responsibilities:
 * - Store rendering configuration values
 * - Provide access to rendering settings
 * - Manage plane color modes (solid vs checkerboard)
 */
class RenderConfig {
public:
    RenderConfig();

    // Image dimensions
    void setImageDimensions(int width, int height);
    int getImageWidth() const { return image_width; }
    int getImageHeight() const { return image_height; }

    // Shadow configuration
    void setShadows(bool enabled);
    bool getShadowsEnabled() const { return shadows_enabled; }
    void setTransparentShadows(bool enabled) { transparent_shadows_enabled = enabled; }
    bool getTransparentShadowsEnabled() const { return transparent_shadows_enabled; }

    // Antialiasing configuration
    void setAntialiasing(bool enabled, int maxDepth, float threshold);
    bool getAAEnabled() const { return aa_enabled; }
    int getAAMaxDepth() const { return aa_max_depth; }
    float getAAThreshold() const { return aa_threshold; }

    // Ray depth configuration
    void setMaxRayDepth(int depth) { max_ray_depth = depth; }
    int getMaxRayDepth() const { return max_ray_depth; }
    void setMinRayWeight(float weight) { min_ray_weight = weight; }
    float getMinRayWeight() const { return min_ray_weight; }

    // Caustics (Progressive Photon Mapping) configuration
    void setCaustics(bool enabled, int photonsPerIter, int iterations, float initialRadius, float alpha);
    bool getCausticsEnabled() const { return caustics_enabled; }
    int getCausticsPhotonsPerIter() const { return caustics_photons_per_iter; }
    int getCausticsIterations() const { return caustics_iterations; }
    float getCausticsInitialRadius() const { return caustics_initial_radius; }
    float getCausticsAlpha() const { return caustics_alpha; }
    // Scale of the caustic radiance; a setting of its own so that setCaustics (and disabling
    // caustics) does not reset it.
    void setCausticsIntensity(float intensity) { caustics_intensity = intensity; }
    float getCausticsIntensity() const { return caustics_intensity; }

    // Background color configuration
    void setBackgroundColor(float r, float g, float b) { bg_r = r; bg_g = g; bg_b = b; }
    float getBackgroundR() const { return bg_r; }
    float getBackgroundG() const { return bg_g; }
    float getBackgroundB() const { return bg_b; }

    // Fog configuration
    void setFog(float density, float r, float g, float b) {
        fog_density = density; fog_r = r; fog_g = g; fog_b = b;
    }
    float getFogDensity() const { return fog_density; }
    float getFogR() const { return fog_r; }
    float getFogG() const { return fog_g; }
    float getFogB() const { return fog_b; }

    // Environment map configuration
    void setEnvMapIndex(int idx) { env_map_index = idx; }
    int getEnvMapIndex() const { return env_map_index; }

    // Tone mapping configuration (0=none/clip, 1=reinhard, 2=aces)
    void setToneMapping(int op, float exp) { tonemap_operator = op; tonemap_exposure = exp; }
    int getToneMappingOperator() const { return tonemap_operator; }
    float getToneMappingExposure() const { return tonemap_exposure; }

    // IBL
    void setIBL(bool enabled, float strength, int samples) {
        ibl_enabled  = enabled;
        ibl_strength = strength;
        ibl_samples  = samples;
    }
    // Ambient light (optix-jni#106): samples > 0 weights the fill by ambient occlusion within
    // radius, 0 keeps the constant fill.
    void setAmbient(int samples, float radius) {
        ambient_ao_samples = samples;
        ambient_ao_radius  = radius;
    }
    int   getAmbientAoSamples() const { return ambient_ao_samples; }
    float getAmbientAoRadius()  const { return ambient_ao_radius;  }

    // IBL sun exclusion: the env texels within `half_angle_deg` of the direction (x, y, z), which
    // need not be normalised and points to the sun, count as black for the IBL estimate. The
    // background still shows them. The JNI boundary checks the direction and the angle.
    void setIBLSunExclusion(float x, float y, float z, float half_angle_deg) {
        const float norm = std::sqrt(x * x + y * y + z * z);
        ibl_sun_exclusion.axis           = make_float3(x / norm, y / norm, z / norm);
        ibl_sun_exclusion.cos_half_angle = std::cos(half_angle_deg * kDegreesToRadians);
    }
    void setIBLSunExclusion(const EnvExclusionCone& cone) { ibl_sun_exclusion = cone; }
    void clearIBLSunExclusion() { ibl_sun_exclusion = EnvExclusionCone{}; }
    bool hasIBLSunExclusion() const { return ibl_sun_exclusion.cos_half_angle <= 1.0f; }
    const EnvExclusionCone& getIBLSunExclusion() const { return ibl_sun_exclusion; }

    bool  getIBLEnabled()  const { return ibl_enabled;  }
    float getIBLStrength() const { return ibl_strength; }
    int   getIBLSamples()  const { return ibl_samples;  }

    // Accumulation
    void setAccumulationFrames(int n) { accumulation_frames = n; }
    int  getAccumulationFrames() const { return accumulation_frames; }

    // Plane appearance configuration
    void clearPlanes();
    void addPlaneSolidColor(int axis, bool positive, float value, float r, float g, float b);
    void addPlaneCheckerColors(int axis, bool positive, float value,
                               float r1, float g1, float b1,
                               float r2, float g2, float b2);
    void addPlane(int axis, bool positive, float value);  // default gray checker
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
    const PlaneParams* getPlanes() const { return planes; }
    int getNumPlanes() const { return num_planes; }

private:
    // Image dimensions
    int image_width = -1;
    int image_height = -1;

    // Shadow configuration
    bool shadows_enabled = true;
    bool transparent_shadows_enabled = false;  // Sprint 13.2

    // Antialiasing configuration
    bool aa_enabled = false;
    int aa_max_depth = 2;
    float aa_threshold = RayTracingConstants::AA_DEFAULT_THRESHOLD;

    // Ray depth
    int max_ray_depth = MAX_TRACE_DEPTH;
    float min_ray_weight = DEFAULT_MIN_RAY_WEIGHT;

    // Caustics configuration
    bool caustics_enabled = false;
    int caustics_photons_per_iter = RayTracingConstants::DEFAULT_PHOTONS_PER_ITER;
    int caustics_iterations = RayTracingConstants::DEFAULT_CAUSTICS_ITERATIONS;
    float caustics_initial_radius = RayTracingConstants::DEFAULT_INITIAL_RADIUS;
    float caustics_alpha = RayTracingConstants::DEFAULT_PPM_ALPHA;
    float caustics_intensity = RayTracingConstants::DEFAULT_CAUSTICS_INTENSITY;

    // Background color
    float bg_r = OptiXConstants::DEFAULT_BG_R;
    float bg_g = OptiXConstants::DEFAULT_BG_G;
    float bg_b = OptiXConstants::DEFAULT_BG_B;

    // Fog
    float fog_density = 0.0f;
    float fog_r = 0.8f, fog_g = 0.8f, fog_b = 0.9f;

    // Environment map
    int env_map_index = -1;

    // Tone mapping
    int   tonemap_operator = 0;    // 0=none, 1=reinhard, 2=aces
    float tonemap_exposure = 1.0f;

    // IBL
    bool  ibl_enabled         = false;
    float ibl_strength        = 1.0f;
    int   ibl_samples         = 1;
    EnvExclusionCone ibl_sun_exclusion;  // selects nothing by default
    int   accumulation_frames = 1;

    // Ambient light: occlusion-weighted by default, every occluder counts (sky visibility)
    int   ambient_ao_samples  = RayTracingConstants::DEFAULT_AMBIENT_AO_SAMPLES;
    float ambient_ao_radius   = std::numeric_limits<float>::infinity();

    // Plane appearance
    PlaneParams planes[RayTracingConstants::MAX_PLANES] = {};
    int num_planes = 0;
};

#endif // RENDER_CONFIG_H
