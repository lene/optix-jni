#ifndef SPECTRAL_COLOR_H
#define SPECTRAL_COLOR_H

#include <cuda_runtime.h>
#include <cmath>

/**
 * Hero-wavelength spectral colour shared by host (C++) and device (CUDA) code.
 *
 * A dispersive material carries one wavelength per ray and tints the ray's colour by
 * heroWavelengthToRGB. Averaged over the wavelengths drawn, the tint must be white (1, 1, 1),
 * or a dispersive material settles to a colour cast (optix-jni#126). One body serves host and
 * device, so SpectralColorTest checks the arithmetic the GPU runs.
 */

// Visible range the hero wavelength is drawn from, in nm.
static constexpr float kSpectralMinNm = 380.0f;
static constexpr float kSpectralMaxNm = 730.0f;

// Wyman et al. 2013 analytic CIE 1931 XYZ fitting functions.
// lambda in nm, returns XYZ tristimulus values (Wyman et al., JCGT 2013, Table 1).
__host__ __device__ inline float3 cieXYZFromWavelength(float lambda_nm) {
    // Clamp to visible range
    const float l = lambda_nm < kSpectralMinNm ? kSpectralMinNm
                  : (lambda_nm > kSpectralMaxNm ? kSpectralMaxNm : lambda_nm);

    // X: sum of three Gaussians
    const float x = 1.056f * expf(-0.5f * ((l - 599.8f) / 37.9f) * ((l - 599.8f) / 37.9f))
                  + 0.362f * expf(-0.5f * ((l - 442.0f) / 16.0f) * ((l - 442.0f) / 16.0f))
                  - 0.065f * expf(-0.5f * ((l - 501.1f) / 20.4f) * ((l - 501.1f) / 20.4f));

    // Y: sum of two Gaussians
    const float y = 0.821f * expf(-0.5f * ((l - 568.8f) / 46.9f) * ((l - 568.8f) / 46.9f))
                  + 0.286f * expf(-0.5f * ((l - 530.9f) / 16.3f) * ((l - 530.9f) / 16.3f));

    // Z: sum of two Gaussians
    const float z = 1.217f * expf(-0.5f * ((l - 437.0f) / 11.8f) * ((l - 437.0f) / 11.8f))
                  + 0.681f * expf(-0.5f * ((l - 459.0f) / 26.0f) * ((l - 459.0f) / 26.0f));

    return make_float3(x, y, z);
}

// XYZ -> sRGB linear matrix (sRGB primaries, D65 white point)
__host__ __device__ inline float3 xyzToSRGB(float3 xyz) {
    return make_float3(
         3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
        -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
         0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z
    );
}

// Mean over a uniform wavelength in [380, 730] nm of the clamped, 3x-scaled sRGB response of
// the CIE curves, per channel. Dividing by it makes the mean tint exactly white. Re-derive these
// if the CIE fit, the matrix or the wavelength range change: SpectralColorTest checks them.
static constexpr float kSpectralMeanR = 1.7599f;
static constexpr float kSpectralMeanG = 0.9458f;
static constexpr float kSpectralMeanB = 0.7044f;

/** Hero-wavelength spectral estimator.
  *  Given a wavelength in [380, 730] nm, returns the RGB throughput multiplier that carries one
  *  wavelength's worth of spectral energy. Negative sRGB components (colours outside the sRGB
  *  gamut) are clamped to 0, so the framebuffer never sees a negative.
  *
  *  The mean over a uniform wavelength is (1, 1, 1): each channel is divided by its mean. The
  *  3x scale and the clamp alone gave (1.76, 0.95, 0.70), a flat orange-brown (optix-jni#126).
  *  Dividing keeps the wavelength-to-wavelength differences, the fringes, intact.
  */
__host__ __device__ inline float3 heroWavelengthToRGB(float lambda_nm) {
    const float3 xyz = cieXYZFromWavelength(lambda_nm);
    const float3 rgb = xyzToSRGB(xyz);
    return make_float3(
        fmaxf(0.0f, rgb.x * 3.0f) / kSpectralMeanR,
        fmaxf(0.0f, rgb.y * 3.0f) / kSpectralMeanG,
        fmaxf(0.0f, rgb.z * 3.0f) / kSpectralMeanB
    );
}

#endif  // SPECTRAL_COLOR_H
