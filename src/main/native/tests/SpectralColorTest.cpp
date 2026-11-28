#include <cmath>

#include <gtest/gtest.h>
#include "SpectralColor.h"

// A dispersive material draws one hero wavelength per ray and multiplies the ray's colour by
// heroWavelengthToRGB. Accumulated over many frames the tints average out; the average must be
// white, or the material settles to a colour cast (optix-jni#126: before the fix the mean tint
// over [380, 730] nm was about (1.76, 0.95, 0.70), a flat orange-brown).

namespace {
// Matches the integer-nanometre bins raygen_primary.cu draws (380 + hash % 351), and the
// continuous uniform draw of caustics_ppm.cu closely: both are uniform over [380, 730] nm.
constexpr int kBinCount = 351;
constexpr int kFineSteps = 35001;  // 0.01 nm
constexpr float kWhiteTolerance = 0.01f;  // the issue's acceptance: within 1 %

// Mean tint at `samples` evenly spaced wavelengths from 380 to 730 nm, both ends included.
float3 meanTint(int samples) {
    double r = 0.0, g = 0.0, b = 0.0;
    const float step = (kSpectralMaxNm - kSpectralMinNm) / static_cast<float>(samples - 1);
    for (int i = 0; i < samples; ++i) {
        const float3 tint = heroWavelengthToRGB(kSpectralMinNm + step * static_cast<float>(i));
        r += tint.x;
        g += tint.y;
        b += tint.z;
    }
    return make_float3(static_cast<float>(r / samples), static_cast<float>(g / samples),
                       static_cast<float>(b / samples));
}
}  // namespace

namespace {
::testing::AssertionResult IsWhite(float3 mean) {
    if (std::fabs(mean.x - 1.0f) <= kWhiteTolerance && std::fabs(mean.y - 1.0f) <= kWhiteTolerance &&
        std::fabs(mean.z - 1.0f) <= kWhiteTolerance) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure()
        << "mean tint (" << mean.x << ", " << mean.y << ", " << mean.z << ") is not (1, 1, 1) within "
        << kWhiteTolerance;
}
}  // namespace

TEST(SpectralColorTest, MeanTintOverVisibleRangeIsWhite) {
    EXPECT_TRUE(IsWhite(meanTint(kBinCount)));
}

TEST(SpectralColorTest, MeanTintOverContinuousRangeIsWhite) {
    // The photon tracer draws a continuous wavelength; a fine grid stands in for it.
    EXPECT_TRUE(IsWhite(meanTint(kFineSteps)));
}

TEST(SpectralColorTest, TintNeverHasNegativeComponents) {
    for (int i = 0; i < kBinCount; ++i) {
        const float3 tint = heroWavelengthToRGB(kSpectralMinNm + static_cast<float>(i));
        EXPECT_GE(tint.x, 0.0f) << "lambda " << (kSpectralMinNm + i);
        EXPECT_GE(tint.y, 0.0f) << "lambda " << (kSpectralMinNm + i);
        EXPECT_GE(tint.z, 0.0f) << "lambda " << (kSpectralMinNm + i);
    }
}

TEST(SpectralColorTest, FringesSurvive) {
    // Only the mean is corrected: red light stays red-dominant and blue light blue-dominant.
    const float3 red = heroWavelengthToRGB(650.0f);
    const float3 blue = heroWavelengthToRGB(450.0f);
    EXPECT_GT(red.x, 2.0f * red.z);
    EXPECT_GT(blue.z, 2.0f * blue.x);
}
