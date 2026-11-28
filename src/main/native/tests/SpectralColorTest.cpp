#include <cmath>
#include <limits>

#include <gtest/gtest.h>
#include "SpectralColor.h"

// A dispersive material draws one hero wavelength per ray and multiplies the ray's colour by
// heroWavelengthToRGB. Accumulated over many frames the tints average out; the average must be
// white, or the material settles to a colour cast (optix-jni#126: before the fix the mean tint
// over [380, 730] nm was about (1.76, 0.95, 0.70), a flat orange-brown).

namespace {
constexpr int kBinCount = 351;
constexpr int kFineSteps = 35001;  // 0.01 nm
constexpr float kWhiteTolerance = 0.01f;       // the issue's acceptance: within 1 %
constexpr float kMidpointTolerance = 0.002f;   // bin midpoints sample the range evenly
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

struct Mean {
    double r = 0.0, g = 0.0, b = 0.0;
};

Mean meanOf(const Mean& sum, int samples) {
    return {sum.r / samples, sum.g / samples, sum.b / samples};
}

Mean add(const Mean& sum, float3 tint) {
    return {sum.r + tint.x, sum.g + tint.y, sum.b + tint.z};
}

// Mean tint at `samples` evenly spaced wavelengths from 380 to 730 nm, both ends included.
Mean meanTint(int samples) {
    Mean sum;
    const float step = (kSpectralMaxNm - kSpectralMinNm) / static_cast<float>(samples - 1);
    for (int i = 0; i < samples; ++i) {
        sum = add(sum, heroWavelengthToRGB(kSpectralMinNm + step * static_cast<float>(i)));
    }
    return meanOf(sum, samples);
}

// Mean tint of the camera path's wavelengths: one pixel hash for each of the 350 bins.
Mean meanCameraTint() {
    Mean sum;
    for (unsigned int hash = 0; hash < kSpectralBinCount; ++hash) {
        sum = add(sum, heroWavelengthToRGB(spectralHeroLambda(hash)));
    }
    return meanOf(sum, static_cast<int>(kSpectralBinCount));
}

::testing::AssertionResult IsWhite(const Mean& mean, float tolerance) {
    if (std::fabs(mean.r - 1.0) <= tolerance && std::fabs(mean.g - 1.0) <= tolerance &&
        std::fabs(mean.b - 1.0) <= tolerance) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure()
        << "mean tint (" << mean.r << ", " << mean.g << ", " << mean.b << ") is not (1, 1, 1) within "
        << tolerance;
}
}  // namespace

TEST(SpectralColorTest, MeanTintOverVisibleRangeIsWhite) {
    EXPECT_TRUE(IsWhite(meanTint(kBinCount), kWhiteTolerance));
}

TEST(SpectralColorTest, MeanTintOverContinuousRangeIsWhite) {
    // The photon tracer draws a continuous wavelength; a fine grid stands in for it.
    EXPECT_TRUE(IsWhite(meanTint(kFineSteps), kWhiteTolerance));
}

TEST(SpectralColorTest, MeanTintOfTheCameraPathsWavelengthsIsWhite) {
    EXPECT_TRUE(IsWhite(meanCameraTint(), kMidpointTolerance));
}

TEST(SpectralColorTest, CameraWavelengthsAreBinMidpointsInsideTheRange) {
    EXPECT_FLOAT_EQ(spectralHeroLambda(0u), 380.5f);
    EXPECT_FLOAT_EQ(spectralHeroLambda(349u), 729.5f);
    EXPECT_FLOAT_EQ(spectralHeroLambda(350u), 380.5f);  // the hash wraps around the bins
    for (unsigned int hash = 0; hash < 3u * kSpectralBinCount; ++hash) {
        const float lambda = spectralHeroLambda(hash * 2654435761u);
        EXPECT_GE(lambda, kSpectralMinNm);
        EXPECT_LE(lambda, kSpectralMaxNm);
    }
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

// The wavelength payload protocol: sign is "tint applied above", magnitude the wavelength.

TEST(SpectralPayloadTest, VisibleWavelengthsAreReadAsWavelengths) {
    EXPECT_FLOAT_EQ(spectralLambdaNm(380.0f), 380.0f);
    EXPECT_FLOAT_EQ(spectralLambdaNm(555.5f), 555.5f);
    EXPECT_FLOAT_EQ(spectralLambdaNm(730.0f), 730.0f);
    EXPECT_FLOAT_EQ(spectralLambdaNm(-555.5f), 555.5f);  // tinted above: still the wavelength
}

TEST(SpectralPayloadTest, ValuesThatAreNoWavelengthReadAsNone) {
    for (const float payload : {0.0f, -0.0f, kNaN, std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(), 379.9f, 730.1f, -379.9f,
                                -730.1f, 1.0f, -1.0f, 1.0e30f, -1.0e30f}) {
        EXPECT_EQ(spectralLambdaNm(payload), 0.0f) << "payload " << payload;
        EXPECT_FALSE(spectralTintOwed(payload)) << "payload " << payload;
    }
}

TEST(SpectralPayloadTest, ATintIsOwedUntilTheRayIsMarked) {
    EXPECT_TRUE(spectralTintOwed(555.5f));
    const float marked = spectralMarkTinted(555.5f);
    EXPECT_FALSE(spectralTintOwed(marked));
    EXPECT_FLOAT_EQ(spectralLambdaNm(marked), 555.5f);
}

TEST(SpectralPayloadTest, MarkingTwiceChangesNothing) {
    const float once = spectralMarkTinted(555.5f);
    EXPECT_FLOAT_EQ(spectralMarkTinted(once), once);
}

TEST(SpectralPayloadTest, AnInvalidPayloadMarksToNone) {
    EXPECT_EQ(spectralLambdaNm(spectralMarkTinted(kNaN)), 0.0f);
    EXPECT_EQ(spectralLambdaNm(spectralMarkTinted(12.0f)), 0.0f);
    EXPECT_FALSE(spectralTintOwed(spectralMarkTinted(12.0f)));
}

TEST(SpectralPayloadTest, ChildPayloadFollowsWhoAppliesTheTint) {
    // The refraction that applies the tint marks the rays below it ...
    EXPECT_FLOAT_EQ(spectralChildPayload(555.5f, true), -555.5f);
    // ... any other ray hands its payload on as it is, flag included ...
    EXPECT_FLOAT_EQ(spectralChildPayload(555.5f, false), 555.5f);
    EXPECT_FLOAT_EQ(spectralChildPayload(-555.5f, false), -555.5f);
    // ... and a payload without a wavelength becomes a clean 0, never garbage.
    EXPECT_EQ(spectralChildPayload(kNaN, false), 0.0f);
    EXPECT_EQ(spectralChildPayload(-12.0f, false), 0.0f);
    EXPECT_EQ(spectralChildPayload(12.0f, true), 0.0f);
}
