#include <jni.h>
#include "include/OptiXWrapper.h"
#include "include/MaterialPayload.h"
#include "include/OptiXFileUtils.h"
#include "include/JniChecks.h"
#include "include/CudaContextLost.h"
#include "include/AllocationFaults.h"
#include <iostream>
#include "include/OptixLogging.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <vector>

/**
 * @file JNIBindings.cpp
 * @brief JNI bindings for OptiXRenderer Scala class
 *
 * Each OptiXRenderer instance maintains its own native OptiXWrapper pointer,
 * stored in the `nativeHandle` field as a jlong. This enables proper
 * multi-instance support without global state.
 *
 * Handle management:
 * - nativeHandle == 0: Not initialized
 * - nativeHandle != 0: Points to valid OptiXWrapper instance
 */

extern "C" {

/**
 * Get the OptiXWrapper instance from the Java object's nativeHandle field.
 * Returns nullptr if not initialized.
 */
// optix-jni#71: dispose deleted the wrapper while another thread's render or scene call still
// used it (use-after-free). Every entry holds this lock shared for its whole call; initialize and
// dispose hold it exclusively, so dispose waits for calls in flight and later calls see a null
// handle. ponytail: one lock for all renderers -- disposing one waits for calls on the others;
// a per-handle reference count if that latency ever matters.
static std::shared_mutex g_lifecycle;
using LifecycleShared = std::shared_lock<std::shared_mutex>;
using LifecycleExclusive = std::unique_lock<std::shared_mutex>;

static OptiXWrapper* getWrapper(JNIEnv* env, jobject obj) {
    jclass cls = env->GetObjectClass(obj);
    jfieldID fid = env->GetFieldID(cls, "nativeHandle", "J");
    if (fid == nullptr) {
        // GetFieldID left a NoSuchFieldError pending; the caller returns and the JVM throws it.
        OPTIX_LOG(ERROR) << "[JNI] Failed to get nativeHandle field" << std::endl;
        return nullptr;
    }
    jlong handle = env->GetLongField(obj, fid);
    return reinterpret_cast<OptiXWrapper*>(handle);
}

static void throwException(JNIEnv* env, const char* className, const char* msg);

/**
 * The wrapper of an initialized renderer, for every entry but the lifecycle ones (optix-jni#72,
 * #73). A call before initialize() or after dispose() used to be skipped silently, or return -1
 * or null; it throws IllegalStateException, and the entry returns its default. After a sticky
 * CUDA error it throws CudaContextLost, which the entry's catch turns into
 * OptiXContextLostException: no call runs into the lost context.
 */
static OptiXWrapper* liveWrapper(JNIEnv* env, jobject obj) {
    OptiXWrapper* wrapper = getWrapper(env, obj);
    if (wrapper == nullptr) {
        if (!env->ExceptionCheck()) {
            throwException(env, "java/lang/IllegalStateException",
                           "OptiXRenderer is not initialized: call initialize() first, and nothing after dispose()");
        }
        return nullptr;
    }
    throwIfContextLost();
    return wrapper;
}

/**
 * Set the OptiXWrapper instance pointer in the Java object's nativeHandle field.
 */
static void setWrapper(JNIEnv* env, jobject obj, OptiXWrapper* wrapper) {
    jclass cls = env->GetObjectClass(obj);
    jfieldID fid = env->GetFieldID(cls, "nativeHandle", "J");
    if (fid == nullptr) {
        OPTIX_LOG(ERROR) << "[JNI] Failed to get nativeHandle field" << std::endl;
        return;
    }
    env->SetLongField(obj, fid, reinterpret_cast<jlong>(wrapper));
}

// Safe throw: if FindClass returns null it already threw OutOfMemoryError; we leave it.
static void throwException(JNIEnv* env, const char* className, const char* msg) {
    jclass cls = env->FindClass(className);
    if (cls) env->ThrowNew(cls, msg);
}

// Sprint 35 F11/CR-9: native runtime failures cross into the JVM as this optix-jni-owned type
// (io.github.lene.optix.OptiXException extends RuntimeException) instead of a bare
// java.lang.RuntimeException, giving the application one type to translate at its boundary.
// Argument-precondition failures stay as IllegalArgumentException (readMaterialPayload, and the
// per-entry array-length / texture-dimension / light-count checks) — see JniErrorSurfaceSuite.
#define OPTIX_EXCEPTION_CLASS "io/github/lene/optix/OptiXException"

#define OPTIX_CONTEXT_LOST_CLASS "io/github/lene/optix/OptiXContextLostException"

// A native failure as its Java type (optix-jni#73): a lost CUDA context -- a sticky error, which
// only a new process recovers from -- is OptiXContextLostException, anything else OptiXException.
static void throwOptiXFailure(JNIEnv* env, const std::exception& e) {
    const bool lost = dynamic_cast<const CudaContextLost*>(&e) != nullptr;
    throwException(env, lost ? OPTIX_CONTEXT_LOST_CLASS : OPTIX_EXCEPTION_CLASS, e.what());
}

// Sprint 35 CR-4: every JNIEXPORT ends with a catch(...) so a non-std::exception native throw
// (a raw OptiX/CUDA error type, or `throw 42`) can never unwind across the JNI frame into the
// JVM as undefined behaviour. Two variants preserve each entry's existing contract: _LOG for the
// graceful-degradation setters that log and swallow, _THROW for entries that surface failures.
// The _RET variants add the graceful default return for non-void entries. __func__ resolves to
// the JNIEXPORT's own name, so no per-site message string is needed.
#define JNI_CATCH_UNKNOWN_LOG \
    catch (...) { OPTIX_LOG(ERROR) << "[JNI] Unknown error in " << __func__ << std::endl; }
#define JNI_CATCH_UNKNOWN_LOG_RET(ret) \
    catch (...) { OPTIX_LOG(ERROR) << "[JNI] Unknown error in " << __func__ << std::endl; return ret; }
#define JNI_CATCH_UNKNOWN_THROW \
    catch (...) { throwException(env, OPTIX_EXCEPTION_CLASS, \
        (std::string("Unknown native error in ") + __func__).c_str()); }
#define JNI_CATCH_UNKNOWN_THROW_RET(ret) \
    catch (...) { throwException(env, OPTIX_EXCEPTION_CLASS, \
        (std::string("Unknown native error in ") + __func__).c_str()); return ret; }

JNIEXPORT jboolean JNICALL Java_io_github_lene_optix_OptiXRenderer_initializeNative(JNIEnv* env, jobject obj, jint maxInstances, jstring ptxPath) {
    try {
        if (ptxPath != nullptr) {
            const char* path = env->GetStringUTFChars(ptxPath, nullptr);
            if (path != nullptr) {
                optix_utils::preferredPTXPath() = path;
                env->ReleaseStringUTFChars(ptxPath, path);
            }
        }
        LifecycleExclusive lifecycle(g_lifecycle);
        // Check if already initialized (defensive check - Scala layer should prevent this)
        const OptiXWrapper* existing = getWrapper(env, obj);
        if (existing != nullptr) {
            // Already initialized at native level - this shouldn't happen if Scala
            // idempotence layer is working correctly, but we handle it gracefully
            return JNI_TRUE;
        }

        // Create new wrapper instance for this Java object
        OptiXWrapper* wrapper = new OptiXWrapper();
        bool success = wrapper->initialize(static_cast<unsigned int>(maxInstances));

        if (success) {
            setWrapper(env, obj, wrapper);
            return JNI_TRUE;
        } else {
            // Initialization failed, clean up
            delete wrapper;
            return JNI_FALSE;
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in initializeNative: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return JNI_FALSE;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(JNI_FALSE)
}

JNIEXPORT jlong JNICALL Java_io_github_lene_optix_OptiXRenderer_freeGpuMemoryBytes(
    JNIEnv* env, jobject /*obj*/) {
    try {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (err != cudaSuccess) {
            throwException(env, OPTIX_EXCEPTION_CLASS,
                (std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(err)).c_str());
            return 0;
        }
        return static_cast<jlong>(free_bytes);
    } catch (const std::exception& e) {
        throwOptiXFailure(env, e);
        return 0;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(0)
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setSphere(
    JNIEnv* env, jobject obj, jfloat x, jfloat y, jfloat z, jfloat radius) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setSphere(x, y, z, radius);
        } else {
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setSphere: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setSphereColorNative(
    JNIEnv* env, jobject obj, jfloat r, jfloat g, jfloat b, jfloat a) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setSphereColor(r, g, b, a);
        } else {
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setSphereColor: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setIOR(
    JNIEnv* env, jobject obj, jfloat ior) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setIOR(ior);
        } else {
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setIOR: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setScale(
    JNIEnv* env, jobject obj, jfloat scale) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setScale(scale);
        } else {
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setScale: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setCameraNative(
    JNIEnv* env, jobject obj, jfloatArray eye, jfloatArray lookAt, jfloatArray up, jfloat horizontalFovDegrees) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            // CR-4: guard the array fetches — a null or short eye/lookAt/up would otherwise reach
            // GetFloatArrayElements(null)/setCamera and SEGV from this public JNI entry point.
            if (eye == nullptr || lookAt == nullptr || up == nullptr ||
                env->GetArrayLength(eye) < 3 || env->GetArrayLength(lookAt) < 3 ||
                env->GetArrayLength(up) < 3) {
                throwException(env, "java/lang/IllegalArgumentException",
                    "setCamera: eye/lookAt/up must each be a non-null float[>=3]");
                return;
            }
            jfloat* eyeArr = env->GetFloatArrayElements(eye, nullptr);
            jfloat* lookAtArr = env->GetFloatArrayElements(lookAt, nullptr);
            jfloat* upArr = env->GetFloatArrayElements(up, nullptr);

            wrapper->setCamera(eyeArr, lookAtArr, upArr, horizontalFovDegrees);

            // Read-only inputs: JNI_ABORT skips the needless copy-back.
            env->ReleaseFloatArrayElements(eye, eyeArr, JNI_ABORT);
            env->ReleaseFloatArrayElements(lookAt, lookAtArr, JNI_ABORT);
            env->ReleaseFloatArrayElements(up, upArr, JNI_ABORT);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setCamera: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_updateImageDimensions(
    JNIEnv* env, jobject obj, jint width, jint height) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->updateImageDimensions(width, height);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in updateImageDimensions: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setLight(
    JNIEnv* env, jobject obj, jfloatArray direction, jfloat intensity) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        // A null or short direction reached setLight, which reads three floats (optix-jni#69).
        if (wrapper != nullptr && jni_checks::requireMinLength(env, direction, "direction", 3)) {
            jfloat* dirArr = env->GetFloatArrayElements(direction, nullptr);
            if (dirArr == nullptr) return;
            wrapper->setLight(dirArr, intensity);
            env->ReleaseFloatArrayElements(direction, dirArr, JNI_ABORT); // read-only input
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setLight: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setLights(
    JNIEnv* env, jobject obj, jobjectArray lightsArray) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr || !jni_checks::requireNonNull(env, lightsArray, "lights")) {
            return;
        }

        jsize count = env->GetArrayLength(lightsArray);

        // Validate count BEFORE creating stack array to prevent buffer overflow
        if (count < 0 || count > RayTracingConstants::MAX_LIGHTS) {
            std::string message = "Light count " + std::to_string(count) +
                                " out of range [0, " + std::to_string(RayTracingConstants::MAX_LIGHTS) + "]";
            throwException(env, "java/lang/IllegalArgumentException", message.c_str());
            return;
        }

        // Find Light class and field IDs
        jclass lightClass = env->FindClass("io/github/lene/optix/Light");
        if (lightClass == nullptr) {
            throwException(env, OPTIX_EXCEPTION_CLASS, "Failed to find Light class");
            return;
        }

        jfieldID typeField      = env->GetFieldID(lightClass, "lightType",      "I");
        jfieldID directionField = env->GetFieldID(lightClass, "direction",      "[F");
        jfieldID positionField  = env->GetFieldID(lightClass, "position",       "[F");
        jfieldID colorField     = env->GetFieldID(lightClass, "color",          "[F");
        jfieldID intensityField = env->GetFieldID(lightClass, "intensity",      "F");
        jfieldID shapeField     = env->GetFieldID(lightClass, "shape",          "I");
        jfieldID normalField    = env->GetFieldID(lightClass, "normal",         "[F");
        jfieldID radiusField    = env->GetFieldID(lightClass, "radius",         "F");
        jfieldID samplesField   = env->GetFieldID(lightClass, "shadowSamples",  "I");

        if (typeField == nullptr || directionField == nullptr || positionField == nullptr ||
            colorField == nullptr || intensityField == nullptr ||
            shapeField == nullptr || normalField == nullptr ||
            radiusField == nullptr || samplesField == nullptr) {
            throwException(env, OPTIX_EXCEPTION_CLASS, "Failed to find Light fields");
            return;
        }

        // CR-4: fetch a float3 array field with null + length guards. A Light with a null or
        // short direction/position/color/normal array previously reached memcpy(dst, nullptr, 12)
        // → guaranteed SEGV one null field away from this public JNI entry point. On a bad field
        // this throws IllegalArgumentException and the caller returns (pending exception propagates).
        auto copyFloat3Field = [&](jobject lightObj, jfieldID field, const char* name, float* dst) -> bool {
            jfloatArray arr = static_cast<jfloatArray>(env->GetObjectField(lightObj, field));
            if (arr == nullptr) {
                throwException(env, "java/lang/IllegalArgumentException",
                    (std::string("setLights: light ") + name + " array is null").c_str());
                return false;
            }
            if (env->GetArrayLength(arr) < 3) {
                env->DeleteLocalRef(arr);
                throwException(env, "java/lang/IllegalArgumentException",
                    (std::string("setLights: light ") + name + " array length < 3").c_str());
                return false;
            }
            jfloat* p = env->GetFloatArrayElements(arr, nullptr);
            if (p == nullptr) {
                env->DeleteLocalRef(arr);
                throwException(env, "java/lang/IllegalArgumentException",
                    (std::string("setLights: could not read light ") + name + " array").c_str());
                return false;
            }
            std::memcpy(dst, p, 3 * sizeof(float));
            env->ReleaseFloatArrayElements(arr, p, JNI_ABORT);
            env->DeleteLocalRef(arr);
            return true;
        };

        // Convert Java lights to C++ lights
        Light lights[RayTracingConstants::MAX_LIGHTS];
        for (jsize i = 0; i < count; ++i) {
            jobject lightObj = env->GetObjectArrayElement(lightsArray, i);
            if (lightObj == nullptr) {
                OPTIX_LOG(ERROR) << "[JNI] Light at index " << i << " is null" << std::endl;
                continue;
            }

            // Extract fields
            jint type = env->GetIntField(lightObj, typeField);
            lights[i].type = static_cast<LightType>(type);

            if (!copyFloat3Field(lightObj, directionField, "direction", lights[i].direction)) return;
            if (!copyFloat3Field(lightObj, positionField, "position", lights[i].position)) return;
            if (!copyFloat3Field(lightObj, colorField, "color", lights[i].color)) return;

            lights[i].intensity = env->GetFloatField(lightObj, intensityField);

            // Area light fields (harmlessly ignored for DIRECTIONAL/POINT)
            lights[i].shape = static_cast<AreaLightShape>(env->GetIntField(lightObj, shapeField));

            if (!copyFloat3Field(lightObj, normalField, "normal", lights[i].normal)) return;

            lights[i].radius = env->GetFloatField(lightObj, radiusField);
            lights[i].shadow_samples = env->GetIntField(lightObj, samplesField);

            env->DeleteLocalRef(lightObj);
        }

        // Call C++ method (may throw std::invalid_argument)
        wrapper->setLights(lights, count);

    } catch (const std::invalid_argument& e) {
        throwException(env, "java/lang/IllegalArgumentException", e.what());
    } catch (const std::exception& e) {
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setShadows(
    JNIEnv* env, jobject obj, jboolean enabled) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setShadows(enabled == JNI_TRUE);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setShadows: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setTransparentShadowsNative(
    JNIEnv* env, jobject obj, jboolean enabled) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setTransparentShadows(enabled == JNI_TRUE);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setTransparentShadows: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setBackgroundColorNative(
    JNIEnv* env, jobject obj, jfloat r, jfloat g, jfloat b) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setBackgroundColor(r, g, b);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setBackgroundColor: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setFogNative(
    JNIEnv* env, jobject obj, jfloat density, jfloat r, jfloat g, jfloat b)
{
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setFog(density, r, g, b);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setFog: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setEnvironmentMapNative(
    JNIEnv* env, jobject obj, jint textureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setEnvironmentMap((int)textureIndex);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setEnvironmentMap: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setToneMappingNative(
    JNIEnv* env, jobject obj, jint operatorId, jfloat exposure) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setToneMapping((int)operatorId, (float)exposure);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setToneMapping: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setIBLNative(
    JNIEnv* env, jobject obj, jboolean enabled, jfloat strength, jint samples) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        // Range checks here and below: optix-jni#70 (loop counts and depths reached the device
        // unchecked).
        if (wrapper != nullptr &&
            (!enabled || jni_checks::requireRange<jint>(env, samples, 1,
                                                        jni_checks::kMaxIblSamples, "IBL samples")))
            wrapper->setIBL((bool)enabled, (float)strength, (int)samples);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setIBL: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

// With `enabled`, the env texels within half_angle_deg of (x, y, z) count as black for image-based
// lighting (the background still shows them); without, the exclusion ends and the rest is unused.
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setIBLSunExclusionNative(
    JNIEnv* env, jobject obj, jboolean enabled, jfloat x, jfloat y, jfloat z,
    jfloat half_angle_deg) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return;
        if (!enabled) {
            wrapper->clearIBLSunExclusion();
        } else if (jni_checks::requireDirection(env, x, y, z, "sun direction") &&
                   jni_checks::requireRange<jfloat>(
                       env, half_angle_deg, std::numeric_limits<jfloat>::min(),
                       jni_checks::kMaxSunExclusionHalfAngleDegrees, "sun exclusion half-angle")) {
            wrapper->setIBLSunExclusion((float)x, (float)y, (float)z, (float)half_angle_deg);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setIBLSunExclusion: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

// Without occlusion the constant fill is used and samples and radius are ignored; with it the
// radius may be infinite (every occluder counts) but not NaN, zero or negative.
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setAmbientNative(
    JNIEnv* env, jobject obj, jboolean occlusion, jint samples, jfloat radius) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return;
        if (!occlusion) {
            wrapper->setAmbient(0, radius);
        } else if (jni_checks::requireRange<jint>(env, samples, 1, jni_checks::kMaxAmbientSamples,
                                                  "ambient samples") &&
                   jni_checks::requireRange<jfloat>(env, radius, jni_checks::kMinAmbientRadius,
                                                    std::numeric_limits<jfloat>::infinity(),
                                                    "ambient occlusion radius")) {
            wrapper->setAmbient((int)samples, (float)radius);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setAmbient: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setAccumulationFramesNative(
    JNIEnv* env, jobject obj, jint n) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr &&
            jni_checks::requireRange<jint>(env, n, 1, jni_checks::kMaxAccumulationFrames,
                                           "accumulation frames"))
            wrapper->setAccumulationFrames((int)n);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setAccumulationFrames: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setDenoisingEnabledNative(
    JNIEnv* env, jobject obj, jboolean enabled) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr)
            wrapper->setDenoisingEnabled(enabled == JNI_TRUE);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setDenoisingEnabledNative: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT jboolean JNICALL Java_io_github_lene_optix_OptiXRenderer_isDenoisingEnabledNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        const OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr)
            return wrapper->isDenoisingEnabled() ? JNI_TRUE : JNI_FALSE;
        return JNI_FALSE;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in isDenoisingEnabledNative: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return JNI_FALSE;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(JNI_FALSE)
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setProceduralTextureNative(
    JNIEnv* env, jobject obj, jint instanceId, jint proceduralType, jfloat proceduralScale) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setProceduralTexture((int)instanceId, (int)proceduralType, (float)proceduralScale);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setProceduralTexture: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setObjectFrameNative(
    JNIEnv* env, jobject obj, jint instanceId, jfloatArray worldToLocal) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr || worldToLocal == nullptr || env->GetArrayLength(worldToLocal) != 12) return;
        float frame[12];
        env->GetFloatArrayRegion(worldToLocal, 0, 12, frame);
        wrapper->setObjectFrame((int)instanceId, frame);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setObjectFrame: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setMapTexturesNative(
    JNIEnv* env, jobject obj, jint instanceId, jint normalTextureIndex, jint roughnessTextureIndex,
    jint metallicTextureIndex, jint aoTextureIndex, jint heightTextureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setMapTextures((int)instanceId, (int)normalTextureIndex, (int)roughnessTextureIndex,
                (int)metallicTextureIndex, (int)aoTextureIndex, (int)heightTextureIndex);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setMapTextures: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setImageTextureNative(
    JNIEnv* env, jobject obj, jint instanceId, jint imageTextureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setImageTexture((int)instanceId, (int)imageTextureIndex);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setImageTexture: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setAntialiasing(
    JNIEnv* env, jobject obj, jboolean enabled, jint maxDepth, jfloat threshold) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr &&
            (enabled != JNI_TRUE ||
             (jni_checks::requireRange<jint>(env, maxDepth, 1,
                  RayTracingConstants::AA_MAX_DEPTH_LIMIT, "AA max depth") &&
              jni_checks::requireRange<jfloat>(env, threshold, 0.0f, 1.0f, "AA threshold")))) {
            wrapper->setAntialiasing(enabled == JNI_TRUE, maxDepth, threshold);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setAntialiasing: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setMaxRayDepth(
    JNIEnv* env, jobject obj, jint depth) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr &&
            jni_checks::requireRange<jint>(env, depth, 1, static_cast<jint>(MAX_TRACE_DEPTH),
                                           "max ray depth")) {
            wrapper->setMaxRayDepth(depth);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setMaxRayDepth: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setMinRayWeight(
    JNIEnv* env, jobject obj, jfloat weight) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr &&
            jni_checks::requireRange<jfloat>(env, weight, 0.0f, 1.0f, "min ray weight")) {
            wrapper->setMinRayWeight(weight);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setMinRayWeight: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setCaustics(
    JNIEnv* env, jobject obj, jboolean enabled, jint photonsPerIter, jint iterations,
    jfloat initialRadius, jfloat alpha) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr &&
            (enabled != JNI_TRUE ||
             (jni_checks::requireRange<jint>(env, photonsPerIter, 1,
                  jni_checks::kMaxPhotonsPerIteration, "photons per iteration") &&
              jni_checks::requireRange<jint>(env, iterations, 1,
                  jni_checks::kMaxCausticsIterations, "caustics iterations")))) {
            wrapper->setCaustics(enabled == JNI_TRUE, photonsPerIter, iterations, initialRadius, alpha);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setCaustics: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setCausticsIntensityNative(
    JNIEnv* env, jobject obj, jfloat intensity) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        // (0, max]: an intensity of 0 is "caustics off", which setCaustics says. The lower end is
        // the smallest normal float, as in Scala; its own message, as requireRange would print
        // the bound as 0.000000.
        if (wrapper != nullptr) {
            if (intensity >= std::numeric_limits<float>::min() &&
                intensity <= jni_checks::kMaxCausticsIntensity) {  // false for NaN as well
                wrapper->setCausticsIntensity(intensity);
            } else {
                // %g, not std::to_string: a subnormal would print as 0.000000.
                char got[32];
                std::snprintf(got, sizeof(got), "%g", static_cast<double>(intensity));
                jni_checks::throwIllegalArgument(env, "caustics intensity must be in (0, " +
                    std::to_string(static_cast<int>(jni_checks::kMaxCausticsIntensity)) +
                    "], got " + got);
            }
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setCausticsIntensity: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_clearPlanesNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->clearPlanes();
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in clearPlanes: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_addPlaneNative(
    JNIEnv* env, jobject obj, jint axis, jboolean positive, jfloat value) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr && jni_checks::requireRange<jint>(env, axis, 0, 2, "plane axis")) {
            wrapper->addPlane(axis, positive == JNI_TRUE, value);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addPlane: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_addPlaneSolidColorNative(
    JNIEnv* env, jobject obj, jint axis, jboolean positive, jfloat value,
    jfloat r, jfloat g, jfloat b) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr && jni_checks::requireRange<jint>(env, axis, 0, 2, "plane axis")) {
            wrapper->addPlaneSolidColor(axis, positive == JNI_TRUE, value, r, g, b);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addPlaneSolidColor: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_addPlaneCheckerColorsNative(
    JNIEnv* env, jobject obj, jint axis, jboolean positive, jfloat value,
    jfloat r1, jfloat g1, jfloat b1, jfloat r2, jfloat g2, jfloat b2) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr && jni_checks::requireRange<jint>(env, axis, 0, 2, "plane axis")) {
            wrapper->addPlaneCheckerColors(axis, positive == JNI_TRUE, value, r1, g1, b1, r2, g2, b2);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addPlaneCheckerColors: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_addPlaneSolidColorWithMaterialNative(
    JNIEnv* env, jobject obj, jint axis, jboolean positive, jfloat value,
    jfloat r, jfloat g, jfloat b,
    jfloat roughness, jfloat metallic, jfloat specular, jfloat emission,
    jint textureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr && jni_checks::requireRange<jint>(env, axis, 0, 2, "plane axis")) {
            wrapper->addPlaneSolidColorWithMaterial(
                axis, positive == JNI_TRUE, value, r, g, b,
                roughness, metallic, specular, emission, textureIndex);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addPlaneSolidColorWithMaterial: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_addPlaneCheckerColorsWithMaterialNative(
    JNIEnv* env, jobject obj, jint axis, jboolean positive, jfloat value,
    jfloat r1, jfloat g1, jfloat b1, jfloat r2, jfloat g2, jfloat b2,
    jfloat roughness, jfloat metallic, jfloat specular, jfloat emission,
    jint textureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr && jni_checks::requireRange<jint>(env, axis, 0, 2, "plane axis")) {
            wrapper->addPlaneCheckerColorsWithMaterial(
                axis, positive == JNI_TRUE, value,
                r1, g1, b1, r2, g2, b2,
                roughness, metallic, specular, emission, textureIndex);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addPlaneCheckerColorsWithMaterial: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

/**
 * Add triangle mesh geometry data (appends; returns the new mesh's index).
 * @param vertices Interleaved float array: [px, py, pz, nx, ny, nz, u, v, ...] (stride floats/vertex)
 * @param numVertices Number of vertices
 * @param indices Triangle indices array (3 per triangle, as unsigned ints)
 * @param numTriangles Number of triangles
 * @param vertexStride Floats per vertex (6 for pos+normal, 8 for pos+normal+uv, 9 for
 *        pos+normal+uv+alpha, 12 for pos+normal+uv+rgba)
 * @return the new mesh's index (>= 0), or -1 on native failure
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_setTriangleMeshNative(
    JNIEnv* env, jobject obj,
    jfloatArray vertices, jint numVertices,
    jintArray indices, jint numTriangles, jint vertexStride) {
    jfloat* vertexArr = nullptr;
    jint* indexArr = nullptr;
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        // Validate input parameters
        if (numVertices <= 0 || numTriangles <= 0) {
            throwException(env, "java/lang/IllegalArgumentException", "numVertices and numTriangles must be positive");
            return -1;
        }

        // Null, length and size checks in 64 bits (optix-jni#68, #69).
        if (!jni_checks::requireVertexStride(env, vertexStride) ||
            !jni_checks::requireLength(env, vertices, "vertices", {numVertices, vertexStride},
                                       "numVertices * vertexStride") ||
            !jni_checks::requireLength(env, indices, "indices", {numTriangles, 3},
                                       "numTriangles * 3")) {
            return -1;
        }

        // Get arrays from JNI (declared before try for catch-block release)
        vertexArr = env->GetFloatArrayElements(vertices, nullptr);
        indexArr = env->GetIntArrayElements(indices, nullptr);

        if (vertexArr == nullptr || indexArr == nullptr) {
            if (vertexArr != nullptr) env->ReleaseFloatArrayElements(vertices, vertexArr, JNI_ABORT);
            if (indexArr != nullptr) env->ReleaseIntArrayElements(indices, indexArr, JNI_ABORT);
            throwException(env, OPTIX_EXCEPTION_CLASS, "Failed to get array elements");
            return -1;
        }

        // Every index names a vertex (optix-jni#70).
        if (!jni_checks::requireIndicesBelow(env, indexArr, static_cast<int64_t>(numTriangles) * 3,
                                             numVertices, "indices")) {
            env->ReleaseFloatArrayElements(vertices, vertexArr, JNI_ABORT);
            env->ReleaseIntArrayElements(indices, indexArr, JNI_ABORT);
            return -1;
        }

        // Convert jint indices to unsigned int (OptiX uses 32-bit unsigned indices)
        // Note: Java has no unsigned int, so we need to interpret jint as unsigned
        auto mesh_index = static_cast<jint>(wrapper->setTriangleMesh(
            vertexArr,
            static_cast<unsigned int>(numVertices),
            reinterpret_cast<const unsigned int*>(indexArr),
            static_cast<unsigned int>(numTriangles),
            static_cast<unsigned int>(vertexStride)
        ));

        env->ReleaseFloatArrayElements(vertices, vertexArr, JNI_ABORT);
        env->ReleaseIntArrayElements(indices, indexArr, JNI_ABORT);
        vertexArr = nullptr;
        indexArr = nullptr;

        return mesh_index;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setTriangleMesh: " << e.what() << std::endl;
        if (vertexArr != nullptr) env->ReleaseFloatArrayElements(vertices, vertexArr, JNI_ABORT);
        if (indexArr != nullptr) env->ReleaseIntArrayElements(indices, indexArr, JNI_ABORT);
        throwOptiXFailure(env, e);
        return -1;
    } catch (...) {  // CR-4: same array cleanup for a non-std::exception native throw
        if (vertexArr != nullptr) env->ReleaseFloatArrayElements(vertices, vertexArr, JNI_ABORT);
        if (indexArr != nullptr) env->ReleaseIntArrayElements(indices, indexArr, JNI_ABORT);
        throwException(env, OPTIX_EXCEPTION_CLASS,
            (std::string("Unknown native error in ") + __func__).c_str());
        return -1;
    }
}

/**
 * Upload a 4D quad mesh and project it to 3D on the GPU (Sprint 18.3 Cut A).
 * @param quads4d Float array of length 16*numQuads (4 corners * (x,y,z,w))
 * @param numQuads Number of quads
 * @param uvs Optional float array of length 8*numQuads (4 corners * (u,v)),
 *            or null for default unit-square UVs
 * @param eyeW Distance from eye to projection hyperplane in 4D
 * @param screenW Distance from origin to projection hyperplane in 4D
 * @param rotXW 4D rotation in XW plane (degrees)
 * @param rotYW 4D rotation in YW plane (degrees)
 * @param rotZW 4D rotation in ZW plane (degrees)
 * @param centerX 3D translation X applied after projection
 * @param centerY 3D translation Y applied after projection
 * @param centerZ 3D translation Z applied after projection
 * @return mesh index (slot in triangle_meshes[]), -1 on error, -2 when the projected vertices
 *         couldn't be read back (nothing registered)
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_setProjectedMeshNative(
    JNIEnv* env, jobject obj,
    jfloatArray facesData, jint numFaces, jint vertsPerFace,
    jfloatArray uvs,
    jfloat eyeW, jfloat screenW,
    jfloat rotXW, jfloat rotYW, jfloat rotZW,
    jfloat centerX, jfloat centerY, jfloat centerZ) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        if (numFaces <= 0) {
            throwException(env, "java/lang/IllegalArgumentException", "numFaces must be positive");
            return -1;
        }
        if (vertsPerFace < 3) {
            throwException(env, "java/lang/IllegalArgumentException", "vertsPerFace must be >= 3");
            return -1;
        }

        // In 64 bits (optix-jni#68); uvs may be null (default UVs), facesData may not (#69).
        if (!jni_checks::requireLength(env, facesData, "facesData", {numFaces, vertsPerFace, 4},
                                       "numFaces * vertsPerFace * 4")) {
            return -1;
        }

        jfloat* uvsArr = nullptr;
        if (uvs != nullptr) {
            if (!jni_checks::requireLength(env, uvs, "uvs", {numFaces, vertsPerFace, 2},
                                           "numFaces * vertsPerFace * 2")) {
                return -1;
            }
            uvsArr = env->GetFloatArrayElements(uvs, nullptr);
        }

        jfloat* quadsArr = env->GetFloatArrayElements(facesData, nullptr);
        if (quadsArr == nullptr) {
            if (uvsArr != nullptr) env->ReleaseFloatArrayElements(uvs, uvsArr, JNI_ABORT);
            throwException(env, OPTIX_EXCEPTION_CLASS, "Failed to get facesData array elements");
            return -1;
        }

        int meshIndex = wrapper->setProjectedMesh(
            quadsArr,
            static_cast<int>(numFaces),
            static_cast<int>(vertsPerFace),
            uvsArr,
            eyeW, screenW,
            rotXW, rotYW, rotZW,
            centerX, centerY, centerZ
        );

        // Read-only inputs: JNI_ABORT skips the needless copy-back.
        env->ReleaseFloatArrayElements(facesData, quadsArr, JNI_ABORT);
        if (uvsArr != nullptr) env->ReleaseFloatArrayElements(uvs, uvsArr, JNI_ABORT);

        return meshIndex;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setProjectedMesh: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

// Test hook (#41): the next setProjectedMesh behaves as if its readback failed.
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_failNextProjectionReadbackNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) wrapper->failNextProjectionReadbackForTest();
    }
    JNI_CATCH_UNKNOWN_THROW
}

// Test hook (optix-jni#63): the caustics photon targets, (x, y, z, radius) per target.
JNIEXPORT jfloatArray JNICALL Java_io_github_lene_optix_OptiXRenderer_causticTargetsNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return nullptr;
        const std::vector<float> targets = wrapper->causticTargetsForTest();
        jfloatArray result = env->NewFloatArray(static_cast<jsize>(targets.size()));
        if (result == nullptr) return nullptr;
        env->SetFloatArrayRegion(result, 0, static_cast<jsize>(targets.size()), targets.data());
        return result;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in causticTargets: " << e.what() << std::endl;
        return nullptr;
    }
    JNI_CATCH_UNKNOWN_LOG_RET(nullptr)
}

// Test hook: the n-th device allocation from now on fails. Process-wide, like the counter.
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_failNextDeviceAllocationsNative(
    JNIEnv* env, jobject, jint n) {
    try {
        AllocationFaults::failNext(static_cast<int>(n));
    }
    JNI_CATCH_UNKNOWN_THROW
}

// Test hooks for the CUDA context-lost latch (optix-jni#73). Process-wide, like the latch.
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_simulateContextLostNative(
    JNIEnv* env, jobject, jstring reason) {
    try {
        if (!jni_checks::requireNonNull(env, reason, "reason")) return;
        const char* text = env->GetStringUTFChars(reason, nullptr);
        if (text == nullptr) return;
        OptiXWrapper::simulateContextLostForTest(text);
        env->ReleaseStringUTFChars(reason, text);
    }
    JNI_CATCH_UNKNOWN_THROW
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_clearContextLostNative(
    JNIEnv* env, jobject) {
    try {
        OptiXWrapper::clearContextLostForTest();
    }
    JNI_CATCH_UNKNOWN_THROW
}

/**
 * Sprint 18.3 Cut F: refresh 4D rotation/projection for an existing mesh
 * uploaded via setTriangleMesh4DQuads. Returns 0 on success or a negative
 * error code from OptiXWrapper::updateMesh4DProjection.
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_updateMesh4DProjectionNative(
    JNIEnv* env, jobject obj,
    jint meshIndex,
    jfloat eyeW, jfloat screenW,
    jfloat rotXW, jfloat rotYW, jfloat rotZW,
    jfloat centerX, jfloat centerY, jfloat centerZ) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }
        return wrapper->updateMesh4DProjection(
            static_cast<int>(meshIndex),
            eyeW, screenW,
            rotXW, rotYW, rotZW,
            centerX, centerY, centerZ
        );
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in updateMesh4DProjection: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * In-place CPU mesh update for the interactive 4D-rotation fast path.
 * Returns 0 on success, -1 on error.
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_updateCpuTriangleMeshNative(
    JNIEnv* env, jobject obj,
    jint meshIndex,
    jfloatArray vertices, jint numVertices,
    jintArray indices, jint numTriangles,
    jint vertexStride) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }
        // It had no checks at all: a short array was read past its end on the host
        // (optix-jni#69), an out-of-range index past the vertex buffer on the GPU (#70).
        if (numVertices <= 0 || numTriangles <= 0) {
            throwException(env, "java/lang/IllegalArgumentException",
                "numVertices and numTriangles must be positive");
            return -1;
        }
        if (!jni_checks::requireVertexStride(env, vertexStride) ||
            !jni_checks::requireLength(env, vertices, "vertices", {numVertices, vertexStride},
                                       "numVertices * vertexStride") ||
            !jni_checks::requireLength(env, indices, "indices", {numTriangles, 3},
                                       "numTriangles * 3")) {
            return -1;
        }
        jfloat* verts = env->GetFloatArrayElements(vertices, nullptr);
        jint*   idxs  = env->GetIntArrayElements(indices, nullptr);
        if (verts == nullptr || idxs == nullptr) {
            if (verts != nullptr) env->ReleaseFloatArrayElements(vertices, verts, JNI_ABORT);
            if (idxs != nullptr) env->ReleaseIntArrayElements(indices, idxs, JNI_ABORT);
            throwException(env, OPTIX_EXCEPTION_CLASS, "Failed to get array elements");
            return -1;
        }
        if (!jni_checks::requireIndicesBelow(env, idxs, static_cast<int64_t>(numTriangles) * 3,
                                             numVertices, "indices")) {
            env->ReleaseFloatArrayElements(vertices, verts, JNI_ABORT);
            env->ReleaseIntArrayElements(indices, idxs, JNI_ABORT);
            return -1;
        }
        int rc;
        try {
            rc = wrapper->updateCpuTriangleMesh(
                static_cast<int>(meshIndex),
                reinterpret_cast<const float*>(verts),
                static_cast<unsigned int>(numVertices),
                reinterpret_cast<const unsigned int*>(idxs),
                static_cast<unsigned int>(numTriangles),
                static_cast<unsigned int>(vertexStride)
            );
        } catch (...) {
            // The update can fail (an allocation, a GAS build): release the pinned arrays first.
            env->ReleaseFloatArrayElements(vertices, verts, JNI_ABORT);
            env->ReleaseIntArrayElements(indices, idxs, JNI_ABORT);
            throw;
        }
        env->ReleaseFloatArrayElements(vertices, verts, JNI_ABORT);
        env->ReleaseIntArrayElements(indices, idxs, JNI_ABORT);
        return static_cast<jint>(rc);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in updateCpuTriangleMesh: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Attribute-only update of a CPU mesh: copies the vertices of the range [firstVertex,
 * firstVertex + vertexCount) into the slot's existing vertex buffer. `vertices` holds exactly that
 * range. It is copied out of the Java array into a host buffer before the upload, so that no
 * critical section holds the garbage collector (or a concurrent render's JNI calls) while the
 * device copy runs; the copy of the caps of a level 4 sponge, 2.6 MB, takes 0.3 ms.
 * Returns 0 on success, -1 for an invalid slot, -2 if the stride differs or the range does not
 * lie in the mesh.
 */
JNIEXPORT jint JNICALL
Java_io_github_lene_optix_OptiXRenderer_updateCpuTriangleMeshAttributesNative(
    JNIEnv* env, jobject obj,
    jint meshIndex,
    jfloatArray vertices, jint firstVertex, jint vertexCount,
    jint vertexStride) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }
        if (firstVertex < 0 || vertexCount <= 0) {
            throwException(env, "java/lang/IllegalArgumentException",
                "firstVertex must not be negative and vertexCount must be positive");
            return -1;
        }
        if (!jni_checks::requireVertexStride(env, vertexStride) ||
            !jni_checks::requireLength(env, vertices, "vertices", {vertexCount, vertexStride},
                                       "vertexCount * vertexStride")) {
            return -1;
        }
        std::vector<float> range(static_cast<size_t>(vertexCount) * vertexStride);
        env->GetFloatArrayRegion(vertices, 0, static_cast<jsize>(range.size()), range.data());
        if (env->ExceptionCheck()) {
            return -1;
        }
        const int rc = wrapper->updateCpuTriangleMeshAttributes(
            static_cast<int>(meshIndex),
            range.data(),
            static_cast<unsigned int>(firstVertex),
            static_cast<unsigned int>(vertexCount),
            static_cast<unsigned int>(vertexStride)
        );
        return static_cast<jint>(rc);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in updateCpuTriangleMeshAttributes: "
                         << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * In-place update of existing cylinder instances (edge-rendered 4D rotation fast path).
 * ids: n instance ids; p0s/p1s: 3n floats; radii: n floats.
 * Returns 0 on success, -1 on invalid input (incl. mismatched array lengths).
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_updateCylinderInstancesNative(
    JNIEnv* env, jobject obj,
    jintArray ids, jfloatArray p0s, jfloatArray p1s, jfloatArray radii) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr || ids == nullptr || p0s == nullptr || p1s == nullptr
            || radii == nullptr) {
            return -1;
        }
        const jsize n = env->GetArrayLength(ids);
        if (env->GetArrayLength(p0s) != 3 * n || env->GetArrayLength(p1s) != 3 * n
            || env->GetArrayLength(radii) != n) {
            return -1;
        }
        std::vector<jint> id_buf(static_cast<size_t>(n));
        std::vector<jfloat> p0_buf(static_cast<size_t>(3 * n));
        std::vector<jfloat> p1_buf(static_cast<size_t>(3 * n));
        std::vector<jfloat> r_buf(static_cast<size_t>(n));
        env->GetIntArrayRegion(ids, 0, n, id_buf.data());
        env->GetFloatArrayRegion(p0s, 0, 3 * n, p0_buf.data());
        env->GetFloatArrayRegion(p1s, 0, 3 * n, p1_buf.data());
        env->GetFloatArrayRegion(radii, 0, n, r_buf.data());
        return static_cast<jint>(wrapper->updateCylinderInstances(
            reinterpret_cast<const int*>(id_buf.data()),
            p0_buf.data(), p1_buf.data(), r_buf.data(),
            static_cast<int>(n)
        ));
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in updateCylinderInstances: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Set triangle mesh material color.
 */
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setTriangleMeshColorNative(
    JNIEnv* env, jobject obj, jfloat r, jfloat g, jfloat b, jfloat a) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setTriangleMeshColor(r, g, b, a);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setTriangleMeshColor: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

/**
 * Set triangle mesh index of refraction.
 */
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setTriangleMeshIOR(
    JNIEnv* env, jobject obj, jfloat ior) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setTriangleMeshIOR(ior);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setTriangleMeshIOR: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

/**
 * Clear triangle mesh (removes mesh data, falls back to sphere rendering).
 */
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_clearTriangleMesh(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->clearTriangleMesh();
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in clearTriangleMesh: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

/**
 * Check if triangle mesh is set.
 */
JNIEXPORT jboolean JNICALL Java_io_github_lene_optix_OptiXRenderer_hasTriangleMesh(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        const OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            return wrapper->hasTriangleMesh() ? JNI_TRUE : JNI_FALSE;
        }
        return JNI_FALSE;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in hasTriangleMesh: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return JNI_FALSE;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(JNI_FALSE)
}

// The RenderResult (image + ray stats) for a finished render; nullptr with a pending Java
// exception if construction failed. frameMs is set by the Scala wrapper, which times the call.
static jobject makeRenderResult(JNIEnv* env, jbyteArray imageArray, const RayStats& stats,
                                const char* caller) {
    jclass resultClass = env->FindClass("io/github/lene/optix/RenderResult");
    if (resultClass == nullptr) {
        OPTIX_LOG(ERROR) << "[JNI] " << caller << ": failed to find RenderResult class" << std::endl;
        return nullptr;
    }
    jmethodID constructor = env->GetMethodID(resultClass, "<init>", "([BJJJJJJJJIIF)V");
    if (constructor == nullptr) {
        OPTIX_LOG(ERROR) << "[JNI] " << caller << ": failed to find RenderResult constructor" << std::endl;
        return nullptr;
    }
    jobject result = env->NewObject(resultClass, constructor,
        imageArray,
        static_cast<jlong>(stats.total_rays),
        static_cast<jlong>(stats.primary_rays),
        static_cast<jlong>(stats.reflected_rays),
        static_cast<jlong>(stats.refracted_rays),
        static_cast<jlong>(stats.shadow_rays),
        static_cast<jlong>(stats.aa_rays),
        static_cast<jlong>(stats.aa_stack_overflows),
        static_cast<jlong>(stats.spectral_rays),
        static_cast<jint>(stats.max_depth_reached),
        static_cast<jint>(stats.min_depth_reached),
        static_cast<jfloat>(0.0f));
    if (env->ExceptionCheck()) {
        // Let the constructor failure propagate to Scala; do not clear it into a silent null.
        OPTIX_LOG(ERROR) << "[JNI] " << caller << ": RenderResult constructor threw" << std::endl;
        return nullptr;
    }
    return result;
}

JNIEXPORT jobject JNICALL Java_io_github_lene_optix_OptiXRenderer_renderWithStats(
    JNIEnv* env, jobject obj, jint width, jint height) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            // A disposed / not-yet-initialized renderer is a "not ready" signal, not a GPU
            // render failure — return null so the Scala side maps it to None. (1.6 stops
            // swallowing genuine render *failures*, below; it deliberately does not turn a
            // not-ready renderer into an exception, which callers/tests treat as graceful.)
            return nullptr;
        }

        // RGBA bytes in 64 bits, bounded (optix-jni#68): exactly 2^30 pixels wrapped to 0, the
        // image buffer was freed and the launch wrote through a null device pointer.
        const int64_t size = jni_checks::rgbaBytes(env, width, height);
        if (size < 0) {
            return nullptr;
        }
        jbyteArray imageArray = env->NewByteArray(static_cast<jsize>(size));
        if (imageArray == nullptr) {
            OPTIX_LOG(ERROR) << "[JNI] Failed to allocate byte array for render output" << std::endl;
            return nullptr;
        }

        jbyte* buffer = env->GetByteArrayElements(imageArray, nullptr);
        if (buffer == nullptr) {
            OPTIX_LOG(ERROR) << "[JNI] Failed to get byte array elements" << std::endl;
            return nullptr;
        }

        // Get stats from render; release buffer even if render throws.
        // Zero-init so a failure path can never ship uninitialized stats to Scala.
        RayStats stats{};
        try {
            wrapper->render(width, height, reinterpret_cast<unsigned char*>(buffer), &stats);
        } catch (...) {
            env->ReleaseByteArrayElements(imageArray, buffer, JNI_ABORT);
            throw;
        }
        env->ReleaseByteArrayElements(imageArray, buffer, 0);

        return makeRenderResult(env, imageArray, stats, "renderWithStats");
    } catch (const std::exception& e) {
        // Propagate as a Java exception instead of swallowing to a silent null — the swallow
        // here is what made the render-path failures (July MultiObjectCaustics crashes)
        // undiagnosable from the JVM side.
        throwOptiXFailure(env, e);
        return nullptr;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(nullptr)
}

// optix-jni#85: one frame mixed from several renders that differ in instance visibility, in a
// single call -- menger's fractional levels made one JNI call, one byte array and one JVM mix per
// pass. `visible` is passes x instances, row-major.
JNIEXPORT jobject JNICALL Java_io_github_lene_optix_OptiXRenderer_renderMixNative(
    JNIEnv* env, jobject obj, jint width, jint height,
    jintArray instanceIds, jbooleanArray visible, jdoubleArray weights) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return nullptr;
        const int64_t size = jni_checks::rgbaBytes(env, width, height);
        if (size < 0) return nullptr;
        if (!jni_checks::requireNonNull(env, instanceIds, "instanceIds") ||
            !jni_checks::requireNonNull(env, weights, "weights")) {
            return nullptr;
        }
        const jsize numInstances = env->GetArrayLength(instanceIds);
        const jsize numPasses = env->GetArrayLength(weights);
        if (!jni_checks::requireRange<jint>(env, numPasses, 1, jni_checks::kMaxMixPasses,
                                            "mix passes") ||
            !jni_checks::requireLength(env, visible, "visible", {numPasses, numInstances},
                                       "passes * instances")) {
            return nullptr;
        }
        std::vector<jint> ids(static_cast<size_t>(numInstances));
        std::vector<jboolean> vis(static_cast<size_t>(numPasses) * numInstances);
        std::vector<jdouble> w(static_cast<size_t>(numPasses));
        env->GetIntArrayRegion(instanceIds, 0, numInstances, ids.data());
        env->GetBooleanArrayRegion(visible, 0, static_cast<jsize>(vis.size()), vis.data());
        env->GetDoubleArrayRegion(weights, 0, numPasses, w.data());
        std::unique_ptr<bool[]> shown(new bool[vis.size()]);
        for (size_t i = 0; i < vis.size(); ++i) shown[i] = vis[i] == JNI_TRUE;

        jbyteArray imageArray = env->NewByteArray(static_cast<jsize>(size));
        if (imageArray == nullptr) return nullptr;
        std::vector<unsigned char> image(static_cast<size_t>(size));
        RayStats stats{};
        if (!wrapper->renderMix(width, height, ids.data(), numInstances, shown.get(), w.data(),
                                numPasses, image.data(), &stats)) {
            jni_checks::throwIllegalArgument(env, "renderMix: unknown instance id");
            return nullptr;
        }
        env->SetByteArrayRegion(imageArray, 0, static_cast<jsize>(size),
                                reinterpret_cast<const jbyte*>(image.data()));
        return makeRenderResult(env, imageArray, stats, "renderMix");
    } catch (const std::exception& e) {
        throwOptiXFailure(env, e);
        return nullptr;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(nullptr)
}

/**
 * Get caustics statistics for PPM validation (C1-C8 test ladder).
 * Returns a CausticsStats object with all tracked metrics.
 */
JNIEXPORT jobject JNICALL Java_io_github_lene_optix_OptiXRenderer_getCausticsStatsNative(JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return nullptr;
        }

        // Get caustics stats from wrapper
        CausticsStats stats;
        if (!wrapper->getCausticsStats(&stats)) {
            return nullptr;  // Caustics not enabled or no stats available
        }

        // Find CausticsStats Scala class. It is a top-level `case class CausticsStats`
        // in package io.github.lene.optix, so the JNI binary name has no nesting — using
        // the nested name OptiXRenderer$CausticsStats made getCausticsStats throw
        // NoClassDefFoundError and aborted the caustics stats suite (Sprint 33 fix).
        jclass statsClass = env->FindClass("io/github/lene/optix/CausticsStats");
        if (statsClass == nullptr) {
            OPTIX_LOG(ERROR) << "[JNI] Failed to find CausticsStats class" << std::endl;
            return nullptr;
        }

        // Constructor signature: (JJJJJJJJDDDDFFFFFFFFF)V
        // 8 longs + 4 doubles + 9 floats
        jmethodID constructor = env->GetMethodID(statsClass, "<init>",
            "(JJJJJJJJDDDDFFFFFFFFF)V");
        if (constructor == nullptr) {
            OPTIX_LOG(ERROR) << "[JNI] Failed to find CausticsStats constructor" << std::endl;
            return nullptr;
        }

        jobject result = env->NewObject(statsClass, constructor,
            // C1: Emission
            static_cast<jlong>(stats.photons_emitted),
            static_cast<jlong>(stats.photons_toward_sphere),
            // C2: Sphere hits
            static_cast<jlong>(stats.sphere_hits),
            static_cast<jlong>(stats.sphere_misses),
            // C3: Refraction
            static_cast<jlong>(stats.refraction_events),
            static_cast<jlong>(stats.tir_events),
            // C4: Deposition
            static_cast<jlong>(stats.photons_deposited),
            static_cast<jlong>(stats.hit_points_with_flux),
            // C5: Energy
            static_cast<jdouble>(stats.total_flux_emitted),
            static_cast<jdouble>(stats.total_flux_deposited),
            static_cast<jdouble>(stats.total_flux_absorbed),
            static_cast<jdouble>(stats.total_flux_reflected),
            // C6: Convergence
            static_cast<jfloat>(stats.avg_radius),
            static_cast<jfloat>(stats.min_radius),
            static_cast<jfloat>(stats.max_radius),
            static_cast<jfloat>(stats.flux_variance),
            // C7: Brightness
            static_cast<jfloat>(stats.max_caustic_brightness),
            static_cast<jfloat>(stats.avg_floor_brightness),
            // Timing
            static_cast<jfloat>(stats.hit_point_generation_ms),
            static_cast<jfloat>(stats.photon_tracing_ms),
            static_cast<jfloat>(stats.radiance_computation_ms)
        );

        return result;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in getCausticsStats: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return nullptr;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(nullptr)
}

/**
 * Get how the caustics hit-point buffer was used by the last caustics render.
 * Returns a HitPointStats(collected, dropped) object, or null when caustics are not enabled.
 */
JNIEXPORT jobject JNICALL Java_io_github_lene_optix_OptiXRenderer_getHitPointStatsNative(JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return nullptr;
        }

        CausticsStats stats;
        if (!wrapper->getCausticsStats(&stats)) {
            return nullptr;  // Caustics not enabled or no stats available
        }

        jclass statsClass = env->FindClass("io/github/lene/optix/HitPointStats");
        if (statsClass == nullptr) {
            OPTIX_LOG(ERROR) << "[JNI] Failed to find HitPointStats class" << std::endl;
            return nullptr;
        }
        jmethodID constructor = env->GetMethodID(statsClass, "<init>", "(JJ)V");
        if (constructor == nullptr) {
            OPTIX_LOG(ERROR) << "[JNI] Failed to find HitPointStats constructor" << std::endl;
            return nullptr;
        }
        return env->NewObject(statsClass, constructor,
            static_cast<jlong>(stats.hit_points_collected),
            static_cast<jlong>(stats.hit_points_dropped));
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in getHitPointStats: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return nullptr;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(nullptr)
}

JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_disposeNative(JNIEnv* env, jobject obj) {
    try {
        LifecycleExclusive lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = getWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->dispose();
            delete wrapper;
            setWrapper(env, obj, nullptr); // Clear the handle
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in dispose: " << e.what() << std::endl;
    }
    JNI_CATCH_UNKNOWN_LOG
}

//==============================================================================
// Instance Acceleration Structure (IAS) API - Multi-object scene support
//==============================================================================

/**
 * Add a sphere instance to the scene with transform and material.
 * Transform is 4x3 row-major matrix: [m00 m01 m02 m03; m10 m11 m12 m13; m20 m21 m22 m23]
 * where m03, m13, m23 are translation components.
 * Returns instance ID (>= 0) on success, -1 on failure.
 */
// Unpack the canonical material float[] (see MaterialPayload.h) the JVM packs for every
// add*Instance / setInstanceMaterial entry. Throws IllegalArgumentException and returns false
// on a null or wrong-length array — the single point where the JNI material layout is decoded,
// replacing ~12 positional jfloats per entry (Sprint 35 Task 3.1 / F2).
static bool readMaterialPayload(JNIEnv* env, jfloatArray material, MaterialPayload& out) {
    if (material == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
            "material array must not be null");
        return false;
    }
    jsize n = env->GetArrayLength(material);
    if (n != MATERIAL_PAYLOAD_FLOAT_COUNT) {
        std::string msg = "material array must have " +
            std::to_string(MATERIAL_PAYLOAD_FLOAT_COUNT) + " elements, got " + std::to_string(n);
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), msg.c_str());
        return false;
    }
    jfloat* m = env->GetFloatArrayElements(material, nullptr);
    if (m == nullptr) {
        env->ThrowNew(env->FindClass(OPTIX_EXCEPTION_CLASS),
            "Failed to get material array elements");
        return false;
    }
    out = MaterialPayload{
        m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11]
    };
    env->ReleaseFloatArrayElements(material, m, JNI_ABORT);
    return true;
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addSphereInstanceNative(
    JNIEnv* env, jobject obj,
    jfloatArray transform, jfloatArray material) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        // Null-checked first: GetArrayLength(null) aborts the JVM (optix-jni#69).
        if (!jni_checks::requireLength(env, transform, "transform", {12}, "12 (a 4x3 matrix)")) {
            return -1;
        }

        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        jfloat* transformArr = env->GetFloatArrayElements(transform, nullptr);
        if (transformArr == nullptr) {
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get transform array elements");
            return -1;
        }

        int instanceId = wrapper->addSphereInstance(
            transformArr, mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission,
            mat.film_thickness, mat.cauchy_a, mat.cauchy_b
        );

        env->ReleaseFloatArrayElements(transform, transformArr, 0);

        return instanceId;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addSphereInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

// Custom-geometry SPI (Task 1.1d): register an external primitive from PTX bytes.
// Pass null for shadowCh/shadowAh/photonCh entry names to reuse the primary group.
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_registerCustomGeometryNative(
    JNIEnv* env, jobject obj,
    jbyteArray ptxBytes, jstring isEntry, jstring chEntry,
    jstring shadowChEntry, jstring shadowAhEntry, jstring photonChEntry) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return -1;
        // The PTX and the two required entry names; the other three may be null (optix-jni#69).
        if (!jni_checks::requireNonNull(env, ptxBytes, "ptxBytes") ||
            !jni_checks::requireNonNull(env, isEntry, "isEntry") ||
            !jni_checks::requireNonNull(env, chEntry, "chEntry")) {
            return -1;
        }

        jsize ptxLen = env->GetArrayLength(ptxBytes);
        jbyte* ptxArr = env->GetByteArrayElements(ptxBytes, nullptr);
        if (ptxArr == nullptr) {
            env->ThrowNew(env->FindClass(OPTIX_EXCEPTION_CLASS), "Failed to get PTX bytes");
            return -1;
        }

        const char* is_c = env->GetStringUTFChars(isEntry, nullptr);
        const char* ch_c = env->GetStringUTFChars(chEntry, nullptr);
        const char* shadowCh_c = shadowChEntry ? env->GetStringUTFChars(shadowChEntry, nullptr) : nullptr;
        const char* shadowAh_c = shadowAhEntry ? env->GetStringUTFChars(shadowAhEntry, nullptr) : nullptr;
        const char* photonCh_c = photonChEntry ? env->GetStringUTFChars(photonChEntry, nullptr) : nullptr;

        int typeId = wrapper->registerCustomGeometry(
            reinterpret_cast<const char*>(ptxArr), static_cast<size_t>(ptxLen),
            is_c, ch_c, shadowCh_c, shadowAh_c, photonCh_c);

        if (photonCh_c) env->ReleaseStringUTFChars(photonChEntry, photonCh_c);
        if (shadowAh_c) env->ReleaseStringUTFChars(shadowAhEntry, shadowAh_c);
        if (shadowCh_c) env->ReleaseStringUTFChars(shadowChEntry, shadowCh_c);
        env->ReleaseStringUTFChars(chEntry, ch_c);
        env->ReleaseStringUTFChars(isEntry, is_c);
        env->ReleaseByteArrayElements(ptxBytes, ptxArr, JNI_ABORT);

        return typeId;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in registerCustomGeometry: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

// Custom-geometry SPI (Task 1.1d): add an IAS instance of a registered custom type.
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addCustomGeometryInstanceNative(
    JNIEnv* env, jobject obj,
    jint typeId, jfloatArray aabbMin, jfloatArray aabbMax, jfloatArray transform,
    jbyteArray customData) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return -1;
        // Null-checked lengths (optix-jni#69; GetArrayLength(null) aborts the JVM) and a typeId
        // that names a registered type (#70: one past the end pointed the SBT offset past the
        // hitgroup table).
        if (!jni_checks::requireLength(env, aabbMin, "aabbMin", {3}, "3") ||
            !jni_checks::requireLength(env, aabbMax, "aabbMax", {3}, "3") ||
            !jni_checks::requireLength(env, transform, "transform", {12}, "12 (a 4x3 matrix)")) {
            return -1;
        }
        if (!wrapper->isCustomGeometryType(typeId)) {
            jni_checks::throwIllegalArgument(env, "typeId " + std::to_string(typeId) +
                " is not a registered custom geometry type");
            return -1;
        }
        jfloat* minArr = env->GetFloatArrayElements(aabbMin, nullptr);
        jfloat* maxArr = env->GetFloatArrayElements(aabbMax, nullptr);
        jfloat* xformArr = env->GetFloatArrayElements(transform, nullptr);
        jbyte* dataArr = customData ? env->GetByteArrayElements(customData, nullptr) : nullptr;  // Task 1.1c
        jsize dataLen = customData ? env->GetArrayLength(customData) : 0;

        int instanceId = wrapper->addCustomGeometryInstance(
            typeId, minArr, maxArr, xformArr,
            reinterpret_cast<const void*>(dataArr), static_cast<int>(dataLen));

        if (dataArr) env->ReleaseByteArrayElements(customData, dataArr, JNI_ABORT);
        env->ReleaseFloatArrayElements(transform, xformArr, JNI_ABORT);
        env->ReleaseFloatArrayElements(aabbMax, maxArr, JNI_ABORT);
        env->ReleaseFloatArrayElements(aabbMin, minArr, JNI_ABORT);
        return instanceId;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addCustomGeometryInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_setInstanceMaterialNative(
    JNIEnv* env, jobject obj,
    jint instanceId, jfloatArray material) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return -1;
        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }
        return wrapper->setInstanceMaterial(
            instanceId, mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission,
            mat.film_thickness, mat.cauchy_a, mat.cauchy_b);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setInstanceMaterial: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_setInstanceTransformNative(
    JNIEnv* env, jobject obj,
    jint instanceId, jfloatArray transform) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return -1;
        if (transform == nullptr || env->GetArrayLength(transform) != 12) {
            env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                "Transform array must have 12 elements (4x3 matrix)");
            return -1;
        }
        float xform[12];
        env->GetFloatArrayRegion(transform, 0, 12, xform);
        return wrapper->setInstanceTransform(instanceId, xform);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setInstanceTransform: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_setInstanceVisibleNative(
    JNIEnv* env, jobject obj,
    jint instanceId, jboolean visible) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return -1;
        return wrapper->setInstanceVisible(instanceId, visible == JNI_TRUE);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setInstanceVisible: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_setInstanceCoverageNative(
    JNIEnv* env, jobject obj,
    jint instanceId, jfloat coverage) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return -1;
        return wrapper->setInstanceCoverage(instanceId, coverage);
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setInstanceCoverage: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_updateCustomGeometryInstanceDataNative(
    JNIEnv* env, jobject obj,
    jint instanceId, jbyteArray customData) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) return -1;
        if (customData == nullptr) {
            env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                "customData must not be null");
            return -1;
        }
        jbyte* dataArr = env->GetByteArrayElements(customData, nullptr);
        jsize dataLen = env->GetArrayLength(customData);
        int rc = wrapper->updateCustomGeometryInstanceData(
            instanceId, reinterpret_cast<const void*>(dataArr), static_cast<int>(dataLen));
        env->ReleaseByteArrayElements(customData, dataArr, JNI_ABORT);
        return rc;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in updateCustomGeometryInstanceData: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Add a triangle mesh instance to the scene with transform and material.
 * The mesh must be set first with setTriangleMesh().
 * @param textureIndex Index of texture to use (-1 for no texture)
 * Returns instance ID (>= 0) on success, -1 on failure.
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addTriangleMeshInstanceNative(
    JNIEnv* env, jobject obj,
    jfloatArray transform, jfloatArray material, jint textureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        // Null-checked first: GetArrayLength(null) aborts the JVM (optix-jni#69).
        if (!jni_checks::requireLength(env, transform, "transform", {12}, "12 (a 4x3 matrix)")) {
            return -1;
        }

        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        jfloat* transformArr = env->GetFloatArrayElements(transform, nullptr);
        if (transformArr == nullptr) {
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get transform array elements");
            return -1;
        }

        int instanceId = wrapper->addTriangleMeshInstance(
            transformArr, mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission, textureIndex,
            mat.film_thickness, mat.cauchy_a, mat.cauchy_b
        );

        env->ReleaseFloatArrayElements(transform, transformArr, 0);

        return instanceId;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addTriangleMeshInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Add a recursive-IAS Menger sponge instance (Sprint 18.4).
 * The most-recently-uploaded triangle mesh is used as the leaf cube; caller
 * must call setTriangleMesh with a unit-cube mesh before this method.
 * Builds `level` nested IAS layers around that GAS using the 20 Menger
 * generators. Returns instance ID (>= 0) on success, -1 on failure.
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addRecursiveIASSpongeInstanceNative(
    JNIEnv* env, jobject obj,
    jint level,
    jfloatArray transform, jfloatArray material, jint textureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        // Null-checked first: GetArrayLength(null) aborts the JVM (optix-jni#69).
        if (!jni_checks::requireLength(env, transform, "transform", {12}, "12 (a 4x3 matrix)")) {
            return -1;
        }

        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        jfloat* transformArr = env->GetFloatArrayElements(transform, nullptr);
        if (transformArr == nullptr) {
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get transform array elements");
            return -1;
        }

        int instanceId = wrapper->addRecursiveIASSpongeInstance(
            level, transformArr, mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission, textureIndex,
            mat.film_thickness, mat.cauchy_a, mat.cauchy_b
        );

        env->ReleaseFloatArrayElements(transform, transformArr, 0);
        return instanceId;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addRecursiveIASSpongeInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Add a nested IAS instance built from a DAG of distinct nodes (lene/menger#210). The DAG is flat
 * (see NestedDag.h): leafMesh[n], childOffsets[n+1], children[m], transforms[12*m]. An invalid
 * DAG is an IllegalArgumentException naming the problem. Returns instance ID (>= 0) on success,
 * -1 on failure.
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addNestedInstanceNative(
    JNIEnv* env, jobject obj,
    jintArray leafMesh, jintArray childOffsets, jintArray children, jfloatArray dagTransforms,
    jint root, jfloatArray transform, jfloatArray material, jint textureIndex) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        // Null-checked first: GetArrayLength(null) aborts the JVM (optix-jni#69).
        if (!jni_checks::requireNonNull(env, leafMesh, "leafMesh")
            || !jni_checks::requireNonNull(env, childOffsets, "childOffsets")
            || !jni_checks::requireNonNull(env, children, "children")
            || !jni_checks::requireNonNull(env, dagTransforms, "transforms")) {
            return -1;
        }
        if (!jni_checks::requireLength(env, transform, "transform", {12}, "12 (a 4x3 matrix)")) {
            return -1;
        }
        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        nested_ias::Dag dag;
        dag.root = root;
        dag.leaf_mesh.resize(static_cast<size_t>(env->GetArrayLength(leafMesh)));
        dag.child_offsets.resize(static_cast<size_t>(env->GetArrayLength(childOffsets)));
        dag.children.resize(static_cast<size_t>(env->GetArrayLength(children)));
        dag.transforms.resize(static_cast<size_t>(env->GetArrayLength(dagTransforms)));
        env->GetIntArrayRegion(leafMesh, 0, static_cast<jsize>(dag.leaf_mesh.size()), dag.leaf_mesh.data());
        env->GetIntArrayRegion(childOffsets, 0, static_cast<jsize>(dag.child_offsets.size()),
                               dag.child_offsets.data());
        env->GetIntArrayRegion(children, 0, static_cast<jsize>(dag.children.size()), dag.children.data());
        env->GetFloatArrayRegion(dagTransforms, 0, static_cast<jsize>(dag.transforms.size()),
                                 dag.transforms.data());

        float transformArr[12];
        env->GetFloatArrayRegion(transform, 0, 12, transformArr);

        return wrapper->addNestedInstance(
            dag, transformArr, mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission, textureIndex,
            mat.film_thickness, mat.cauchy_a, mat.cauchy_b
        );

    } catch (const std::invalid_argument& e) {
        jni_checks::throwIllegalArgument(env, e.what());
        return -1;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addNestedInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Add a cylinder instance to the scene.
 * @param p0_x/y/z Start point coordinates
 * @param p1_x/y/z End point coordinates
 * @param radius Cylinder radius
 * @param r/g/b/a Material color
 * @param ior Index of refraction
 * @param roughness Roughness (0=mirror, 1=diffuse)
 * @param metallic Metallic (0=dielectric, 1=metal)
 * @param specular Specular intensity
 * @param emission Emission intensity
 * Returns instance ID (>= 0) on success, -1 on failure.
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addCylinderInstanceNative(
    JNIEnv* env, jobject obj,
    jfloat p0_x, jfloat p0_y, jfloat p0_z,
    jfloat p1_x, jfloat p1_y, jfloat p1_z,
    jfloat radius,
    jfloatArray material) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        int instanceId = wrapper->addCylinderInstance(
            p0_x, p0_y, p0_z,
            p1_x, p1_y, p1_z,
            radius,
            mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission,
            mat.film_thickness, mat.cauchy_a, mat.cauchy_b
        );

        return instanceId;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addCylinderInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addConeInstanceNative(
    JNIEnv* env, jobject obj,
    jfloat apex_x, jfloat apex_y, jfloat apex_z,
    jfloat base_x, jfloat base_y, jfloat base_z,
    jfloat radius,
    jfloatArray material) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        int instanceId = wrapper->addConeInstance(
            apex_x, apex_y, apex_z,
            base_x, base_y, base_z,
            radius,
            mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission,
            mat.film_thickness, mat.cauchy_a, mat.cauchy_b
        );

        return instanceId;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addConeInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addCurveInstanceNative(
    JNIEnv* env, jobject obj,
    jfloatArray points, jfloatArray widths, jint numPoints,
    jfloatArray material) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        // Null-checked, in 64 bits (optix-jni#68, #69).
        if (numPoints < 4) {
            jni_checks::throwIllegalArgument(env, "a curve needs at least 4 points, got " +
                std::to_string(numPoints));
            return -1;
        }
        if (!jni_checks::requireLength(env, points, "points", {numPoints, 3}, "numPoints * 3") ||
            !jni_checks::requireLength(env, widths, "widths", {numPoints}, "numPoints")) {
            return -1;
        }

        jfloat* pointArr = env->GetFloatArrayElements(points, nullptr);
        if (pointArr == nullptr) {
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get curve points array elements");
            return -1;
        }

        jfloat* widthArr = env->GetFloatArrayElements(widths, nullptr);
        if (widthArr == nullptr) {
            env->ReleaseFloatArrayElements(points, pointArr, JNI_ABORT);
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get curve widths array elements");
            return -1;
        }

        int instanceId = -1;
        try {
            instanceId = wrapper->addCurveInstance(
                pointArr,
                widthArr,
                static_cast<unsigned int>(numPoints),
                mat.r, mat.g, mat.b, mat.a, mat.ior,
                mat.roughness, mat.metallic, mat.specular, mat.emission,
                mat.film_thickness
            );
        } catch (...) {
            env->ReleaseFloatArrayElements(widths, widthArr, JNI_ABORT);
            env->ReleaseFloatArrayElements(points, pointArr, JNI_ABORT);
            throw;
        }

        env->ReleaseFloatArrayElements(widths, widthArr, JNI_ABORT);
        env->ReleaseFloatArrayElements(points, pointArr, JNI_ABORT);

        return instanceId;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addCurveInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Add a plane instance (analytical primitive).
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_addPlaneInstanceNative(
    JNIEnv* env, jobject obj,
    jfloat normal_x, jfloat normal_y, jfloat normal_z,
    jfloat distance,
    jfloatArray material,
    jfloat r2, jfloat g2, jfloat b2,
    jint solid_color, jfloat checker_size) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        MaterialPayload mat;
        if (!readMaterialPayload(env, material, mat)) {
            return -1;
        }

        int instanceId = wrapper->addPlaneInstance(
            normal_x, normal_y, normal_z,
            distance,
            mat.r, mat.g, mat.b, mat.a, mat.ior,
            mat.roughness, mat.metallic, mat.specular, mat.emission,
            mat.film_thickness,
            mat.cauchy_a, mat.cauchy_b,
            r2, g2, b2,
            (int)solid_color, checker_size
        );

        return instanceId;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in addPlaneInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Remove an instance by ID.
 */
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_removeInstance(
    JNIEnv* env, jobject obj, jint instanceId) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->removeInstance(instanceId);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in removeInstance: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

/**
 * Clear all instances from the scene.
 */
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_clearAllInstancesNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->clearAllInstances();
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in clearAllInstances: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

/**
 * Get the number of active instances.
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_getInstanceCount(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        const OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            return wrapper->getInstanceCount();
        }
        return 0;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in getInstanceCount: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return 0;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(0)
}

/**
 * [full IAS builds, in-place IAS updates] so far (optix-jni#66), for tests; null if the
 * renderer is not initialized.
 */
JNIEXPORT jlongArray JNICALL Java_io_github_lene_optix_OptiXRenderer_iasUpdateCountsNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        const OptiXWrapper* wrapper = getWrapper(env, obj);
        if (wrapper == nullptr) return nullptr;
        unsigned long builds = 0, updates = 0;
        wrapper->iasUpdateCounts(builds, updates);
        jlongArray result = env->NewLongArray(2);
        if (result == nullptr) return nullptr;
        const jlong values[2] = {static_cast<jlong>(builds), static_cast<jlong>(updates)};
        env->SetLongArrayRegion(result, 0, 2, values);
        return result;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in iasUpdateCounts: " << e.what() << std::endl;
        return nullptr;
    }
    JNI_CATCH_UNKNOWN_LOG_RET(nullptr)
}

/**
 * [sub-IASes of nested instances built so far, live, retired, bytes held by live and retired]
 * (lene/menger#210), for tests; null if the renderer is not initialized.
 */
JNIEXPORT jlongArray JNICALL Java_io_github_lene_optix_OptiXRenderer_nestedSubIASStatsNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        const OptiXWrapper* wrapper = getWrapper(env, obj);
        if (wrapper == nullptr) return nullptr;
        unsigned long built = 0, live = 0, retired = 0, bytes = 0;
        wrapper->nestedSubIASStats(built, live, retired, bytes);
        jlongArray result = env->NewLongArray(4);
        if (result == nullptr) return nullptr;
        const jlong values[4] = {static_cast<jlong>(built), static_cast<jlong>(live),
                                 static_cast<jlong>(retired), static_cast<jlong>(bytes)};
        env->SetLongArrayRegion(result, 0, 4, values);
        return result;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in nestedSubIASStats: " << e.what() << std::endl;
        return nullptr;
    }
    JNI_CATCH_UNKNOWN_LOG_RET(nullptr)
}

/**
 * Check if IAS mode is enabled.
 */
JNIEXPORT jboolean JNICALL Java_io_github_lene_optix_OptiXRenderer_isIASMode(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        const OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            return wrapper->isIASMode() ? JNI_TRUE : JNI_FALSE;
        }
        return JNI_FALSE;
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in isIASMode: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return JNI_FALSE;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(JNI_FALSE)
}

/**
 * Enable or disable IAS mode.
 */
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_setIASMode(
    JNIEnv* env, jobject obj, jboolean enabled) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->setIASMode(enabled == JNI_TRUE);
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in setIASMode: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

//==============================================================================
// Texture Support API
//==============================================================================

/**
 * Upload a texture to the GPU.
 * @param name Texture name for lookup
 * @param imageData RGBA pixel data (4 bytes per pixel)
 * @param width Texture width in pixels
 * @param height Texture height in pixels
 * @return Texture index (>= 0) on success, -1 on failure
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_uploadTextureNative(
    JNIEnv* env, jobject obj,
    jstring name, jbyteArray imageData, jint width, jint height) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        // Dimensions bounded and the size in 64 bits (optix-jni#68: 32768 x 32769 wrapped to
        // 131072 bytes, so a 128 KiB array passed and the copy read ~4 GiB); nulls (#69).
        if (jni_checks::rgbaBytes(env, width, height) < 0 ||
            !jni_checks::requireLength(env, imageData, "imageData", {width, height, 4},
                                       "width * height * 4") ||
            !jni_checks::requireNonNull(env, name, "name")) {
            return -1;
        }

        // Get texture name
        const char* name_str = env->GetStringUTFChars(name, nullptr);
        if (name_str == nullptr) {
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get texture name");
            return -1;
        }

        // Get image data
        jbyte* data = env->GetByteArrayElements(imageData, nullptr);
        if (data == nullptr) {
            env->ReleaseStringUTFChars(name, name_str);
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get image data");
            return -1;
        }

        int result = wrapper->uploadTexture(
            name_str,
            reinterpret_cast<unsigned char*>(data),
            static_cast<unsigned int>(width),
            static_cast<unsigned int>(height)
        );

        env->ReleaseByteArrayElements(imageData, data, 0);
        env->ReleaseStringUTFChars(name, name_str);

        return result;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in uploadTexture: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Update an existing texture in place.
 * @param textureIndex Existing native texture slot
 * @param imageData RGBA pixel data (4 bytes per pixel)
 * @param width Texture width in pixels
 * @param height Texture height in pixels
 * @return 0 on success, -1 on failure
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_updateTextureNative(
    JNIEnv* env, jobject obj,
    jint textureIndex, jbyteArray imageData, jint width, jint height) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr) {
            return -1;
        }

        if (textureIndex < 0) {
            jclass exception_class = env->FindClass("java/lang/IllegalArgumentException");
            env->ThrowNew(exception_class, "Texture index must be non-negative");
            return -1;
        }

        if (jni_checks::rgbaBytes(env, width, height) < 0 ||
            !jni_checks::requireLength(env, imageData, "imageData", {width, height, 4},
                                       "width * height * 4")) {
            return -1;
        }

        jbyte* data = env->GetByteArrayElements(imageData, nullptr);
        if (data == nullptr) {
            jclass exception_class = env->FindClass(OPTIX_EXCEPTION_CLASS);
            env->ThrowNew(exception_class, "Failed to get image data");
            return -1;
        }

        int result = wrapper->updateTexture(
            static_cast<int>(textureIndex),
            reinterpret_cast<unsigned char*>(data),
            static_cast<unsigned int>(width),
            static_cast<unsigned int>(height)
        );

        env->ReleaseByteArrayElements(imageData, data, JNI_ABORT);

        return result;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in updateTexture: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Upload a texture from a file path (auto-detects format; .hdr → float4, others → uchar4).
 * @param path Absolute or relative file path
 * @return Texture index (>= 0) on success, -1 on failure
 */
JNIEXPORT jint JNICALL Java_io_github_lene_optix_OptiXRenderer_uploadTextureFromFileNative(
    JNIEnv* env, jobject obj, jstring jpath) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper == nullptr || !jni_checks::requireNonNull(env, jpath, "path")) return -1;

        const char* path = env->GetStringUTFChars(jpath, nullptr);
        if (path == nullptr) return -1;

        int result = wrapper->uploadTextureFromFile(path);
        env->ReleaseStringUTFChars(jpath, path);
        return result;

    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in uploadTextureFromFile: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
        return -1;
    }
    JNI_CATCH_UNKNOWN_THROW_RET(-1)
}

/**
 * Release all uploaded textures.
 */
JNIEXPORT void JNICALL Java_io_github_lene_optix_OptiXRenderer_releaseTexturesNative(
    JNIEnv* env, jobject obj) {
    try {
        LifecycleShared lifecycle(g_lifecycle);
        OptiXWrapper* wrapper = liveWrapper(env, obj);
        if (wrapper != nullptr) {
            wrapper->releaseTextures();
        }
    } catch (const std::exception& e) {
        OPTIX_LOG(ERROR) << "[JNI] Error in releaseTextures: " << e.what() << std::endl;
        throwOptiXFailure(env, e);
    }
    JNI_CATCH_UNKNOWN_THROW
}

} // extern "C"
