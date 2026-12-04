// Copyright 2026 The clvk authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#define CL_ENABLE_BETA_EXTENSIONS
#include "testcl.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#if defined(__ANDROID__) && __ANDROID_API__ >= 26
#include <android/hardware_buffer.h>
#endif

namespace {

bool extension_list_contains(const std::string& exts, const char* ext_name) {
    std::istringstream iss(exts.c_str());
    std::string token;
    while (iss >> token) {
        if (token == ext_name) {
            return true;
        }
    }
    return false;
}

bool device_has_extension(cl_device_id device, const char* ext_name) {
    size_t size = 0;
    cl_int err =
        clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, nullptr, &size);
    EXPECT_CL_SUCCESS(err);
    std::string exts(size, '\0');
    err = clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, size, exts.data(),
                          nullptr);
    EXPECT_CL_SUCCESS(err);
    return extension_list_contains(exts, ext_name);
}

bool platform_has_extension(cl_platform_id platform, const char* ext_name) {
    size_t size = 0;
    cl_int err =
        clGetPlatformInfo(platform, CL_PLATFORM_EXTENSIONS, 0, nullptr, &size);
    EXPECT_CL_SUCCESS(err);
    std::string exts(size, '\0');
    err = clGetPlatformInfo(platform, CL_PLATFORM_EXTENSIONS, size, exts.data(),
                            nullptr);
    EXPECT_CL_SUCCESS(err);
    return extension_list_contains(exts, ext_name);
}

} // namespace

TEST_F(WithContext, ExternalMemoryPlatformAndDeviceQueries) {
    size_t plat_size = 0;
    cl_int err = clGetPlatformInfo(
        gPlatform, CL_PLATFORM_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR, 0,
        nullptr, &plat_size);
    ASSERT_CL_SUCCESS(err);
    ASSERT_EQ(plat_size % sizeof(cl_external_memory_handle_type_khr), 0u);

    std::vector<cl_external_memory_handle_type_khr> plat_types(
        plat_size / sizeof(cl_external_memory_handle_type_khr));
    if (plat_size > 0) {
        err = clGetPlatformInfo(
            gPlatform, CL_PLATFORM_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR,
            plat_size, plat_types.data(), nullptr);
        ASSERT_CL_SUCCESS(err);
    }

    size_t dev_size = 0;
    err = clGetDeviceInfo(gDevice,
                          CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR, 0,
                          nullptr, &dev_size);
    ASSERT_CL_SUCCESS(err);
    ASSERT_EQ(dev_size % sizeof(cl_external_memory_handle_type_khr), 0u);

    std::vector<cl_external_memory_handle_type_khr> dev_types(
        dev_size / sizeof(cl_external_memory_handle_type_khr));
    if (dev_size > 0) {
        err = clGetDeviceInfo(gDevice,
                              CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR,
                              dev_size, dev_types.data(), nullptr);
        ASSERT_CL_SUCCESS(err);

        // Buffer too small must return CL_INVALID_VALUE
        cl_external_memory_handle_type_khr dummy = 0;
        err = clGetDeviceInfo(gDevice,
                              CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR,
                              sizeof(dummy) - 1, &dummy, nullptr);
        EXPECT_EQ(err, CL_INVALID_VALUE);
    }

    size_t linear_size = 0;
    err = clGetDeviceInfo(
        gDevice,
        CL_DEVICE_EXTERNAL_MEMORY_IMPORT_ASSUME_LINEAR_IMAGES_HANDLE_TYPES_KHR,
        0, nullptr, &linear_size);
    ASSERT_CL_SUCCESS(err);
    EXPECT_EQ(linear_size, 0u);

    bool has_dev_ext =
        device_has_extension(gDevice, CL_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
    bool has_dev_ahb = device_has_extension(
        gDevice, CL_KHR_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
    bool has_plat_ext = platform_has_extension(
        gPlatform, CL_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
    bool has_plat_ahb = platform_has_extension(
        gPlatform,
        CL_KHR_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);

    EXPECT_EQ(has_dev_ext, !dev_types.empty());
    EXPECT_EQ(has_plat_ext, !plat_types.empty());

    bool dev_has_ahb_handle =
        std::find(dev_types.begin(), dev_types.end(),
                  CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR) !=
        dev_types.end();
    bool plat_has_ahb_handle =
        std::find(plat_types.begin(), plat_types.end(),
                  CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR) !=
        plat_types.end();
    EXPECT_EQ(has_dev_ahb, dev_has_ahb_handle);
    EXPECT_EQ(has_plat_ahb, plat_has_ahb_handle);

    auto acquire_fn =
        reinterpret_cast<clEnqueueAcquireExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueAcquireExternalMemObjectsKHR"));
    auto release_fn =
        reinterpret_cast<clEnqueueReleaseExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueReleaseExternalMemObjectsKHR"));
    EXPECT_NE(acquire_fn, nullptr);
    EXPECT_NE(release_fn, nullptr);
}

TEST_F(WithContext, ExternalMemoryPropertiesValidation) {
    cl_int err;

    // Empty property list {0} should succeed and be retrievable
    const cl_mem_properties empty_props[] = {0};
    auto buf = clCreateBufferWithProperties(
        m_context, empty_props, CL_MEM_READ_WRITE, 64, nullptr, &err);
    ASSERT_CL_SUCCESS(err);
    ASSERT_NE(buf, nullptr);
    size_t props_size = 0;
    GetMemObjectInfo(buf, CL_MEM_PROPERTIES, 0, nullptr, &props_size);
    ASSERT_EQ(props_size, sizeof(empty_props));
    cl_mem_properties queried_prop = 1;
    GetMemObjectInfo(buf, CL_MEM_PROPERTIES, sizeof(queried_prop),
                     &queried_prop, nullptr);
    EXPECT_EQ(queried_prop, 0u);
    ASSERT_CL_SUCCESS(clReleaseMemObject(buf));

    const cl_image_format img_fmt = {CL_RGBA, CL_UNORM_INT8};
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    img_desc.image_width = 16;
    img_desc.image_height = 16;
    img_desc.image_depth = 1;
    img_desc.image_array_size = 1;
    auto img =
        clCreateImageWithProperties(m_context, empty_props, CL_MEM_READ_WRITE,
                                    &img_fmt, &img_desc, nullptr, &err);
    ASSERT_CL_SUCCESS(err);
    ASSERT_NE(img, nullptr);
    GetMemObjectInfo(img, CL_MEM_PROPERTIES, 0, nullptr, &props_size);
    ASSERT_EQ(props_size, sizeof(empty_props));
    ASSERT_CL_SUCCESS(clReleaseMemObject(img));

    // Unknown property must fail with CL_INVALID_PROPERTY for both buffers and
    // images
    const cl_mem_properties unknown_props[] = {0x9999, 0, 0};
    buf = clCreateBufferWithProperties(m_context, unknown_props,
                                       CL_MEM_READ_WRITE, 64, nullptr, &err);
    EXPECT_EQ(buf, nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);

    img =
        clCreateImageWithProperties(m_context, unknown_props, CL_MEM_READ_WRITE,
                                    &img_fmt, &img_desc, nullptr, &err);
    EXPECT_EQ(img, nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);

    // CL_MEM_DEVICE_HANDLE_LIST_KHR without an external memory handle must fail
    const cl_mem_properties device_only_props[] = {
        CL_MEM_DEVICE_HANDLE_LIST_KHR,
        reinterpret_cast<cl_mem_properties>(gDevice),
        CL_MEM_DEVICE_HANDLE_LIST_END_KHR,
        0,
    };
    buf = clCreateBufferWithProperties(m_context, device_only_props,
                                       CL_MEM_READ_WRITE, 64, nullptr, &err);
    EXPECT_EQ(buf, nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);

    img = clCreateImageWithProperties(m_context, device_only_props,
                                      CL_MEM_READ_WRITE, &img_fmt, &img_desc,
                                      nullptr, &err);
    EXPECT_EQ(img, nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);

    // Null AHB handle must fail with CL_INVALID_PROPERTY
    const cl_mem_properties null_ahb_props[] = {
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        0,
        0,
    };
    buf = clCreateBufferWithProperties(m_context, null_ahb_props,
                                       CL_MEM_READ_WRITE, 0, nullptr, &err);
    EXPECT_EQ(buf, nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);

    img = clCreateImageWithProperties(m_context, null_ahb_props,
                                      CL_MEM_READ_WRITE, nullptr, nullptr,
                                      nullptr, &err);
    EXPECT_EQ(img, nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);
}

TEST_F(WithCommandQueue, ExternalMemoryAcquireReleaseValidation) {
    auto acquire_fn =
        reinterpret_cast<clEnqueueAcquireExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueAcquireExternalMemObjectsKHR"));
    auto release_fn =
        reinterpret_cast<clEnqueueReleaseExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueReleaseExternalMemObjectsKHR"));
    ASSERT_NE(acquire_fn, nullptr);
    ASSERT_NE(release_fn, nullptr);

    auto regular_buf = CreateBuffer(CL_MEM_READ_WRITE, 64);
    cl_mem regular_mem = regular_buf;

    // Invalid command queue
    EXPECT_EQ(acquire_fn(nullptr, 0, nullptr, 0, nullptr, nullptr),
              CL_INVALID_COMMAND_QUEUE);
    EXPECT_EQ(release_fn(nullptr, 0, nullptr, 0, nullptr, nullptr),
              CL_INVALID_COMMAND_QUEUE);

    // Mismatched num_mem_objects / mem_objects
    EXPECT_EQ(acquire_fn(m_queue, 0, &regular_mem, 0, nullptr, nullptr),
              CL_INVALID_VALUE);
    EXPECT_EQ(acquire_fn(m_queue, 1, nullptr, 0, nullptr, nullptr),
              CL_INVALID_VALUE);
    EXPECT_EQ(release_fn(m_queue, 0, &regular_mem, 0, nullptr, nullptr),
              CL_INVALID_VALUE);
    EXPECT_EQ(release_fn(m_queue, 1, nullptr, 0, nullptr, nullptr),
              CL_INVALID_VALUE);

    // Non-external memory object
    EXPECT_EQ(acquire_fn(m_queue, 1, &regular_mem, 0, nullptr, nullptr),
              CL_INVALID_MEM_OBJECT);
    EXPECT_EQ(release_fn(m_queue, 1, &regular_mem, 0, nullptr, nullptr),
              CL_INVALID_MEM_OBJECT);

    // Invalid event wait list
    EXPECT_EQ(acquire_fn(m_queue, 0, nullptr, 1, nullptr, nullptr),
              CL_INVALID_EVENT_WAIT_LIST);
    EXPECT_EQ(release_fn(m_queue, 0, nullptr, 1, nullptr, nullptr),
              CL_INVALID_EVENT_WAIT_LIST);

    // Terminated user event in wait list
    auto err_event = CreateUserEvent();
    SetUserEventStatus(err_event, -1);
    cl_event err_ev_raw = err_event;
    EXPECT_EQ(acquire_fn(m_queue, 0, nullptr, 1, &err_ev_raw, nullptr),
              CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
    EXPECT_EQ(release_fn(m_queue, 0, nullptr, 1, &err_ev_raw, nullptr),
              CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);

    // Zero memory objects must trivially succeed after waiting on event list
    auto user_event = CreateUserEvent();
    cl_event user_ev_raw = user_event;
    holder<cl_event> acq_event;
    holder<cl_event> rel_event;
    ASSERT_CL_SUCCESS(
        acquire_fn(m_queue, 0, nullptr, 1, &user_ev_raw, &acq_event));
    ASSERT_CL_SUCCESS(release_fn(m_queue, 0, nullptr, 0, nullptr, &rel_event));

    cl_command_type cmd_type = 0;
    GetEventInfo(acq_event, CL_EVENT_COMMAND_TYPE, &cmd_type);
    EXPECT_EQ(cmd_type, static_cast<cl_command_type>(
                            CL_COMMAND_ACQUIRE_EXTERNAL_MEM_OBJECTS_KHR));
    GetEventInfo(rel_event, CL_EVENT_COMMAND_TYPE, &cmd_type);
    EXPECT_EQ(cmd_type, static_cast<cl_command_type>(
                            CL_COMMAND_RELEASE_EXTERNAL_MEM_OBJECTS_KHR));

    SetUserEventStatus(user_event, CL_COMPLETE);
    Finish();
}

#if defined(__ANDROID__) && __ANDROID_API__ >= 26

TEST_F(WithCommandQueue, ExternalMemoryAHBBufferRoundTrip) {
    REQUIRE_EXTENSION(
        CL_KHR_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);

    auto acquire_fn =
        reinterpret_cast<clEnqueueAcquireExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueAcquireExternalMemObjectsKHR"));
    auto release_fn =
        reinterpret_cast<clEnqueueReleaseExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueReleaseExternalMemObjectsKHR"));
    ASSERT_NE(acquire_fn, nullptr);
    ASSERT_NE(release_fn, nullptr);

    constexpr size_t kBufferSize = 256;
    AHardwareBuffer_Desc desc = {};
    desc.width = kBufferSize;
    desc.height = 1;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                 AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                 AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;

#if __ANDROID_API__ >= 29
    if (!AHardwareBuffer_isSupported(&desc)) {
        GTEST_SKIP() << "AHardwareBuffer BLOB descriptor not supported";
    }
#endif

    AHardwareBuffer* ahb = nullptr;
    ASSERT_EQ(AHardwareBuffer_allocate(&desc, &ahb), 0);
    ASSERT_NE(ahb, nullptr);

    void* ahb_ptr = nullptr;
    ASSERT_EQ(AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                                   -1, nullptr, &ahb_ptr),
              0);
    auto* init_bytes = static_cast<uint8_t*>(ahb_ptr);
    for (size_t i = 0; i < kBufferSize; i++) {
        init_bytes[i] = static_cast<uint8_t>(i);
    }
    ASSERT_EQ(AHardwareBuffer_unlock(ahb, nullptr), 0);

    const cl_mem_properties props[] = {
        CL_MEM_DEVICE_HANDLE_LIST_KHR,
        reinterpret_cast<cl_mem_properties>(gDevice),
        CL_MEM_DEVICE_HANDLE_LIST_END_KHR,
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        reinterpret_cast<cl_mem_properties>(ahb),
        0,
    };

    cl_int err;
    holder<cl_mem> cl_buf = clCreateBufferWithProperties(
        m_context, props, CL_MEM_READ_WRITE, 0, nullptr, &err);
    ASSERT_CL_SUCCESS(err);
    ASSERT_NE(static_cast<cl_mem>(cl_buf), nullptr);

    size_t queried_size = 0;
    GetMemObjectInfo(cl_buf, CL_MEM_SIZE, sizeof(queried_size), &queried_size,
                     nullptr);
    EXPECT_EQ(queried_size, kBufferSize);

    size_t props_size = 0;
    GetMemObjectInfo(cl_buf, CL_MEM_PROPERTIES, 0, nullptr, &props_size);
    ASSERT_EQ(props_size, sizeof(props));
    std::vector<cl_mem_properties> queried_props(props_size /
                                                 sizeof(cl_mem_properties));
    GetMemObjectInfo(cl_buf, CL_MEM_PROPERTIES, props_size,
                     queried_props.data(), nullptr);
    EXPECT_EQ(memcmp(queried_props.data(), props, sizeof(props)), 0);

    cl_mem raw_buf = cl_buf;
    ASSERT_CL_SUCCESS(acquire_fn(m_queue, 1, &raw_buf, 0, nullptr, nullptr));

    static const char* source = R"(
        kernel void add_one(global uchar* buf) {
            size_t gid = get_global_id(0);
            buf[gid] = buf[gid] + (uchar)1;
        }
    )";
    auto kernel = CreateKernel(source, "add_one");
    SetKernelArg(kernel, 0, cl_buf);
    size_t gws = kBufferSize;
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, nullptr);

    std::vector<uint8_t> read_back(kBufferSize, 0);
    EnqueueReadBuffer(cl_buf, CL_TRUE, 0, kBufferSize, read_back.data());
    for (size_t i = 0; i < kBufferSize; i++) {
        EXPECT_EQ(read_back[i], static_cast<uint8_t>(i + 1));
    }

    auto* mapped = EnqueueMapBuffer<uint8_t>(
        cl_buf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, kBufferSize);
    ASSERT_NE(mapped, nullptr);
    for (size_t i = 0; i < kBufferSize; i++) {
        EXPECT_EQ(mapped[i], static_cast<uint8_t>(i + 1));
        mapped[i] = static_cast<uint8_t>(i + 2);
    }
    EnqueueUnmapMemObject(cl_buf, mapped);

    ASSERT_CL_SUCCESS(release_fn(m_queue, 1, &raw_buf, 0, nullptr, nullptr));
    Finish();

    ahb_ptr = nullptr;
    ASSERT_EQ(AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
                                   -1, nullptr, &ahb_ptr),
              0);
    auto* final_bytes = static_cast<const uint8_t*>(ahb_ptr);
    for (size_t i = 0; i < kBufferSize; i++) {
        EXPECT_EQ(final_bytes[i], static_cast<uint8_t>(i + 2));
    }
    ASSERT_EQ(AHardwareBuffer_unlock(ahb, nullptr), 0);

    AHardwareBuffer_release(ahb);
}

TEST_F(WithCommandQueue, ExternalMemoryAHBImageRoundTrip) {
    REQUIRE_EXTENSION(
        CL_KHR_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);

    auto acquire_fn =
        reinterpret_cast<clEnqueueAcquireExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueAcquireExternalMemObjectsKHR"));
    auto release_fn =
        reinterpret_cast<clEnqueueReleaseExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                gPlatform, "clEnqueueReleaseExternalMemObjectsKHR"));
    ASSERT_NE(acquire_fn, nullptr);
    ASSERT_NE(release_fn, nullptr);

    constexpr uint32_t kWidth = 32;
    constexpr uint32_t kHeight = 32;
    AHardwareBuffer_Desc desc = {};
    desc.width = kWidth;
    desc.height = kHeight;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
    desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                 AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                 AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                 AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER;

#if __ANDROID_API__ >= 29
    if (!AHardwareBuffer_isSupported(&desc)) {
        GTEST_SKIP() << "AHardwareBuffer RGBA8 descriptor not supported";
    }
#endif

    AHardwareBuffer* ahb = nullptr;
    ASSERT_EQ(AHardwareBuffer_allocate(&desc, &ahb), 0);
    ASSERT_NE(ahb, nullptr);

    AHardwareBuffer_Desc actual_desc = {};
    AHardwareBuffer_describe(ahb, &actual_desc);

    void* ahb_ptr = nullptr;
    ASSERT_EQ(AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                                   -1, nullptr, &ahb_ptr),
              0);
    auto* pixels = static_cast<uint8_t*>(ahb_ptr);
    for (uint32_t y = 0; y < kHeight; y++) {
        for (uint32_t x = 0; x < kWidth; x++) {
            size_t off = (y * actual_desc.stride + x) * 4;
            pixels[off + 0] = 0x11;
            pixels[off + 1] = 0x22;
            pixels[off + 2] = 0x33;
            pixels[off + 3] = 0xFF;
        }
    }
    ASSERT_EQ(AHardwareBuffer_unlock(ahb, nullptr), 0);

    const cl_mem_properties props[] = {
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        reinterpret_cast<cl_mem_properties>(ahb),
        0,
    };

    cl_int err;
    holder<cl_mem> cl_img = clCreateImageWithProperties(
        m_context, props, CL_MEM_READ_WRITE, nullptr, nullptr, nullptr, &err);
    ASSERT_CL_SUCCESS(err);
    ASSERT_NE(static_cast<cl_mem>(cl_img), nullptr);

    cl_image_format fmt = {};
    size_t width = 0, height = 0;
    GetImageInfo(cl_img, CL_IMAGE_FORMAT, sizeof(fmt), &fmt, nullptr);
    GetImageInfo(cl_img, CL_IMAGE_WIDTH, sizeof(width), &width, nullptr);
    GetImageInfo(cl_img, CL_IMAGE_HEIGHT, sizeof(height), &height, nullptr);
    EXPECT_EQ(fmt.image_channel_order, static_cast<cl_channel_order>(CL_RGBA));
    EXPECT_EQ(fmt.image_channel_data_type,
              static_cast<cl_channel_type>(CL_UNORM_INT8));
    EXPECT_EQ(width, kWidth);
    EXPECT_EQ(height, kHeight);

    cl_mem raw_img = cl_img;
    ASSERT_CL_SUCCESS(acquire_fn(m_queue, 1, &raw_img, 0, nullptr, nullptr));

    size_t origin[3] = {0, 0, 0};
    size_t region[3] = {kWidth, kHeight, 1};
    std::vector<uint8_t> read_back(kWidth * kHeight * 4, 0);
    EnqueueReadImage(cl_img, CL_TRUE, origin, region, 0, 0, read_back.data());
    for (size_t i = 0; i < kWidth * kHeight; i++) {
        EXPECT_EQ(read_back[i * 4 + 0], 0x11);
        EXPECT_EQ(read_back[i * 4 + 1], 0x22);
        EXPECT_EQ(read_back[i * 4 + 2], 0x33);
        EXPECT_EQ(read_back[i * 4 + 3], 0xFF);
    }

    static const char* source = R"(
        kernel void fill_green(write_only image2d_t img) {
            int2 coord = (int2)(get_global_id(0), get_global_id(1));
            write_imagef(img, coord, (float4)(0.0f, 1.0f, 0.0f, 1.0f));
        }
    )";
    auto kernel = CreateKernel(source, "fill_green");
    SetKernelArg(kernel, 0, cl_img);
    size_t gws[2] = {kWidth, kHeight};
    EnqueueNDRangeKernel(kernel, 2, nullptr, gws, nullptr);

    ASSERT_CL_SUCCESS(release_fn(m_queue, 1, &raw_img, 0, nullptr, nullptr));
    Finish();

    ahb_ptr = nullptr;
    ASSERT_EQ(AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
                                   -1, nullptr, &ahb_ptr),
              0);
    const auto* final_pixels = static_cast<const uint8_t*>(ahb_ptr);
    for (uint32_t y = 0; y < kHeight; y++) {
        for (uint32_t x = 0; x < kWidth; x++) {
            size_t off = (y * actual_desc.stride + x) * 4;
            EXPECT_EQ(final_pixels[off + 0], 0x00);
            EXPECT_EQ(final_pixels[off + 1], 0xFF);
            EXPECT_EQ(final_pixels[off + 2], 0x00);
            EXPECT_EQ(final_pixels[off + 3], 0xFF);
        }
    }
    ASSERT_EQ(AHardwareBuffer_unlock(ahb, nullptr), 0);

    AHardwareBuffer_release(ahb);
}

TEST_F(WithContext, ExternalMemoryAHBNegativeCases) {
    if (!device_has_extension(
            gDevice,
            CL_KHR_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME)) {
        GTEST_SKIP() << "cl_khr_external_memory_android_hardware_buffer not "
                        "supported";
    }

    AHardwareBuffer_Desc blob_desc = {};
    blob_desc.width = 128;
    blob_desc.height = 1;
    blob_desc.layers = 1;
    blob_desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    blob_desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                      AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
#if __ANDROID_API__ >= 29
    if (!AHardwareBuffer_isSupported(&blob_desc)) {
        GTEST_SKIP() << "AHardwareBuffer BLOB descriptor not supported";
    }
#endif

    AHardwareBuffer_Desc img_desc_ahb = {};
    img_desc_ahb.width = 32;
    img_desc_ahb.height = 32;
    img_desc_ahb.layers = 1;
    img_desc_ahb.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
    img_desc_ahb.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                         AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
#if __ANDROID_API__ >= 29
    if (!AHardwareBuffer_isSupported(&img_desc_ahb)) {
        GTEST_SKIP() << "AHardwareBuffer RGBA8 descriptor not supported";
    }
#endif

    AHardwareBuffer* blob_ahb = nullptr;
    AHardwareBuffer* img_ahb = nullptr;
    ASSERT_EQ(AHardwareBuffer_allocate(&blob_desc, &blob_ahb), 0);
    ASSERT_EQ(AHardwareBuffer_allocate(&img_desc_ahb, &img_ahb), 0);

    const cl_mem_properties blob_props[] = {
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        reinterpret_cast<cl_mem_properties>(blob_ahb),
        0,
    };
    const cl_mem_properties img_props[] = {
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        reinterpret_cast<cl_mem_properties>(img_ahb),
        0,
    };
    const cl_mem_properties dup_props[] = {
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        reinterpret_cast<cl_mem_properties>(blob_ahb),
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        reinterpret_cast<cl_mem_properties>(blob_ahb),
        0,
    };
    const cl_mem_properties empty_dev_list_props[] = {
        CL_MEM_DEVICE_HANDLE_LIST_KHR,
        CL_MEM_DEVICE_HANDLE_LIST_END_KHR,
        CL_EXTERNAL_MEMORY_HANDLE_ANDROID_HARDWARE_BUFFER_KHR,
        reinterpret_cast<cl_mem_properties>(blob_ahb),
        0,
    };

    cl_int err;
    int host_data = 0;
    cl_image_format fmt = {CL_RGBA, CL_UNORM_INT8};
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    desc.image_width = 32;
    desc.image_height = 32;

    EXPECT_EQ(clCreateBufferWithProperties(m_context, dup_props,
                                           CL_MEM_READ_WRITE, 0, nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);

    EXPECT_EQ(clCreateBufferWithProperties(m_context, empty_dev_list_props,
                                           CL_MEM_READ_WRITE, 0, nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_PROPERTY);

    EXPECT_EQ(clCreateBufferWithProperties(
                  m_context, blob_props,
                  CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 0, nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_VALUE);

    EXPECT_EQ(clCreateBufferWithProperties(m_context, blob_props,
                                           CL_MEM_READ_WRITE, 0, &host_data,
                                           &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_HOST_PTR);

    EXPECT_EQ(clCreateBufferWithProperties(
                  m_context, blob_props, CL_MEM_READ_WRITE, 64, nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_BUFFER_SIZE);

    EXPECT_EQ(clCreateBufferWithProperties(m_context, img_props,
                                           CL_MEM_READ_WRITE, 0, nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_OPERATION);

    EXPECT_EQ(clCreateImageWithProperties(m_context, img_props,
                                          CL_MEM_READ_WRITE, &fmt, nullptr,
                                          nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);

    EXPECT_EQ(clCreateImageWithProperties(m_context, img_props,
                                          CL_MEM_READ_WRITE, nullptr, &desc,
                                          nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_IMAGE_DESCRIPTOR);

    EXPECT_EQ(clCreateImageWithProperties(m_context, blob_props,
                                          CL_MEM_READ_WRITE, nullptr, nullptr,
                                          nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_IMAGE_FORMAT_NOT_SUPPORTED);

    EXPECT_EQ(clCreateImageWithProperties(m_context, img_props,
                                          CL_MEM_READ_WRITE, nullptr, nullptr,
                                          &host_data, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_HOST_PTR);

    AHardwareBuffer_release(blob_ahb);
    AHardwareBuffer_release(img_ahb);
}

#endif // defined(__ANDROID__) && __ANDROID_API__ >= 26
