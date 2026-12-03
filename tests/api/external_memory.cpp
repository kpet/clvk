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

#include "testcl.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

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
    bool has_plat_ext = platform_has_extension(
        gPlatform, CL_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);

    EXPECT_EQ(has_dev_ext, !dev_types.empty());
    EXPECT_EQ(has_plat_ext, !plat_types.empty());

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
