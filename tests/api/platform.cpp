// Copyright 2022 The clvk authors.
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

#include <unordered_set>

TEST(Platform, DeviceQueryWithMultipleTypes) {
    cl_int err;

    // Get the type of the already selected device
    cl_device_type dtype;
    err = clGetDeviceInfo(gDevice, CL_DEVICE_TYPE, sizeof(dtype), &dtype,
                          nullptr);
    ASSERT_EQ(err, CL_SUCCESS);

    // Check its type is one of the expected values
    ASSERT_TRUE(dtype == CL_DEVICE_TYPE_GPU || dtype == CL_DEVICE_TYPE_CPU ||
                dtype == CL_DEVICE_TYPE_ACCELERATOR);

    std::unordered_set<cl_device_type> other_types = {
        CL_DEVICE_TYPE_DEFAULT, CL_DEVICE_TYPE_CPU, CL_DEVICE_TYPE_GPU,
        CL_DEVICE_TYPE_ACCELERATOR, CL_DEVICE_TYPE_CUSTOM};

    other_types.erase(dtype);

    // Check that the device can still be enumerated when the requested device
    // type specifies other device types as well
    for (auto otype : other_types) {
        cl_device_id device;
        err = clGetDeviceIDs(gPlatform, dtype | otype, 1, &device, nullptr);
        ASSERT_EQ(err, CL_SUCCESS);
    }
}

TEST(Platform, InvalidContext) {
    cl_int err;
    const cl_context_properties properties[] = {CL_CONTEXT_INTEROP_USER_SYNC, 0,
                                                0};
    clCreateContext(properties, 1, &gDevice, nullptr, nullptr, &err);
    ASSERT_EQ(err, CL_INVALID_PROPERTY);
}

TEST_F(WithContext, InvalidObjectHandles) {
    auto queue = CreateCommandQueue(gDevice, 0);
    cl_image_format format = {CL_RGBA, CL_UNORM_INT8};
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    desc.image_width = 4;
    desc.image_height = 4;
    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    cl_uint refcount = 0;
    EXPECT_EQ(
        clGetCommandQueueInfo(reinterpret_cast<cl_command_queue>(m_context),
                              CL_QUEUE_REFERENCE_COUNT, sizeof(refcount),
                              &refcount, nullptr),
        CL_INVALID_COMMAND_QUEUE);
    EXPECT_EQ(
        clGetMemObjectInfo(
            reinterpret_cast<cl_mem>(static_cast<cl_command_queue>(queue)),
            CL_MEM_REFERENCE_COUNT, sizeof(refcount), &refcount, nullptr),
        CL_INVALID_MEM_OBJECT);
    EXPECT_EQ(
        clGetEventInfo(
            reinterpret_cast<cl_event>(static_cast<cl_command_queue>(queue)),
            CL_EVENT_REFERENCE_COUNT, sizeof(refcount), &refcount, nullptr),
        CL_INVALID_EVENT);

    cl_int err = CL_SUCCESS;
    cl_buffer_region region = {0, 4};
    EXPECT_EQ(clCreateSubBuffer(image, CL_MEM_READ_WRITE,
                                CL_BUFFER_CREATE_TYPE_REGION, &region, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_MEM_OBJECT);

    const cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM,
        reinterpret_cast<cl_context_properties>(
            static_cast<cl_command_queue>(queue)),
        0,
    };
    EXPECT_EQ(clCreateContext(props, 1, &gDevice, nullptr, nullptr, &err),
              nullptr);
    EXPECT_EQ(err, CL_INVALID_PLATFORM);

    uint32_t host = 0;
    EXPECT_EQ(clEnqueueReadBuffer(queue, reinterpret_cast<cl_mem>(m_context),
                                  CL_TRUE, 0, sizeof(host), &host, 0, nullptr,
                                  nullptr),
              CL_INVALID_MEM_OBJECT);

    auto buffer1 = CreateBuffer(CL_MEM_READ_WRITE, 16);
    auto buffer2 = CreateBuffer(CL_MEM_READ_WRITE, 16);
    cl_event invalid_event = reinterpret_cast<cl_event>(m_context);
    EXPECT_EQ(clEnqueueCopyBuffer(queue, buffer1, buffer2, 0, 0, 4, 1,
                                  &invalid_event, nullptr),
              CL_INVALID_EVENT_WAIT_LIST);

    size_t img_origin[3] = {0, 0, 0};
    size_t img_region[3] = {1, 1, 1};
    EXPECT_EQ(clEnqueueCopyImage(queue, image, image, img_origin, img_origin,
                                 img_region, 1, &invalid_event, nullptr),
              CL_INVALID_EVENT_WAIT_LIST);
}

TEST_F(WithContext, DISABLED_NOCOMPILER(InvalidObjectHandlesKernel)) {
    static const char* source = R"(
        kernel void test_args(global uint* dst, write_only image2d_t img) {
            dst[0] = 0;
            write_imagef(img, (int2)(0, 0), (float4)(0.0f));
        }
    )";
    auto kernel = CreateKernel(source, "test_args");

    cl_mem invalid_mem = reinterpret_cast<cl_mem>(m_context);
    EXPECT_EQ(clSetKernelArg(kernel, 0, sizeof(cl_mem), &invalid_mem),
              CL_INVALID_MEM_OBJECT);
    EXPECT_EQ(clSetKernelArg(kernel, 1, sizeof(cl_mem), &invalid_mem),
              CL_INVALID_MEM_OBJECT);
}
