// Copyright 2018 The clvk authors.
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

#include <atomic>
#include <chrono>
#include <thread>

TEST_F(WithCommandQueue, ManyInstancesInFlight) {

    static const unsigned NUM_INSTANCES = 2000;

    static const char* program_source = R"(
    kernel void test_simple(global uint* out, uint id)
    {
        out[id] = id;
    }
    )";

    CLVK_CONFIG_ASSERT_GT(max_entry_points_instances, NUM_INSTANCES);

    // Create kernel
    auto kernel = CreateKernel(program_source, "test_simple");

    // Create buffer
    size_t buffer_size = NUM_INSTANCES * sizeof(cl_uint);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);

    // Dispatch kernel
    size_t gws = 1;
    size_t lws = 1;

    auto ts_start = sampleTime();
    SetKernelArg(kernel, 0, buffer);
    for (cl_uint i = 0; i < NUM_INSTANCES; i++) {
        SetKernelArg(kernel, 1, &i);
        EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);
    }
    auto ts_end = sampleTime();
    RecordProperty("enqueue-time", ts_end - ts_start);

    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    // Check the expected result
    for (cl_uint i = 0; i < NUM_INSTANCES; ++i) {
        EXPECT_EQ(data[i], static_cast<cl_uint>(i));
        if (data[i] != static_cast<cl_uint>(i)) {
            printf("Failed comparison at data[%u]: expected %u != got %u\n", i,
                   i, data[i]);
        }
    }

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, KernelNoArguments) {
    static const char* program_source = "kernel void test_noargs(){}";

    // Create kernel
    auto kernel = CreateKernel(program_source, "test_noargs");

    // Dispatch kernel
    size_t gws = 1;
    size_t lws = 1;
    holder<cl_event> event;
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws, 0, nullptr, &event);

    // Complete execution
    Finish();

    // Check the kernel ran successfully
    cl_int status;
    GetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, &status);
    ASSERT_EQ(status, CL_COMPLETE);
}

TEST_F(WithCommandQueue, KernelInvalidArguments) {
    static const char* program_source = R"(
    kernel void test_invalid_args(global uint* out, uint id)
    {
        out[id] = id;
    }
    )";

    // Create kernel
    auto kernel = CreateKernel(program_source, "test_invalid_args");

    // Create buffer
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               sizeof(cl_uint), nullptr);

    size_t gws = 1;
    size_t lws = 1;
    cl_int err;

    // Try to enqueue the kernel, expecting it to fail
    err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws, 0,
                                 nullptr, nullptr);
    EXPECT_EQ(err, CL_INVALID_KERNEL_ARGS);

    // Set the first argument, but not the second
    SetKernelArg(kernel, 0, buffer);

    // Try to enqueue the kernel, still expecting it to fail
    err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws, 0,
                                 nullptr, nullptr);
    EXPECT_EQ(err, CL_INVALID_KERNEL_ARGS);

    // Set the second argument
    cl_uint arg_value = 0;
    SetKernelArg(kernel, 1, &arg_value);

    // Try to enqueue the kernel, should now succeed
    err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws, 0,
                                 nullptr, nullptr);
    EXPECT_EQ(err, CL_SUCCESS);

    // Try to set the second argument again, but fail.
    err = clSetKernelArg(kernel, 1, 7, &arg_value);
    EXPECT_EQ(err, CL_INVALID_ARG_SIZE);

    // Try to enqueue the kernel, should still succeed.
    err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws, 0,
                                 nullptr, nullptr);
    EXPECT_EQ(err, CL_SUCCESS);

    Finish();
}

TEST_F(WithCommandQueue, WorkDim) {

    static const char* program_source = R"(
    kernel void test_work_dim(global uint* out, uint id)
    {
        out[id] = get_work_dim();
    }
    )";

    // Create kernel
    auto kernel = CreateKernel(program_source, "test_work_dim");

    // Create buffer
    size_t buffer_size = sizeof(cl_uint) * 3;
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);

    // Dispatch kernel
    auto ts_start = sampleTime();
    SetKernelArg(kernel, 0, buffer);
    const size_t gws[3] = {1, 1, 1};
    const size_t lws[3] = {1, 1, 1};
    for (cl_uint i = 0; i < 3; ++i) {
        cl_uint work_dim = i + 1;
        SetKernelArg(kernel, 1, &i);
        EnqueueNDRangeKernel(kernel, work_dim, nullptr, gws, lws);
    }
    auto ts_end = sampleTime();
    RecordProperty("enqueue-time", ts_end - ts_start);

    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    // Check the expected result
    for (cl_uint i = 0; i < 3; ++i) {
        EXPECT_EQ(data[i], static_cast<cl_uint>(i + 1))
            << "Failure comparison at data[" << i << "]:\n - expected " << i + 1
            << "\n - got: " << data[i];
    }

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, PodUBO) {
    static const char* program_source =
        "kernel void test(global int* out, int a, int4 b, int c) { *out = a + "
        "b.y + c; }";

    auto kernel = CreateKernel(program_source, " -pod-ubo ", "test");

    // Output buffer
    size_t buffer_size = sizeof(cl_uint);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);
    SetKernelArg(kernel, 0, buffer);

    // Pod args
    cl_int a = 42;
    cl_int b[4] = {-1, -2, -3, -4};
    cl_int c = -3;
    SetKernelArg(kernel, 1, &a);
    SetKernelArg(kernel, 2, 4 * sizeof(cl_int), b);
    SetKernelArg(kernel, 3, &c);

    size_t gws = 1;
    size_t lws = 1;
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);

    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    EXPECT_EQ(data[0], static_cast<cl_int>(37));

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, PodPushConstant) {
    static const char* program_source =
        "kernel void test(global int* out, int a, int4 b, int c) { *out = a + "
        "b.z + c; }";

    auto kernel = CreateKernel(program_source, " -pod-pushconstant ", "test");

    // Output buffer
    size_t buffer_size = sizeof(cl_uint);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);
    SetKernelArg(kernel, 0, buffer);

    // Pod args
    cl_int a = 42;
    cl_int b[4] = {1, 2, 3, 4};
    cl_int c = -3;
    SetKernelArg(kernel, 1, &a);
    SetKernelArg(kernel, 2, 4 * sizeof(cl_int), b);
    SetKernelArg(kernel, 3, &c);

    size_t gws = 1;
    size_t lws = 1;
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);

    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    EXPECT_EQ(data[0], static_cast<cl_int>(42));

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, OffsetSpecConstant) {
    static const std::string program_source = R"(
kernel void test(global int* out) {
  out[0] = get_global_offset(0);
  out[1] = get_global_offset(1);
  out[2] = get_global_offset(2);
}
)";

    auto kernel = CreateKernel(program_source.c_str(), "test");

    // Output buffer
    size_t buffer_size = 3 * sizeof(cl_uint);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);
    SetKernelArg(kernel, 0, buffer);

    size_t gws[3] = {1, 1, 1};
    size_t lws[3] = {1, 1, 1};
    size_t offset[3] = {123, 234, 345};
    EnqueueNDRangeKernel(kernel, 3, offset, gws, lws);

    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    EXPECT_EQ(data[0], static_cast<cl_int>(123));
    EXPECT_EQ(data[1], static_cast<cl_int>(234));
    EXPECT_EQ(data[2], static_cast<cl_int>(345));

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, OffsetPushConstant) {
    static const std::string program_source = R"(
kernel void test(global int* out) {
  out[0] = get_global_offset(0);
  out[1] = get_global_offset(1);
  out[2] = get_global_offset(2);
}
)";

    auto kernel = CreateKernel(program_source.c_str(),
                               " -global-offset-push-constant ", "test");

    // Output buffer
    size_t buffer_size = 3 * sizeof(cl_uint);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);
    SetKernelArg(kernel, 0, buffer);

    size_t gws[3] = {1, 1, 1};
    size_t lws[3] = {1, 1, 1};
    size_t offset[3] = {101, 202, 303};
    EnqueueNDRangeKernel(kernel, 3, offset, gws, lws);

    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    EXPECT_EQ(data[0], static_cast<cl_int>(101));
    EXPECT_EQ(data[1], static_cast<cl_int>(202));
    EXPECT_EQ(data[2], static_cast<cl_int>(303));

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, BindingGreaterThanNumberOfResources) {
    static const std::string program_source = R"(
kernel void k0(int v, local int *, global int* b){}
kernel void k1(global int* b){ *b = 77; }
)";
    // XXX this test assumes that k1's argument b gets assigned binding 2
    auto kernel = CreateKernel(program_source.c_str(), "k1");

    // Output buffer
    size_t buffer_size = sizeof(cl_uint);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);
    SetKernelArg(kernel, 0, buffer);

    size_t gws = 1;
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, nullptr);

    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    EXPECT_EQ(data[0], static_cast<cl_int>(77));

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

namespace {

struct finish_after_flush_thread_data {
    cl_command_queue queue;
    std::atomic<bool> started_running;
    std::atomic<int> finish_returned;
};

void finish_after_flush_thread(void* data) {
    auto tdata = static_cast<finish_after_flush_thread_data*>(data);
    tdata->started_running = true;
    tdata->finish_returned = clFinish(tdata->queue);
}

} // namespace

TEST_F(WithCommandQueue, FinishAfterFlush) {
    auto uevent = CreateUserEvent();

    static const char* source = "void kernel test(){}\n";

    auto kernel = CreateKernel(source, "test");

    size_t gws = 1;
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, nullptr, 1, &uevent,
                         nullptr);

    Flush();

    finish_after_flush_thread_data thread_data;
    thread_data.queue = m_queue;
    thread_data.finish_returned = 42;
    thread_data.started_running = false;

    auto thread =
        std::make_unique<std::thread>(finish_after_flush_thread, &thread_data);

    using namespace std::literals;

    while (!thread_data.started_running) {
        std::this_thread::sleep_for(500us);
    }

    std::this_thread::sleep_for(1000us);

    int res = thread_data.finish_returned;
    if (res != 42) {
        SetUserEventStatus(uevent, -1);
        thread->join();
        ASSERT_TRUE(false);
    } else {
        SetUserEventStatus(uevent, CL_COMPLETE);
        thread->join();
    }
}

#ifdef CLVK_UNIT_TESTING_ENABLED
TEST_F(WithCommandQueue, EnqueueTooManyCommands) {

    static const unsigned NUM_INSTANCES =
        CLVK_CONFIG_GET(max_entry_points_instances);

    static const char* program_source = R"(
    kernel void test_simple(image2d_t write_only img, uint id)
    {
        write_imagef(img, (int2)(0, 0), (float4)((float)id, 0.0f, 0.0f, 0.0f));
    }
    )";

    auto cfg_force_descriptor_set_allocation_failure =
        CLVK_CONFIG_SCOPED_OVERRIDE(force_descriptor_set_allocation_failure,
                                    bool, true, true);
    auto cfg_early_flush_enabled =
        CLVK_CONFIG_SCOPED_OVERRIDE(early_flush_enabled, bool, false, true);
    CLVK_CONFIG_ASSERT_EQ(enqueue_command_retry_sleep_us, UINT32_MAX);

    // Create kernel
    auto kernel = CreateKernel(program_source, "test_simple");

    // Create image
    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, // image_type
        1,                     // image_width
        1,                     // image_height
        1,                     // image_depth
        1,                     // image_array_size
        0,                     // image_row_pitch
        0,                     // image_slice_pitch
        0,                     // num_mip_levels
        0,                     // num_samples
        nullptr,               // buffer
    };
    auto image = CreateImage(CL_MEM_WRITE_ONLY, &format, &desc);

    // Dispatch kernel
    size_t gws = 1;
    size_t lws = 1;

    SetKernelArg(kernel, 0, image);
    cl_uint i;
    for (i = 0; i < NUM_INSTANCES; i++) {
        SetKernelArg(kernel, 1, &i);
        EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);
    }
    SetKernelArg(kernel, 1, &i);
    cl_uint err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws,
                                         &lws, 0, nullptr, nullptr);
    ASSERT_EQ(err, CL_OUT_OF_RESOURCES);
}

TEST_F(WithCommandQueue, EnqueueRebindUnchangedArgs) {
    static const uint32_t MAX_INSTANCES = 4;
    static const uint32_t NUM_REBINDS = 16;

    static const char* program_source = R"(
    kernel void test_rebind(global uint* out, read_only image2d_t img,
                            sampler_t smp, uint add_val,
                            local uint* scratch, uint unused_arg)
    {
        float4 px = read_imagef(img, smp, (float2)(0.5f, 0.5f));
        scratch[0] = (uint)px.x + add_val + (uint)get_image_channel_order(img);
        out[0] += scratch[0];
    }
    )";

    auto cfg_max_instances = CLVK_CONFIG_SCOPED_OVERRIDE(
        max_entry_points_instances, uint32_t, MAX_INSTANCES, true);
    auto cfg_force_descriptor_set_allocation_failure =
        CLVK_CONFIG_SCOPED_OVERRIDE(force_descriptor_set_allocation_failure,
                                    bool, true, true);
    auto cfg_early_flush_enabled =
        CLVK_CONFIG_SCOPED_OVERRIDE(early_flush_enabled, bool, false, true);
    auto cfg_retry = CLVK_CONFIG_SCOPED_OVERRIDE(enqueue_command_retry_sleep_us,
                                                 uint32_t, UINT32_MAX, true);

    auto kernel = CreateKernel(program_source, "test_rebind");

    cl_uint init_out = 0;
    auto buffer = CreateBuffer(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                               sizeof(cl_uint), &init_out);

    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, 1, 1, 1, 1, 0, 0, 0, 0, nullptr,
    };
    float pixel[4] = {2.0f, 0.0f, 0.0f, 0.0f};
    auto image = CreateImage(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &format,
                             &desc, pixel);
    auto sampler =
        CreateSampler(CL_FALSE, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_NEAREST);

    size_t gws = 1;
    size_t lws = 1;
    cl_uint add_val = 5;
    cl_uint unused_val = 7;

    // Re-binding identical arguments before every enqueue should reuse
    // m_argument_values and descriptor sets without hitting MAX_INSTANCES.
    for (uint32_t i = 0; i < NUM_REBINDS; i++) {
        SetKernelArg(kernel, 0, buffer);
        SetKernelArg(kernel, 1, image);
        SetKernelArg(kernel, 2, sampler);
        SetKernelArg(kernel, 3, &add_val);
        SetKernelArg(kernel, 4, sizeof(cl_uint), nullptr);
        SetKernelArg(kernel, 5, &unused_val);
        // Invalid calls must not clone or consume descriptor sets either.
        EXPECT_EQ(clSetKernelArg(kernel, 3, 7, &add_val), CL_INVALID_ARG_SIZE);
        EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);
    }

    Finish();

    cl_uint result = 0;
    EnqueueReadBuffer(buffer, CL_TRUE, 0, sizeof(result), &result);
    cl_uint expected = NUM_REBINDS * (2u + add_val + CL_RGBA);
    EXPECT_EQ(result, expected);

    // Changing an argument value must still clone m_argument_values so earlier
    // enqueues preserve their values and distinct instances respect the limit.
    for (uint32_t i = 1; i <= MAX_INSTANCES; i++) {
        cl_uint val = 10 * i;
        SetKernelArg(kernel, 3, &val);
        EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);
        expected += 2u + val + CL_RGBA;
    }
    cl_uint overflow_val = 999;
    SetKernelArg(kernel, 3, &overflow_val);
    cl_int err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws,
                                        0, nullptr, nullptr);
    EXPECT_EQ(err, CL_OUT_OF_RESOURCES);

    Finish();

    EnqueueReadBuffer(buffer, CL_TRUE, 0, sizeof(result), &result);
    EXPECT_EQ(result, expected);
}

TEST_F(WithCommandQueue, EnqueueTooManyCommandsWithRetry) {

    // Make sure that we will have to retry
    static const unsigned NUM_INSTANCES =
        CLVK_CONFIG_GET(max_entry_points_instances);
    static const unsigned NUM_INSTANCES_RETRY = NUM_INSTANCES + 16;

    static const char* program_source = R"(
    kernel void test_simple(global uint* out, uint id)
    {
        out[id] = id;
    }
    )";

    auto cfg_force_descriptor_set_allocation_failure =
        CLVK_CONFIG_SCOPED_OVERRIDE(force_descriptor_set_allocation_failure,
                                    bool, true, true);
    auto cfg_enqueue_command_retry_sleep_us = CLVK_CONFIG_SCOPED_OVERRIDE(
        enqueue_command_retry_sleep_us, uint32_t, 100, true);
    auto cfg_early_flush_enabled =
        CLVK_CONFIG_SCOPED_OVERRIDE(early_flush_enabled, bool, false, true);

    // Create kernel
    auto kernel = CreateKernel(program_source, "test_simple");

    // Create buffer
    size_t buffer_size = NUM_INSTANCES_RETRY * sizeof(cl_uint);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);

    // Dispatch kernel
    size_t gws = 1;
    size_t lws = 1;

    SetKernelArg(kernel, 0, buffer);
    for (cl_uint i = 0; i < NUM_INSTANCES_RETRY; i++) {
        SetKernelArg(kernel, 1, &i);
        EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);
    }
    // Complete execution
    Finish();

    // Map the buffer
    auto data =
        EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0, buffer_size);

    // Check the expected result
    for (cl_uint i = 0; i < NUM_INSTANCES_RETRY; ++i) {
        EXPECT_EQ(data[i], static_cast<cl_uint>(i));
        if (data[i] != static_cast<cl_uint>(i)) {
            printf("Failed comparison at data[%u]: expected %u != got %u\n", i,
                   i, data[i]);
        }
    }

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, VkBeginCommandBufferError) {
    static const char* program_source = R"(
    kernel void test_simple() {}
    )";

    auto cfg = CLVK_CONFIG_SCOPED_OVERRIDE(force_cvk_command_buffer_begin_error,
                                           bool, true, true);
    auto kernel = CreateKernel(program_source, "test_simple");

    size_t gws = 1;
    size_t lws = 1;
    cl_int err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws,
                                        0, nullptr, nullptr);
    ASSERT_EQ(err, CL_OUT_OF_RESOURCES);
}

TEST_F(WithCommandQueue, VkEndCommandBufferError) {
    static const char* program_source = R"(
    kernel void test_simple() {}
    )";

    auto cfg = CLVK_CONFIG_SCOPED_OVERRIDE(force_cvk_command_buffer_end_error,
                                           bool, true, true);
    auto kernel = CreateKernel(program_source, "test_simple");

    auto user_event = CreateUserEvent();
    size_t gws = 1;
    size_t lws = 1;
    cl_int err =
        clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws, 1,
                               (const cl_event*)&user_event, nullptr);
    ASSERT_EQ(err, CL_OUT_OF_RESOURCES);
}
#endif

TEST_F(WithCommandQueue, SetKernelArgUnusedImageMetadataChange) {
    static const char* program_source = R"(
    kernel void test_unused_img_md(read_only image2d_t img, global uint* out)
    {
        uint idx = out[0];
        out[1 + idx * 2] = get_image_channel_order(img);
        out[2 + idx * 2] = get_image_channel_data_type(img);
        out[0] = idx + 1;
    }
    )";

    auto kernel = CreateKernel(program_source, "test_unused_img_md");

    cl_uint init_out[7] = {0, 0, 0, 0, 0, 0, 0};
    auto out_buf = CreateBuffer(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                sizeof(init_out), init_out);

    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, 1, 1, 1, 1, 0, 0, 0, 0, nullptr,
    };
    cl_image_format fmt1 = {CL_RGBA, CL_FLOAT};
    cl_image_format fmt2 = {CL_R, CL_UNSIGNED_INT8};
    auto img1 = CreateImage(CL_MEM_READ_ONLY, &fmt1, &desc);
    auto img2 = CreateImage(CL_MEM_READ_ONLY, &fmt2, &desc);

    size_t gws = 1;
    size_t lws = 1;

    // Gate the first enqueue on a user event so that m_argument_values stays
    // enqueued during the subsequent SetKernelArg calls even if early flush
    // triggers on devices with small command group limits.
    auto user_event = CreateUserEvent();
    cl_event wait_event = user_event;

    // Enqueue with img1, re-bind identical img1, then switch only the unused
    // image argument to img2 (different format) before releasing execution.
    SetKernelArg(kernel, 0, img1);
    SetKernelArg(kernel, 1, out_buf);
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws, 1, &wait_event,
                         nullptr);

    SetKernelArg(kernel, 0, img1);
    SetKernelArg(kernel, 1, out_buf);
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);

    SetKernelArg(kernel, 0, img2);
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);

    SetUserEventStatus(user_event, CL_COMPLETE);
    Finish();

    cl_uint out[7] = {};
    EnqueueReadBuffer(out_buf, CL_TRUE, 0, sizeof(out), out);
    EXPECT_EQ(out[0], 3u);
    EXPECT_EQ(out[1], static_cast<cl_uint>(CL_RGBA));
    EXPECT_EQ(out[2], static_cast<cl_uint>(CL_FLOAT));
    EXPECT_EQ(out[3], static_cast<cl_uint>(CL_RGBA));
    EXPECT_EQ(out[4], static_cast<cl_uint>(CL_FLOAT));
    EXPECT_EQ(out[5], static_cast<cl_uint>(CL_R));
    EXPECT_EQ(out[6], static_cast<cl_uint>(CL_UNSIGNED_INT8));
}
