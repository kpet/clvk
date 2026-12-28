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

static const size_t BUFFER_SIZE = 1024;
static const size_t LOCAL_SIZE = 2;

static const char* program_source = R"(
__kernel void test_lws(__global uint* out)
{
    size_t gid = get_global_id(0);
    out[gid] = get_local_id(0);
}
)";

TEST_F(WithCommandQueue, LWS) {
    // Create kernel
    auto kernel = CreateKernel(program_source, "test_lws");

    // Create buffer
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               BUFFER_SIZE, nullptr);

    // Dispatch kernel
    size_t gws = BUFFER_SIZE / sizeof(cl_uint);
    size_t lws = LOCAL_SIZE;

    SetKernelArg(kernel, 0, buffer);
    EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);

    // Complete execution
    Finish();

    // Map the buffer
    auto data = EnqueueMapBuffer<cl_uint>(buffer, CL_TRUE, CL_MAP_READ, 0,
                                          BUFFER_SIZE);

    // Check the expected result
    bool success = true;
    for (cl_uint i = 0; i < BUFFER_SIZE / sizeof(cl_uint); ++i) {
        if (data[i] != static_cast<cl_uint>(i % LOCAL_SIZE)) {
            printf("Failed comparison at data[%u]: expected %u != got %u\n", i,
                   i, data[i]);
            success = false;
        }
    }

    EXPECT_TRUE(success);

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, data);
    Finish();
}

TEST_F(WithCommandQueue, SuggestedLocalWorkSize) {
    REQUIRE_EXTENSION("cl_khr_suggested_local_work_size");
    auto get_suggested_lws =
        reinterpret_cast<clGetKernelSuggestedLocalWorkSizeKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(
                platform(), "clGetKernelSuggestedLocalWorkSizeKHR"));
    ASSERT_NE(get_suggested_lws, nullptr);

    size_t max_wi_sizes[3] = {0, 0, 0};
    GetDeviceInfo(CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(max_wi_sizes),
                  max_wi_sizes, nullptr);

    auto kernel = CreateKernel("kernel void empty() {}", "empty");

    size_t max_wg_size = 0;
    GetKernelWorkGroupInfo(kernel, CL_KERNEL_WORK_GROUP_SIZE,
                           sizeof(max_wg_size), &max_wg_size);

    struct TestCase {
        cl_uint dims;
        size_t gws[3];
        size_t min_total;
    };
    const TestCase cases[] = {
        {2, {16383, 4095, 1}, 43}, {3, {1023, 1023, 31}, 33},
        {2, {9, 5, 1}, 45},        {2, {1, 9, 1}, 9},
        {3, {2, 2, 3}, 12},        {3, {1, 1, 64}, 64},
        {3, {1, 1, 27}, 27},       {1, {131, 1, 1}, 1},
    };

    for (const auto& tc : cases) {
        size_t lws[3] = {0, 0, 0};
        ASSERT_CL_SUCCESS(
            get_suggested_lws(m_queue, kernel, tc.dims, nullptr, tc.gws, lws));
        size_t total = 1;
        for (cl_uint d = 0; d < tc.dims; ++d) {
            ASSERT_GE(lws[d], size_t{1});
            EXPECT_LE(lws[d], max_wi_sizes[d]);
            EXPECT_EQ(tc.gws[d] % lws[d], size_t{0});
            total *= lws[d];
        }
        EXPECT_LE(total, max_wg_size);
        if (tc.min_total <= max_wg_size) {
            EXPECT_GE(total, tc.min_total);
        }
    }
}
