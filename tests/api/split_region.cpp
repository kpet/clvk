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

#ifdef CLVK_UNIT_TESTING_ENABLED

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "testcl.hpp"

#include "unit.hpp"
#include "utils.hpp"

static bool check(const cl_int* src, const cl_int* dst, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        if (src[i] != dst[i]) {
            return false;
        }
    }
    return true;
}

TEST_F(WithCommandQueue, SplitRegion) {
    static const char* source = R"(
      kernel void test(global int *src, global int* dst) {
        size_t gidx = get_global_id(0);
        size_t gidy = get_global_id(1);
        size_t gidz = get_global_id(2);
        size_t xsize = get_global_size(0);
        size_t ysize = get_global_size(1);

        size_t gid = gidx + xsize * (gidy + ysize * gidz);

        dst[gid] = src[gid];
      }
    )";

    clvk_override_device_max_compute_work_group_count(gDevice, 4, 4, 4);

    const size_t max_dim_size = 24;
    const size_t max_nb_elems = max_dim_size * max_dim_size * max_dim_size;
    const size_t buffer_size = max_nb_elems * sizeof(cl_int);

    cl_int src_buf[max_nb_elems], dst_buf[max_nb_elems];

    auto program = CreateAndBuildProgram(source, "-cl-std=CL3.0");
    auto src = CreateBuffer(CL_MEM_READ_ONLY, buffer_size);
    auto dst = CreateBuffer(CL_MEM_WRITE_ONLY, buffer_size);

    auto kernel = CreateKernel(program, "test");
    SetKernelArg(kernel, 0, src);
    SetKernelArg(kernel, 1, dst);

    const size_t scenarii[][3] = {
        {10, 12, 11}, {16, 12, 14}, {16, 16, 13}, {16, 16, 16}, {20, 16, 16},
        {19, 22, 16}, {21, 20, 18}, {23, 13, 10}, {23, 24, 12}, {22, 16, 11},
    };
    const int permutations[][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                   {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int scenario = 0; scenario < ARRAY_SIZE(scenarii); ++scenario) {
        const size_t* sc = scenarii[scenario];
        size_t nb_elems = sc[0] * sc[1] * sc[2];
        ASSERT_TRUE(sc[0] <= max_dim_size && sc[1] <= max_dim_size &&
                    sc[2] <= max_dim_size);

        for (int perm = 0; perm < ARRAY_SIZE(permutations); ++perm) {
            size_t gid[3] = {sc[permutations[perm][0]],
                             sc[permutations[perm][1]],
                             sc[permutations[perm][2]]};

            for (int elem = 0; elem < nb_elems; ++elem) {
                src_buf[elem] = elem + (scenario << 16) + (perm << 24);
            }

            EnqueueWriteBuffer(src, true, 0, buffer_size, src_buf);

            const size_t lid[] = {3, 3, 3};
            EnqueueNDRangeKernel(kernel, 3, nullptr, gid, lid);

            EnqueueReadBuffer(dst, true, 0, buffer_size, dst_buf);

            bool status = check(src_buf, dst_buf, nb_elems);
            if (!status) {
                clvk_restore_device_properties(gDevice);
            }
            ASSERT_TRUE(status);
        }
    }
    clvk_restore_device_properties(gDevice);
}

class SplitRegionByDefaultTest : public WithCommandQueue {
protected:
    static constexpr const char* kCopySource = R"(
      kernel void test(global int *src, global int *dst) {
        size_t gid = get_global_id(0);
        dst[gid] = src[gid];
      }
    )";
    static constexpr size_t kNumElems = 10;
    static constexpr size_t kBufferSize = kNumElems * sizeof(cl_int);
    static constexpr size_t kUniformLws = 1;
    static constexpr size_t kNonUniformLws = 3;

    void SetUp() override {
        WithCommandQueue::SetUp();
#ifndef COMPILER_AVAILABLE
        return;
#else
        if (HasFatalFailure()) {
            return;
        }
        clvk_override_device_max_compute_work_group_count(gDevice, 4, 4, 4);
        m_device_overridden = true;
        for (size_t i = 0; i < kNumElems; ++i) {
            m_src_buf[i] = static_cast<cl_int>(i + 1);
        }
        m_src = CreateBuffer(CL_MEM_READ_ONLY, kBufferSize).release();
        m_dst = CreateBuffer(CL_MEM_WRITE_ONLY, kBufferSize).release();
        EnqueueWriteBuffer(m_src, true, 0, kBufferSize, m_src_buf);
#endif
    }

    void TearDown() override {
        if (m_dst != nullptr) {
            ASSERT_CL_SUCCESS(clReleaseMemObject(m_dst));
        }
        if (m_src != nullptr) {
            ASSERT_CL_SUCCESS(clReleaseMemObject(m_src));
        }
        if (m_device_overridden) {
            clvk_restore_device_properties(gDevice);
        }
        WithCommandQueue::TearDown();
    }

    cl_int EnqueueCopy(cl_program program, size_t lws) {
        auto kernel = CreateKernel(program, "test");
        SetKernelArg(kernel, 0, m_src);
        SetKernelArg(kernel, 1, m_dst);
        const size_t gws = kNumElems;
        return clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &gws, &lws,
                                      0, nullptr, nullptr);
    }

    void ExpectCopySuccess(cl_program program, size_t lws) {
        cl_int dst_buf[kNumElems] = {};
        EnqueueWriteBuffer(m_dst, true, 0, kBufferSize, dst_buf);
        ASSERT_CL_SUCCESS(EnqueueCopy(program, lws));
        EnqueueReadBuffer(m_dst, true, 0, kBufferSize, dst_buf);
        ASSERT_TRUE(check(m_src_buf, dst_buf, kNumElems));
    }

    void ExpectDispatchBehavior(cl_program program, bool expect_uniform_ok,
                                bool expect_non_uniform_ok) {
        if (expect_non_uniform_ok) {
            ExpectCopySuccess(program, kNonUniformLws);
        } else {
            ASSERT_EQ(EnqueueCopy(program, kNonUniformLws),
                      CL_INVALID_WORK_GROUP_SIZE);
        }
        if (expect_uniform_ok) {
            ExpectCopySuccess(program, kUniformLws);
        } else {
            ASSERT_EQ(EnqueueCopy(program, kUniformLws),
                      CL_INVALID_WORK_GROUP_SIZE);
        }
    }

    std::vector<uint8_t>
    ExtractRawSpirv(const std::vector<uint8_t>& clvk_binary) {
        const uint8_t spirv_magic[4] = {0x03, 0x02, 0x23, 0x07};
        EXPECT_GE(clvk_binary.size(), 4u);
        if (clvk_binary.size() < 4u) {
            return {};
        }
        auto it = std::search(clvk_binary.begin() + 4, clvk_binary.end(),
                              spirv_magic, spirv_magic + 4);
        EXPECT_NE(it, clvk_binary.end());
        if (it == clvk_binary.end()) {
            return {};
        }
        return std::vector<uint8_t>(it, clvk_binary.end());
    }

    bool m_device_overridden = false;
    cl_int m_src_buf[kNumElems] = {};
    cl_mem m_src = nullptr;
    cl_mem m_dst = nullptr;
};

TEST_F(SplitRegionByDefaultTest, SplitRegionByDefault) {
    auto cfg_off =
        CLVK_CONFIG_SCOPED_OVERRIDE(split_region_by_default, bool, false, true);

    // Without split_region_by_default, an OpenCL C 1.2 program rejects both
    // oversized uniform and non-uniform dispatches.
    auto default_prog = CreateAndBuildProgram(kCopySource);
    ExpectDispatchBehavior(default_prog, /*expect_uniform_ok=*/false,
                           /*expect_non_uniform_ok=*/false);

    // Explicit -cl-arm-non-uniform-work-group-size enables both uniform
    // splitting and non-uniform dispatches even when split_region_by_default is
    // false.
    auto arm_prog = CreateAndBuildProgram(
        kCopySource, "-cl-arm-non-uniform-work-group-size");
    ExpectDispatchBehavior(arm_prog, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/true);

    auto cfg_on =
        CLVK_CONFIG_SCOPED_OVERRIDE(split_region_by_default, bool, true, true);

    // With split_region_by_default, OpenCL C 1.2 uniform dispatches can be
    // split across maxComputeWorkGroupCount, while non-uniform dispatches are
    // still rejected.
    auto split_prog = CreateAndBuildProgram(kCopySource);
    ExpectDispatchBehavior(split_prog, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/false);

    // Explicit -cl-uniform-work-group-size disables both region splitting and
    // non-uniform work-group sizes.
    auto forced_uniform_prog = CreateAndBuildProgram(
        kCopySource, "-cl-std=CL3.0 -cl-uniform-work-group-size");
    ExpectDispatchBehavior(forced_uniform_prog, /*expect_uniform_ok=*/false,
                           /*expect_non_uniform_ok=*/false);
}

TEST_F(SplitRegionByDefaultTest, SplitRegionByDefaultBinary) {
    auto cfg_off =
        CLVK_CONFIG_SCOPED_OVERRIDE(split_region_by_default, bool, false, true);

    auto no_split_program = CreateAndBuildProgram(kCopySource);
    auto no_split_binary = GetProgramBinary(no_split_program);

    auto arm_non_uniform_program = CreateAndBuildProgram(
        kCopySource, "-cl-arm-non-uniform-work-group-size");
    auto arm_non_uniform_binary = GetProgramBinary(arm_non_uniform_program);

    auto cl3_program = CreateAndBuildProgram(kCopySource, "-cl-std=CL3.0");
    auto cl3_binary = GetProgramBinary(cl3_program);

    auto bitcode_program = CreateProgram(kCopySource);
    CompileProgram(bitcode_program);
    auto bitcode_binary = GetProgramBinary(bitcode_program);

    std::vector<uint8_t> split_binary;
    std::vector<uint8_t> forced_uniform_binary;
    {
        auto cfg_on = CLVK_CONFIG_SCOPED_OVERRIDE(split_region_by_default, bool,
                                                  true, true);
        auto split_program = CreateAndBuildProgram(kCopySource);
        split_binary = GetProgramBinary(split_program);

        auto forced_uniform_program = CreateAndBuildProgram(
            kCopySource, "-cl-std=CL3.0 -cl-uniform-work-group-size");
        forced_uniform_binary = GetProgramBinary(forced_uniform_program);
    }

    auto no_split_raw_spirv = ExtractRawSpirv(no_split_binary);
    auto cl3_raw_spirv = ExtractRawSpirv(cl3_binary);

    // Enabling split_region_by_default after compilation must not split an
    // existing program, a reloaded executable binary, or a raw SPIR-V binary
    // compiled without region-offset push constants, while reloaded LLVM
    // bitcode is compiled to SPIR-V during build so split_region_by_default
    // applies.
    {
        auto cfg_on = CLVK_CONFIG_SCOPED_OVERRIDE(split_region_by_default, bool,
                                                  true, true);

        ExpectDispatchBehavior(no_split_program, /*expect_uniform_ok=*/false,
                               /*expect_non_uniform_ok=*/false);

        auto reloaded_no_split =
            CreateAndBuildProgramWithBinary(no_split_binary);
        ExpectDispatchBehavior(reloaded_no_split, /*expect_uniform_ok=*/false,
                               /*expect_non_uniform_ok=*/false);

        auto reloaded_raw_no_split =
            CreateAndBuildProgramWithBinary(no_split_raw_spirv);
        ExpectDispatchBehavior(reloaded_raw_no_split,
                               /*expect_uniform_ok=*/false,
                               /*expect_non_uniform_ok=*/false);

        auto reloaded_bitcode = CreateAndBuildProgramWithBinary(bitcode_binary);
        ExpectDispatchBehavior(reloaded_bitcode, /*expect_uniform_ok=*/true,
                               /*expect_non_uniform_ok=*/false);
    }

    // Reloaded executables retain their compile-time split and non-uniform
    // capabilities regardless of ambient split_region_by_default or post-reload
    // build options.
    auto reloaded_split = CreateAndBuildProgramWithBinary(split_binary);
    ExpectDispatchBehavior(reloaded_split, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/false);

    auto reloaded_split_cl2 =
        CreateAndBuildProgramWithBinary(split_binary, "-cl-std=CL2.0");
    ExpectDispatchBehavior(reloaded_split_cl2, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/false);

    auto reloaded_arm = CreateAndBuildProgramWithBinary(arm_non_uniform_binary);
    ExpectDispatchBehavior(reloaded_arm, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/true);

    auto reloaded_cl3_uniform_opt = CreateAndBuildProgramWithBinary(
        cl3_binary, "-cl-uniform-work-group-size");
    ExpectDispatchBehavior(reloaded_cl3_uniform_opt, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/true);

    auto reloaded_forced_uniform =
        CreateAndBuildProgramWithBinary(forced_uniform_binary);
    ExpectDispatchBehavior(reloaded_forced_uniform, /*expect_uniform_ok=*/false,
                           /*expect_non_uniform_ok=*/false);

    // Raw SPIR-V compiled with region offsets supports uniform splitting by
    // reflection, enables non-uniform dispatches with matching build options,
    // and respects -cl-uniform-work-group-size.
    auto reloaded_raw_cl3 =
        CreateAndBuildProgramWithBinary(cl3_raw_spirv, "-cl-std=CL3.0");
    ExpectDispatchBehavior(reloaded_raw_cl3, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/true);

    auto reloaded_raw_cl3_no_opts =
        CreateAndBuildProgramWithBinary(cl3_raw_spirv);
    ExpectDispatchBehavior(reloaded_raw_cl3_no_opts, /*expect_uniform_ok=*/true,
                           /*expect_non_uniform_ok=*/false);

    auto reloaded_raw_cl3_uniform = CreateAndBuildProgramWithBinary(
        cl3_raw_spirv, "-cl-uniform-work-group-size");
    ExpectDispatchBehavior(reloaded_raw_cl3_uniform,
                           /*expect_uniform_ok=*/false,
                           /*expect_non_uniform_ok=*/false);

    // Raw SPIR-V without region-offset push constants must reject both uniform
    // splitting and non-uniform dispatches even when built with non-uniform
    // options.
    auto reloaded_raw_no_split_cl3 =
        CreateAndBuildProgramWithBinary(no_split_raw_spirv, "-cl-std=CL3.0");
    ExpectDispatchBehavior(reloaded_raw_no_split_cl3,
                           /*expect_uniform_ok=*/false,
                           /*expect_non_uniform_ok=*/false);

    auto reloaded_raw_no_split_arm = CreateAndBuildProgramWithBinary(
        no_split_raw_spirv, "-cl-arm-non-uniform-work-group-size");
    ExpectDispatchBehavior(reloaded_raw_no_split_arm,
                           /*expect_uniform_ok=*/false,
                           /*expect_non_uniform_ok=*/false);

    // An incompatible version 2 clvk binary must fail with CL_INVALID_BINARY at
    // creation instead of falling through to the raw SPIR-V loader.
    {
        const uint32_t v2_header[4] = {
            0x6B766C63u,
            2u,
            CL_PROGRAM_BINARY_TYPE_EXECUTABLE,
            0u,
        };
        std::vector<uint8_t> v2_binary(sizeof(v2_header) +
                                       no_split_raw_spirv.size());
        memcpy(v2_binary.data(), v2_header, sizeof(v2_header));
        memcpy(v2_binary.data() + sizeof(v2_header), no_split_raw_spirv.data(),
               no_split_raw_spirv.size());

        const size_t size = v2_binary.size();
        const unsigned char* data = v2_binary.data();
        cl_int binary_status = CL_SUCCESS;
        cl_int err = CL_SUCCESS;
        holder<cl_program> prog(clCreateProgramWithBinary(
            m_context, 1, &gDevice, &size, &data, &binary_status, &err));
        ASSERT_EQ(static_cast<cl_program>(prog), nullptr);
        ASSERT_EQ(err, CL_INVALID_BINARY);
        ASSERT_EQ(binary_status, CL_INVALID_BINARY);
    }
}

TEST_F(SplitRegionByDefaultTest, SplitRegionByDefaultIL) {
    REQUIRE_EXTENSION("cl_khr_il_program");
    auto cfg_off =
        CLVK_CONFIG_SCOPED_OVERRIDE(split_region_by_default, bool, false, true);

    cl_uint address_bits = 0;
    GetDeviceInfo(CL_DEVICE_ADDRESS_BITS, sizeof(address_bits), &address_bits,
                  nullptr);
    std::string addressing_model =
        (address_bits == 64) ? "Physical64" : "Physical32";
    std::string spirv = R"(
               OpCapability Addresses
               OpCapability Kernel
               OpMemoryModel )" +
                        addressing_model + R"( OpenCL
               OpEntryPoint Kernel %1 "write_kernel"
       %uint = OpTypeInt 32 0
    %uint_42 = OpConstant %uint 42
       %void = OpTypeVoid
%_ptr_CrossWorkgroup_uint = OpTypePointer CrossWorkgroup %uint
          %6 = OpTypeFunction %void %_ptr_CrossWorkgroup_uint
          %1 = OpFunction %void None %6
          %7 = OpFunctionParameter %_ptr_CrossWorkgroup_uint
          %8 = OpLabel
               OpStore %7 %uint_42 Aligned 4
               OpReturn
               OpFunctionEnd
    )";

    auto out = CreateBuffer(CL_MEM_WRITE_ONLY, sizeof(cl_uint));
    auto expect_write_ok = [&](cl_program program, size_t lws) {
        cl_uint result = 0;
        EnqueueWriteBuffer(out, CL_BLOCKING, 0, sizeof(result), &result);
        auto kernel = CreateKernel(program, "write_kernel");
        SetKernelArg(kernel, 0, out);
        const size_t gws = kNumElems;
        EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, &lws);
        EnqueueReadBuffer(out, CL_BLOCKING, 0, sizeof(result), &result);
        ASSERT_EQ(result, 42u);
    };

    auto il_program = CreateProgramWithIL(spirv);
    BuildProgram(il_program);
    expect_write_ok(il_program, kNonUniformLws);
    expect_write_ok(il_program, kUniformLws);

    // Reloading an executable built from SPIR-V IL retains both region
    // splitting and non-uniform work-group support.
    auto il_binary = GetProgramBinary(il_program);
    auto reloaded = CreateAndBuildProgramWithBinary(il_binary);
    expect_write_ok(reloaded, kNonUniformLws);
    expect_write_ok(reloaded, kUniformLws);
}

#endif
