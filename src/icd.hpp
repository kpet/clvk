// Copyright 2020 The clvk authors.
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

#pragma once

#include <cstddef>
#include <cstdint>

#include "cl_headers.hpp"

extern cl_icd_dispatch gDispatchTable;

enum class object_magic : uint32_t
{
    platform = 0x11223344U,
    device = 0x22334455U,
    context = 0x33445566U,
    command_queue = 0x44556677U,
    event = 0x55667788U,
    program = 0x66778899U,
    kernel = 0x778899AAU,
    memory_object = 0x8899AABBU,
    sampler = 0x99AABBCCU,
    semaphore = 0xAABBCCDDU,
};

namespace clvk {
struct icd_object {
    explicit icd_object(object_magic magic) : m_magic(magic) {}

    cl_icd_dispatch* m_dispatch = &gDispatchTable;
    object_magic m_magic;
};

static_assert(offsetof(icd_object, m_dispatch) == 0,
              "ICD dispatch table pointer must be at offset 0");

template <object_magic magic> struct typed_icd_object : icd_object {
    typed_icd_object() : icd_object(magic) {}
    bool is_valid() const {
        return m_dispatch == &gDispatchTable && m_magic == magic;
    }
};
} // namespace clvk

struct _cl_platform_id : clvk::typed_icd_object<object_magic::platform> {};
struct _cl_device_id : clvk::typed_icd_object<object_magic::device> {};
struct _cl_context : clvk::typed_icd_object<object_magic::context> {};
struct _cl_command_queue : clvk::typed_icd_object<object_magic::command_queue> {
};
struct _cl_program : clvk::typed_icd_object<object_magic::program> {};
struct _cl_kernel : clvk::typed_icd_object<object_magic::kernel> {};
struct _cl_mem : clvk::typed_icd_object<object_magic::memory_object> {};
struct _cl_sampler : clvk::typed_icd_object<object_magic::sampler> {};
struct _cl_event : clvk::typed_icd_object<object_magic::event> {};
struct _cl_semaphore_khr : clvk::typed_icd_object<object_magic::semaphore> {};
