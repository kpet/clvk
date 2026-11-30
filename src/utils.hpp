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

#pragma once

#include "log.hpp"

#include <cassert>
#include <cfenv>
#include <filesystem>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <vulkan/vulkan.h>

#ifndef _MSC_VER
#define CHECK_RETURN __attribute__((warn_unused_result))
#else
#define CHECK_RETURN
#endif

char* cvk_mkdtemp(std::string& tmpl);
int cvk_exec(const std::string& cmd, std::string* output = nullptr);
std::string shell_quote_token(const std::string& token);
void cvk_set_current_thread_name_if_supported(const std::string&);

#define CVK_VK_CHECK_INTERNAL(logfn, res, msg)                                 \
    do {                                                                       \
        if (res != VK_SUCCESS) {                                               \
            logfn(msg " : %s", vulkan_error_string(res));                      \
        }                                                                      \
    } while (0);

#define CVK_VK_CHECK_INTERNAL_RET(logfn, res, ret, msg)                        \
    do {                                                                       \
        if (res != VK_SUCCESS) {                                               \
            logfn(msg " : %s", vulkan_error_string(res));                      \
            return ret;                                                        \
        }                                                                      \
    } while (0);

#define CVK_VK_CHECK_FATAL(res, msg) CVK_VK_CHECK_INTERNAL(cvk_fatal, res, msg)
#define CVK_VK_CHECK_ERROR(res, msg) CVK_VK_CHECK_INTERNAL(cvk_error, res, msg)
#define CVK_VK_CHECK_ERROR_RET(res, ret, msg)                                  \
    CVK_VK_CHECK_INTERNAL_RET(cvk_error, res, ret, msg)

#define CVK_ASSERT(cond) assert(cond)

#define UNUSED(X) ((void)(X))

#define ARRAY_SIZE(X) (sizeof(X) / sizeof(X[0]))

static inline void* pointer_offset(const void* ptr, size_t offset) {
    auto ptrint = reinterpret_cast<uintptr_t>(ptr);
    return reinterpret_cast<void*>(ptrint + offset);
}

template <typename T> static inline T ceil_div(T num, T divisor) {
    CVK_ASSERT(divisor != 0);
    return num / divisor + (num % divisor != 0);
}

static inline uint32_t round_up(uint32_t num, uint32_t multiple) {
    CVK_ASSERT(multiple != 0);
    return ceil_div(num, multiple) * multiple;
}

// Return the hex string representation of `bytes`.
static inline std::string to_hex_string(const uint8_t* bytes, uint32_t len) {
    const char chars[] = "0123456789abcdef";
    std::string str = "";
    for (uint32_t i = 0; i < len; i++) {
        str += *(chars + (bytes[i] >> 4));
        str += *(chars + (bytes[i] & 0xF));
    }
    return str;
}

static inline std::string append_paths(const std::string& prefix,
                                       const std::string& suffix) {
    return (std::filesystem::path{prefix} / std::filesystem::path{suffix})
        .string();
}

static inline std::string join(const char deliminator,
                               const std::vector<std::string>& strings) {
    std::string delim, joined_strings;
    for (const auto& string : strings) {
        joined_strings += delim + string;
        delim = deliminator;
    }
    return joined_strings;
}

// Temporarily sets the thread's floating-point rounding mode to `mode` if it
// differs from the current mode, and restores the previous mode on destruction.
class cvk_scoped_rounding_mode {
public:
    explicit cvk_scoped_rounding_mode(int mode) {
        int prev_mode = std::fegetround();
        if (prev_mode < 0) {
            cvk_warn("Could not get current floating-point rounding mode");
            return;
        }
        if (prev_mode == mode) {
            return;
        }
        if (std::fesetround(mode) != 0) {
            cvk_warn("Could not set floating-point rounding mode to %d", mode);
            return;
        }
        m_prev_mode = prev_mode;
    }

    ~cvk_scoped_rounding_mode() {
        if (m_prev_mode.has_value()) {
            if (std::fesetround(*m_prev_mode) != 0) {
                cvk_warn("Could not restore floating-point rounding mode to %d",
                         *m_prev_mode);
            }
        }
    }

private:
    std::optional<int> m_prev_mode;
};
