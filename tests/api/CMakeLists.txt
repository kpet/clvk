# Copyright 2018 The clvk authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_gtest_executable(api_tests
    compiler.cpp
    dependencies.cpp
    enqueue.cpp
    external_memory.cpp
    images.cpp
    local_buffer.cpp
    main.cpp
    platform.cpp
    printf.cpp
    profiling.cpp
    shell_quote.cpp
    simple.cpp
    simple_image.cpp
    simple_ubo.cpp
    split_region.cpp
    subgroup_size.cpp
    workgroup.cpp
)

target_include_directories(api_tests SYSTEM BEFORE PRIVATE
    ${SPIRV_HEADERS_SOURCE_DIR}/include
    ${SPIRV_TOOLS_SOURCE_DIR}/include
)

target_link_libraries(api_tests SPIRV-Tools)

if (ANDROID)
  if (ANDROID_PLATFORM_LEVEL GREATER_EQUAL 26 OR
      (NOT DEFINED ANDROID_PLATFORM_LEVEL AND
       CMAKE_SYSTEM_VERSION GREATER_EQUAL 26))
    target_link_libraries(api_tests nativewindow)
  endif()
endif()

if (${CLVK_VULKAN_IMPLEMENTATION} STREQUAL swiftshader)
  add_definitions(-DUSING_SWIFTSHADER)
endif()

