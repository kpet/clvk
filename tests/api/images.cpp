// Copyright 2019 The clvk authors.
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

#define CL_USE_DEPRECATED_OPENCL_1_1_APIS

#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <type_traits>

#include "testcl.hpp"
#include "utils.hpp"

TEST_F(WithContext, CreateImageLegacy) {
    cl_image_format format = {CL_RGBA, CL_UNORM_INT8};

    size_t width = 97, height = 135, depth = 7;
    size_t row_pitch = 128, slice_pitch = row_pitch * height;

    cl_int err;

    // Create 2D image
    auto im2d = clCreateImage2D(m_context, CL_MEM_READ_WRITE, &format, width,
                                height, row_pitch, nullptr, &err);
    ASSERT_CL_SUCCESS(err);

    size_t qval;
    cl_image_format qfmt;

    // Query its properties
    GetImageInfo(im2d, CL_IMAGE_WIDTH, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, width);
    GetImageInfo(im2d, CL_IMAGE_HEIGHT, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, height);
    GetImageInfo(im2d, CL_IMAGE_ROW_PITCH, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, row_pitch);
    GetImageInfo(im2d, CL_IMAGE_FORMAT, sizeof(qfmt), &qfmt, nullptr);
    EXPECT_EQ(qfmt.image_channel_order, format.image_channel_order);
    EXPECT_EQ(qfmt.image_channel_data_type, format.image_channel_data_type);

    cl_mem_object_type qtype;
    GetMemObjectInfo(im2d, CL_MEM_TYPE, sizeof(qtype), &qtype, nullptr);
    EXPECT_EQ(qtype, CL_MEM_OBJECT_IMAGE2D);

    // Do the same for 3D images
    auto im3d =
        clCreateImage3D(m_context, CL_MEM_READ_WRITE, &format, width, height,
                        depth, row_pitch, slice_pitch, nullptr, &err);
    ASSERT_CL_SUCCESS(err);
    GetImageInfo(im3d, CL_IMAGE_WIDTH, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, width);
    GetImageInfo(im3d, CL_IMAGE_HEIGHT, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, height);
    GetImageInfo(im3d, CL_IMAGE_DEPTH, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, depth);
    GetImageInfo(im3d, CL_IMAGE_ROW_PITCH, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, row_pitch);
    GetImageInfo(im3d, CL_IMAGE_SLICE_PITCH, sizeof(qval), &qval, nullptr);
    EXPECT_EQ(qval, slice_pitch);
    GetImageInfo(im3d, CL_IMAGE_FORMAT, sizeof(qfmt), &qfmt, nullptr);
    EXPECT_EQ(qfmt.image_channel_order, format.image_channel_order);
    EXPECT_EQ(qfmt.image_channel_data_type, format.image_channel_data_type);

    GetMemObjectInfo(im3d, CL_MEM_TYPE, sizeof(qtype), &qtype, nullptr);
    EXPECT_EQ(qtype, CL_MEM_OBJECT_IMAGE3D);

    clReleaseMemObject(im2d);
    clReleaseMemObject(im3d);
}

TEST_F(WithContext, Issue303LuminanceImageFormats) {
    auto format = cl_image_format{CL_LUMINANCE, CL_FLOAT};
    uint32_t W = 55, H = 43;
    auto image_desc = cl_image_desc{
        CL_MEM_OBJECT_IMAGE2D, (size_t)W, (size_t)H, 1, 1, 0, 0, 0, 0, NULL};
    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &image_desc, NULL);
}

TEST_F(WithCommandQueue, BasicImageMapUnmap) {
    const size_t IMAGE_WIDTH = 97;
    const size_t IMAGE_HEIGHT = 13;

    // Create an image
    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, // image_type
        IMAGE_WIDTH,           // image_width
        IMAGE_HEIGHT,          // image_height
        1,                     // image_depth
        1,                     // image_array_size
        0,                     // image_row_pitch
        0,                     // image_slice_pitch
        0,                     // num_mip_levels
        0,                     // num_samples
        nullptr,               // buffer
    };
    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    // Map it
    size_t origin[3] = {0, 0, 0};
    size_t region[3] = {IMAGE_WIDTH, IMAGE_HEIGHT, 1};
    size_t row_pitch;
    auto data = EnqueueMapImage<cl_float4>(image, CL_BLOCKING,
                                           CL_MAP_WRITE_INVALIDATE_REGION,
                                           origin, region, &row_pitch, nullptr);
    size_t row_pitch_pixels = row_pitch / sizeof(cl_float4);
    // Fill with pattern
    for (auto row = 0u; row < IMAGE_HEIGHT; row++) {
        for (auto pix = 0u; pix < IMAGE_WIDTH; pix++) {
            data[row * row_pitch_pixels + pix] = {1.0f, 2.0f, 3.0f, 4.0f};
        }
    }

    // Unmap
    EnqueueUnmapMemObject(image, data);
    Finish();

    // Create a sampler
    auto sampler = CreateSampler(CL_FALSE, CL_ADDRESS_CLAMP, CL_FILTER_NEAREST);

    // Create a buffer
    auto buffer_size = IMAGE_HEIGHT * IMAGE_WIDTH * sizeof(cl_float4);
    auto buffer = CreateBuffer(CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                               buffer_size, nullptr);

    // Enqueue kernel to copy to a buffer
    static const char* source = R"(
    kernel void copy(image2d_t read_only img, sampler_t sampler, uint row_pitch, global float4 *buffer)
{
    uint x = get_global_id(0);
    uint y = get_global_id(1);
    int2 coord = {(int)x, (int)y};
    float4 color = read_imagef(img, sampler, coord);
    buffer[(y * row_pitch) + x] = color;
}
)";

    auto kernel = CreateKernel(source, "copy");
    SetKernelArg(kernel, 0, image);
    SetKernelArg(kernel, 1, sampler);
    cl_uint row_pitch_pixels_buffer = IMAGE_WIDTH;
    SetKernelArg(kernel, 2, sizeof(cl_uint), &row_pitch_pixels_buffer);
    SetKernelArg(kernel, 3, buffer);

    size_t gws[3] = {IMAGE_WIDTH, IMAGE_HEIGHT, 0};
    size_t lws[3] = {1, 1, 1};

    EnqueueNDRangeKernel(kernel, 2, nullptr, gws, lws);

    // Map the buffer
    auto bdata = EnqueueMapBuffer<cl_float4>(buffer, CL_TRUE, CL_MAP_READ, 0,
                                             buffer_size);

    // Verify the content
    bool success = true;
    for (cl_uint i = 0; i < IMAGE_HEIGHT * IMAGE_WIDTH; ++i) {
        auto val = bdata[i];
        if ((val.x != 1.0f) || (val.y != 2.0f) || (val.z != 3.0f) ||
            (val.w != 4.0f)) {
            printf("Failed comparison at data[%d]: "
                   "expected {1.0,2.0,3.0,4.0} but got {%f,%f,%f,%f}\n",
                   i, val.x, val.y, val.z, val.w);
            success = false;
        }
    }
    EXPECT_TRUE(success);

    // Unmap the buffer
    EnqueueUnmapMemObject(buffer, bdata);
    Finish();
}

TEST_F(WithCommandQueue, ImageReadMappingCantChangeImage) {
    // Create image
    const size_t IMAGE_WIDTH = 97;
    const size_t IMAGE_HEIGHT = 13;

    cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, // image_type
        IMAGE_WIDTH,           // image_width
        IMAGE_HEIGHT,          // image_height
        1,                     // image_depth
        1,                     // image_array_size
        0,                     // image_row_pitch
        0,                     // image_slice_pitch
        0,                     // num_mip_levels
        0,                     // num_samples
        nullptr,               // buffer
    };
    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    // Init with pattern
    size_t origin[3] = {0, 0, 0};
    size_t region[3] = {IMAGE_WIDTH, IMAGE_HEIGHT, 1};
    const cl_uchar fill_value = 0xAB;
    size_t row_pitch;
    auto data = EnqueueMapImage<cl_uchar>(image, CL_BLOCKING,
                                          CL_MAP_WRITE_INVALIDATE_REGION,
                                          origin, region, &row_pitch, nullptr);
    size_t row_pitch_pixels = row_pitch / sizeof(int8_t);

    for (auto row = 0u; row < IMAGE_HEIGHT; row++) {
        for (auto pix = 0u; pix < IMAGE_WIDTH; pix++) {
            data[row * row_pitch_pixels + pix] = fill_value;
        }
    }

    EnqueueUnmapMemObject(image, data);
    Finish();

    // Map for reading a region
    data = EnqueueMapImage<cl_uchar>(image, CL_BLOCKING, CL_MAP_READ, origin,
                                     region, &row_pitch, nullptr);
    // Change pattern
    for (auto row = 0u; row < IMAGE_HEIGHT; row++) {
        for (auto pix = 0u; pix < IMAGE_WIDTH; pix++) {
            data[row * row_pitch_pixels + pix] = fill_value + pix;
        }
    }

    // Unmap
    EnqueueUnmapMemObject(image, data);
    Finish();

    // Map again
    data = EnqueueMapImage<cl_uchar>(image, CL_BLOCKING, CL_MAP_READ, origin,
                                     region, &row_pitch, nullptr);

    // Check the new pattern isn't in the image
    bool success = true;
    for (cl_uint i = 0; i < IMAGE_HEIGHT * IMAGE_WIDTH; ++i) {
        auto val = data[i];
        if (val != fill_value) {
            success = false;
        }
    }
    EXPECT_TRUE(success);

    EnqueueUnmapMemObject(image, data);
    Finish();
}

TEST_F(WithCommandQueue, ImageWriteInvalidateMappingDoesntCopyImageContent) {
    // Create an image
    const size_t IMAGE_WIDTH = 97;
    const size_t IMAGE_HEIGHT = 13;

    const cl_uchar fill_value = 0x42;
    cl_uchar host_data[IMAGE_WIDTH * IMAGE_HEIGHT];
    for (auto row = 0u; row < IMAGE_HEIGHT; row++) {
        for (auto pix = 0u; pix < IMAGE_WIDTH; pix++) {
            host_data[row * IMAGE_HEIGHT + pix] = fill_value;
        }
    }

    cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, // image_type
        IMAGE_WIDTH,           // image_width
        IMAGE_HEIGHT,          // image_height
        1,                     // image_depth
        1,                     // image_array_size
        0,                     // image_row_pitch
        0,                     // image_slice_pitch
        0,                     // num_mip_levels
        0,                     // num_samples
        nullptr,               // buffer
    };
    auto image = CreateImage(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, &format,
                             &desc, host_data);

    size_t origin[3] = {0, 0, 0};
    size_t region[3] = {IMAGE_WIDTH, IMAGE_HEIGHT, 1};
    cl_uchar* data;
    size_t row_pitch;

    // Map with CL_MAP_WRITE_INVALIDATE_REGION
    data = EnqueueMapImage<cl_uchar>(image, CL_BLOCKING,
                                     CL_MAP_WRITE_INVALIDATE_REGION, origin,
                                     region, &row_pitch, nullptr);

    // Check the pattern isn't visible
    bool success = false;
    for (cl_uint i = 0; i < IMAGE_HEIGHT * IMAGE_WIDTH; ++i) {
        auto val = data[i];
        if (val != fill_value) {
            success = true;
            break;
        }
    }
    EXPECT_TRUE(success);

    EnqueueUnmapMemObject(image, data);
    Finish();
}

TEST_F(WithCommandQueue, ImageWriteOffset) {
    // Create a 2D image.
    const size_t IMAGE_WIDTH = 16;
    const size_t IMAGE_HEIGHT = 16;

    // This is the full image (used for initial fill and final read back).
    size_t full_origin[3] = {0, 0, 0};
    size_t full_region[3] = {IMAGE_WIDTH, IMAGE_HEIGHT, 1};

    // We are going to write to this region.
    size_t write_origin[3] = {IMAGE_WIDTH / 4, IMAGE_HEIGHT / 4, 0};
    size_t write_region[3] = {IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2, 1};

    cl_uchar fill_value = 0xFF;
    std::vector<cl_uchar> write_data(write_region[0] * write_region[1], 0);
    std::vector<cl_uchar> read_data(IMAGE_WIDTH * IMAGE_HEIGHT, 0);

    // Fill the source data.
    for (int y = 0; y < write_region[1]; y++) {
        for (int x = 0; x < write_region[0]; x++) {
            write_data[x + y * write_region[0]] = x + y * write_region[0];
        }
    }

    cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, // image_type
        IMAGE_WIDTH,           // image_width
        IMAGE_HEIGHT,          // image_height
        1,                     // image_depth
        1,                     // image_array_size
        0,                     // image_row_pitch
        0,                     // image_slice_pitch
        0,                     // num_mip_levels
        0,                     // num_samples
        nullptr,               // buffer
    };
    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc, nullptr);

    // Fill the image.
    {
        cl_uint pattern[4] = {fill_value, fill_value, fill_value, fill_value};
        EnqueueFillImage(image, &pattern, full_origin, full_region);
        Finish();
    }

    // Write data to subsection of the image.
    {
        EnqueueWriteImage(image, CL_FALSE, write_origin, write_region, 0, 0,
                          write_data.data());
        Finish();
    }

    // Read the data back from the image.
    {
        EnqueueReadImage(image, CL_FALSE, full_origin, full_region, 0, 0,
                         read_data.data());
        Finish();
    }

    // Returns true if (x, y) is inside the target write region.
    auto in_target = [&](int x, int y) {
        return x >= write_origin[0] && x < write_origin[0] + write_region[0] &&
               y >= write_origin[1] && y < write_origin[1] + write_region[1];
    };

    // Check that we got the correct values.
    bool success = true;

    // Outside the target write region should match the initial fill_value.
    for (int y = 0; y < IMAGE_HEIGHT; ++y) {
        for (int x = 0; x < IMAGE_WIDTH; ++x) {
            cl_uchar val = read_data[x + y * IMAGE_WIDTH];
            if (in_target(x, y)) {
                continue;
            }
            if (val != fill_value) {
                printf("Failed comparison at (%d,%d): expected %d but got %d\n",
                       x, y, fill_value, val);
                success = false;
            }
        }
    }

    // Inside the target write region should be the same as `write_data`.
    for (int y = 0; y < write_region[1]; ++y) {
        for (int x = 0; x < write_region[0]; ++x) {
            cl_uchar val = read_data[(x + write_origin[0]) +
                                     (y + write_origin[1]) * IMAGE_WIDTH];
            cl_uchar ref = write_data[x + y * write_region[0]];
            if (val != ref) {
                printf("Failed comparison at (%d,%d): expected %d but got "
                       "%d\n",
                       x, y, ref, val);
                success = false;
            }
        }
    }

    EXPECT_TRUE(success);
}

TEST_F(WithContext, Image1DBuffer) {
    const size_t IMAGE_WIDTH = 128;

    auto buffer_size = IMAGE_WIDTH * sizeof(cl_float4);
    auto buffer = CreateBuffer(CL_MEM_READ_WRITE, buffer_size, nullptr);

    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE1D_BUFFER, // image_type
        IMAGE_WIDTH,                  // image_width
        1,                            // image_height
        1,                            // image_depth
        1,                            // image_array_size
        0,                            // image_row_pitch
        0,                            // image_slice_pitch
        0,                            // num_mip_levels
        0,                            // num_samples
        buffer,                       // buffer
    };

    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);
}

TEST_F(WithCommandQueue, ImageCopyHostPtrPadding) {
    // Create a 2D image array.
    const size_t IMAGE_WIDTH = 16;
    const size_t IMAGE_HEIGHT = 16;
    const size_t IMAGE_ARRAY_SIZE = 2;

    // Pad the host pointer.
    const size_t IMAGE_ROW_PITCH = 24;
    const size_t IMAGE_SLICE_PITCH = IMAGE_ROW_PITCH * 32;

    const cl_uchar init_value = 0xAB;
    std::vector<cl_uchar> host_data(IMAGE_SLICE_PITCH * IMAGE_ARRAY_SIZE, 0xFF);
    std::vector<cl_uchar> read_data(
        IMAGE_WIDTH * IMAGE_HEIGHT * IMAGE_ARRAY_SIZE, 0);

    // Fill the host pointer (skipping the padding bytes).
    for (int a = 0; a < IMAGE_ARRAY_SIZE; a++) {
        for (int y = 0; y < IMAGE_HEIGHT; y++) {
            for (int x = 0; x < IMAGE_WIDTH; x++) {
                host_data[x + y * IMAGE_ROW_PITCH + a * IMAGE_SLICE_PITCH] =
                    init_value;
            }
        }
    }

    cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D_ARRAY, // image_type
        IMAGE_WIDTH,                 // image_width
        IMAGE_HEIGHT,                // image_height
        1,                           // image_depth
        IMAGE_ARRAY_SIZE,            // image_array_size
        IMAGE_ROW_PITCH,             // image_row_pitch
        IMAGE_SLICE_PITCH,           // image_slice_pitch
        0,                           // num_mip_levels
        0,                           // num_samples
        nullptr,                     // buffer
    };
    auto image = CreateImage(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, &format,
                             &desc, host_data.data());

    // Read the data back from the image.
    size_t origin[3] = {0, 0, 0};
    size_t region[3] = {IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_ARRAY_SIZE};
    EnqueueReadImage(image, CL_FALSE, origin, region, 0, 0, read_data.data());
    Finish();

    // Check that we got the values copied from the initial host pointer.
    bool success = true;
    for (int i = 0; i < IMAGE_HEIGHT * IMAGE_WIDTH * IMAGE_ARRAY_SIZE; ++i) {
        auto val = read_data[i];
        if (val != init_value) {
            printf("Failed comparison at data[%d]: expected %d but got %d\n", i,
                   init_value, val);
            success = false;
        }
    }
    EXPECT_TRUE(success);
}

TEST_F(WithCommandQueue, ImageCopyHostPtrMultiQueue) {
    // Create image
    const size_t IMAGE_WIDTH = 16;
    const size_t IMAGE_HEIGHT = 16;

    const cl_uchar init_value = 0xAB;
    const cl_uchar write_value = 0xFF;
    std::vector<cl_uchar> host_data(IMAGE_WIDTH * IMAGE_HEIGHT, init_value);
    std::vector<cl_uchar> write_data(IMAGE_WIDTH * IMAGE_HEIGHT, write_value);
    std::vector<cl_uchar> read_data(IMAGE_WIDTH * IMAGE_HEIGHT, 0);

    cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, // image_type
        IMAGE_WIDTH,           // image_width
        IMAGE_HEIGHT,          // image_height
        1,                     // image_depth
        1,                     // image_array_size
        0,                     // image_row_pitch
        0,                     // image_slice_pitch
        0,                     // num_mip_levels
        0,                     // num_samples
        nullptr,               // buffer
    };
    auto image = CreateImage(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, &format,
                             &desc, host_data.data());

    size_t origin[3] = {0, 0, 0};
    size_t region[3] = {IMAGE_WIDTH, IMAGE_HEIGHT, 1};

    // Enqueue a command that writes to the image, blocked behind a user event.
    auto user_event = CreateUserEvent();
    cl_event wait_list = user_event;
    EnqueueWriteImage(image, CL_FALSE, origin, region, 0, 0, write_data.data(),
                      1, &wait_list, nullptr);
    Flush();

    // Read from the image with a different queue.
    auto queue2 = CreateCommandQueue(device(), 0);
    cl_int err = clEnqueueReadImage(queue2, image, CL_FALSE, origin, region, 0,
                                    0, read_data.data(), 0, nullptr, nullptr);
    ASSERT_CL_SUCCESS(err);
    Finish(queue2);

    // Check that we got the values copied from the initial host pointer.
    bool success = true;
    for (cl_uint i = 0; i < IMAGE_HEIGHT * IMAGE_WIDTH; ++i) {
        auto val = read_data[i];
        if (val != init_value) {
            printf("Failed comparison at data[%d]: expected %d but got %d\n", i,
                   init_value, val);
            success = false;
        }
    }
    EXPECT_TRUE(success);

    // Unblock the first queue.
    SetUserEventStatus(user_event, CL_COMPLETE);
    Finish();
}

TEST_F(WithCommandQueue, ImageChannelGetter) {
    uint32_t num_format;
    GetSupportedImageFormats(CL_MEM_OBJECT_IMAGE2D, 0, nullptr, &num_format);
    if (num_format > 4)
        num_format = 4;
    cl_image_format formats[4];
    GetSupportedImageFormats(CL_MEM_OBJECT_IMAGE2D, num_format, formats,
                             nullptr);

    const cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, 1, 1, 1, 1, 0, 0, 0, 0, nullptr};
    cl_uint dst[3];
    auto dst_buffer = CreateBuffer(CL_MEM_WRITE_ONLY, sizeof(dst), nullptr);

    const char* source = R"(
kernel void test(global uint* dst, uint magic, image2d_t read_only image, uint off)
{
    dst[0] = (uint)get_image_channel_order(image) + off;
    dst[1] = (uint)get_image_channel_data_type(image) + off;
    dst[2] = magic + off;
}
)";

    for (unsigned i = 0; i < num_format; i++) {
        const cl_channel_order order = formats[i].image_channel_order;
        const cl_channel_type data_type = formats[i].image_channel_data_type;
        const cl_image_format format = {order, data_type};
        auto image = CreateImage(CL_MEM_READ_ONLY, &format, &desc);

        auto kernel = CreateKernel(source, "test");
        SetKernelArg(kernel, 0, dst_buffer);
        cl_uint offset = 42;
        cl_uint magic = offset + 13;
        SetKernelArg(kernel, 1, sizeof(cl_uint), &magic);
        SetKernelArg(kernel, 2, image);
        SetKernelArg(kernel, 3, sizeof(cl_uint), &offset);

        size_t gws = 1;
        EnqueueNDRangeKernel(kernel, 1, nullptr, &gws, nullptr);

        EnqueueReadBuffer(dst_buffer, true, 0, sizeof(dst), dst);

        EXPECT_TRUE((dst[0] == (order + offset)) &&
                    (dst[1] == (data_type + offset)) &&
                    (dst[2] == (offset + magic)));
    }
}

TEST_F(WithCommandQueue, ReadImage3DWithUnormSampler) {
    constexpr size_t sizes[3] = {7, 7, 7};
    constexpr unsigned nb_elem = sizes[0] * sizes[1] * sizes[2];
    cl_uint input[nb_elem];
    cl_uint output[nb_elem];
    srand(nb_elem);
    for (unsigned i = 0; i < nb_elem; i++) {
        input[i] = rand();
    }

    const cl_image_desc desc = {CL_MEM_OBJECT_IMAGE3D,
                                sizes[0],
                                sizes[1],
                                sizes[2],
                                0,
                                0,
                                0,
                                0,
                                0,
                                nullptr};
    const cl_image_format format = {CL_R, CL_UNSIGNED_INT32};
    auto image = CreateImage(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &format,
                             &desc, input);
    auto dst_buffer = CreateBuffer(CL_MEM_WRITE_ONLY, sizeof(output), nullptr);
    auto sampler = CreateSampler(CL_FALSE, CL_ADDRESS_NONE, CL_FILTER_NEAREST);

    const char* source = R"(
kernel void test(global uint* dst, read_only image3d_t img, sampler_t sampler)
{
  unsigned x = get_global_id(0);
  unsigned y = get_global_id(1);
  unsigned z = get_global_id(2);
  unsigned offset = x + get_image_width(img) * (y + get_image_height(img) * z);
  dst[offset] = read_imageui(img, sampler, (int4)(x, y, z, 0))[0];
}
)";

    auto kernel = CreateKernel(source, "test");
    SetKernelArg(kernel, 0, dst_buffer);
    SetKernelArg(kernel, 1, image);
    SetKernelArg(kernel, 2, sampler);

    EnqueueNDRangeKernel(kernel, 3, nullptr, sizes, nullptr);
    EnqueueReadBuffer(dst_buffer, CL_TRUE, 0, sizeof(output), output);

    for (unsigned i = 0; i < nb_elem; i++) {
        EXPECT_TRUE(input[i] == output[i]);
    }
}

TEST_F(WithCommandQueue, DISABLED_SWIFTSHADER(1DBufferImageFromSubBuffer)) {
    const size_t IMAGE_WIDTH = 128;
    const unsigned long nb_prefix_elements = 16;
    const unsigned long nb_suffix_elements = 16;

    auto subbuffer_size = IMAGE_WIDTH * sizeof(cl_float4);
    auto buffer_size =
        subbuffer_size +
        (nb_prefix_elements + nb_suffix_elements) * sizeof(cl_float4);
    auto buffer = CreateBuffer(CL_MEM_READ_WRITE, buffer_size, nullptr);
    auto subbuffer = CreateSubBuffer(
        buffer, 0, nb_prefix_elements * sizeof(cl_float4), subbuffer_size);

    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE1D_BUFFER, // image_type
        IMAGE_WIDTH,                  // image_width
        1,                            // image_height
        1,                            // image_depth
        1,                            // image_array_size
        0,                            // image_row_pitch
        0,                            // image_slice_pitch
        0,                            // num_mip_levels
        0,                            // num_samples
        subbuffer,                    // buffer
    };

    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    const char* source = R"(
kernel void test(image1d_buffer_t write_only image)
{
  int gid = get_global_id(0);
  write_imagef(image, gid, (float4)(0.0, 0.0, 0.0, 0.0));
}
)";
    auto kernel = CreateKernel(source, "test");
    SetKernelArg(kernel, 0, image);
    cl_float pattern = -42.0;
    EnqueueFillBuffer(buffer, &pattern, sizeof(pattern), buffer_size);
    EnqueueNDRangeKernel(kernel, 1, nullptr, &IMAGE_WIDTH, nullptr);

    cl_float4 output[IMAGE_WIDTH + nb_prefix_elements + nb_suffix_elements];
    EnqueueReadBuffer(buffer, CL_TRUE, 0, buffer_size, output);
    for (unsigned i = 0; i < nb_prefix_elements; i++) {
        EXPECT_TRUE(output[i].s0 == pattern && output[i].s1 == pattern &&
                    output[i].s2 == pattern && output[i].s3 == pattern);
    }
    for (unsigned i = nb_prefix_elements; i < IMAGE_WIDTH + nb_prefix_elements;
         i++) {
        EXPECT_TRUE(output[i].s0 == 0.0 && output[i].s1 == 0.0 &&
                    output[i].s2 == 0.0 && output[i].s3 == 0.0);
    }
    for (unsigned i = IMAGE_WIDTH + nb_prefix_elements;
         i < IMAGE_WIDTH + nb_prefix_elements + nb_suffix_elements; i++) {
        EXPECT_TRUE(output[i].s0 == pattern && output[i].s1 == pattern &&
                    output[i].s2 == pattern && output[i].s3 == pattern);
    }
}

static void set_boolean_to_true(cl_mem memobj, void* bool_ptr) {
    ((std::atomic<bool>*)bool_ptr)->store(true);
}

TEST_F(WithCommandQueue, 1DBufferImageUnmapAfterRelease) {
    const size_t IMAGE_WIDTH = 128;
    auto buffer_size = IMAGE_WIDTH * sizeof(cl_float4);
    auto buffer = CreateBuffer(CL_MEM_READ_WRITE, buffer_size, nullptr);

    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE1D_BUFFER, // image_type
        IMAGE_WIDTH,                  // image_width
        1,                            // image_height
        1,                            // image_depth
        1,                            // image_array_size
        0,                            // image_row_pitch
        0,                            // image_slice_pitch
        0,                            // num_mip_levels
        0,                            // num_samples
        buffer,                       // buffer
    };

    // clvk controller can decide to submit command directly after being
    // enqueued. As we need to make sure that the unmap command will not be
    // executed before we call Finish, we add this event to guarantee this
    // property.
    auto event = CreateUserEvent();

    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    std::atomic<bool> destructor_called = false;
    clSetMemObjectDestructorCallback(image, set_boolean_to_true,
                                     (void*)&destructor_called);

    const size_t origin[3] = {0, 0, 0};
    const size_t region[3] = {IMAGE_WIDTH, 1, 1};
    auto map_ptr = EnqueueMapImage<cl_uchar>(image, CL_TRUE, 0, origin, region,
                                             nullptr, nullptr);

    cl_mem released_image = image.release();
    clReleaseMemObject(released_image);
    EXPECT_FALSE(destructor_called);

    EnqueueUnmapMemObject(released_image, map_ptr, 1, (const cl_event*)&event,
                          nullptr);
    EXPECT_FALSE(destructor_called);

    SetUserEventStatus(event, CL_COMPLETE);
    Finish();
    EXPECT_TRUE(destructor_called);
}

TEST_F(WithCommandQueue, 1DBufferImageReleaseAfterUnmap) {
    const size_t IMAGE_WIDTH = 128;
    auto buffer_size = IMAGE_WIDTH * sizeof(cl_float4);
    auto buffer = CreateBuffer(CL_MEM_READ_WRITE, buffer_size, nullptr);

    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE1D_BUFFER, // image_type
        IMAGE_WIDTH,                  // image_width
        1,                            // image_height
        1,                            // image_depth
        1,                            // image_array_size
        0,                            // image_row_pitch
        0,                            // image_slice_pitch
        0,                            // num_mip_levels
        0,                            // num_samples
        buffer,                       // buffer
    };

    // clvk controller can decide to submit command directly after being
    // enqueued. As we need to make sure that the unmap command will not be
    // executed before we call Finish, we add this event to guarantee this
    // property.
    auto event = CreateUserEvent();

    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    std::atomic<bool> destructor_called = false;
    clSetMemObjectDestructorCallback(image, set_boolean_to_true,
                                     (void*)&destructor_called);

    const size_t origin[3] = {0, 0, 0};
    const size_t region[3] = {IMAGE_WIDTH, 1, 1};
    auto map_ptr = EnqueueMapImage<cl_uchar>(image, CL_TRUE, 0, origin, region,
                                             nullptr, nullptr);

    EnqueueUnmapMemObject(image, map_ptr, 1, (const cl_event*)&event, nullptr);
    EXPECT_FALSE(destructor_called);

    cl_mem released_image = image.release();
    clReleaseMemObject(released_image);
    EXPECT_FALSE(destructor_called);

    SetUserEventStatus(event, CL_COMPLETE);
    Finish();
    EXPECT_TRUE(destructor_called);
}

TEST_F(WithCommandQueue, FillNormalizedIntegerImages) {
    const size_t origin[3] = {0, 0, 0};
    const size_t region[3] = {1, 1, 1};
    const cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE2D, 1, 1, 1, 1, 0, 0, 0, 0, nullptr};

    // CL_UNORM_INT8: max_int = 255.0f
    // 0.25f * 255.0f = 63.75f -> 64
    // (126.5f / 255.0f) * 255.0f = 126.5f -> 126 (round to nearest even)
    // 0.5f * 255.0f = 127.5f -> 128 (round to nearest even)
    // 1.0f * 255.0f = 255.0f -> 255
    {
        cl_image_format format = {CL_RGBA, CL_UNORM_INT8};
        auto image = CreateImage(CL_MEM_READ_ONLY, &format, &desc, nullptr);
        cl_float pattern[4] = {0.25f, 126.5f / 255.0f, 0.5f, 1.0f};
        cl_uchar result[4] = {0, 0, 0, 0};
        EnqueueFillImage(image, pattern, origin, region);
        EnqueueReadImage(image, CL_TRUE, origin, region, 0, 0, result);
        EXPECT_EQ(result[0], 64);
        EXPECT_EQ(result[1], 126);
        EXPECT_EQ(result[2], 128);
        EXPECT_EQ(result[3], 255);
    }

    // CL_SNORM_INT8: max_int = 127.0f
    // 0.25f * 127.0f = 31.75f -> 32
    // -0.25f * 127.0f = -31.75f -> -32
    // 0.5f * 127.0f = 63.5f -> 64 (round to nearest even)
    // (-62.5f / 127.0f) * 127.0f = -62.5f -> -62 (round to nearest even)
    {
        cl_image_format format = {CL_RGBA, CL_SNORM_INT8};
        auto image = CreateImage(CL_MEM_READ_ONLY, &format, &desc, nullptr);
        cl_float pattern[4] = {0.25f, -0.25f, 0.5f, -62.5f / 127.0f};
        cl_char result[4] = {0, 0, 0, 0};
        EnqueueFillImage(image, pattern, origin, region);
        EnqueueReadImage(image, CL_TRUE, origin, region, 0, 0, result);
        EXPECT_EQ(result[0], 32);
        EXPECT_EQ(result[1], -32);
        EXPECT_EQ(result[2], 64);
        EXPECT_EQ(result[3], -62);
    }

    // CL_UNORM_INT16: max_int = 65535.0f
    // 0.25f * 65535.0f = 16383.75f -> 16384
    // (32766.5f / 65535.0f) * 65535.0f = 32766.5f -> 32766 (round to nearest
    // even)
    // 0.5f * 65535.0f = 32767.5f -> 32768 (round to nearest even)
    // 1.0f * 65535.0f = 65535.0f -> 65535
    {
        cl_image_format format = {CL_RGBA, CL_UNORM_INT16};
        auto image = CreateImage(CL_MEM_READ_ONLY, &format, &desc, nullptr);
        cl_float pattern[4] = {0.25f, 32766.5f / 65535.0f, 0.5f, 1.0f};
        cl_ushort result[4] = {0, 0, 0, 0};
        EnqueueFillImage(image, pattern, origin, region);
        EnqueueReadImage(image, CL_TRUE, origin, region, 0, 0, result);
        EXPECT_EQ(result[0], 16384);
        EXPECT_EQ(result[1], 32766);
        EXPECT_EQ(result[2], 32768);
        EXPECT_EQ(result[3], 65535);
    }

    // CL_SNORM_INT16: max_int = 32767.0f
    // 0.25f * 32767.0f = 8191.75f -> 8192
    // -0.25f * 32767.0f = -8191.75f -> -8192
    // 0.5f * 32767.0f = 16383.5f -> 16384 (round to nearest even)
    // (-16382.5f / 32767.0f) * 32767.0f = -16382.5f -> -16382 (round to nearest
    // even)
    {
        cl_image_format format = {CL_RGBA, CL_SNORM_INT16};
        auto image = CreateImage(CL_MEM_READ_ONLY, &format, &desc, nullptr);
        cl_float pattern[4] = {0.25f, -0.25f, 0.5f, -16382.5f / 32767.0f};
        cl_short result[4] = {0, 0, 0, 0};
        EnqueueFillImage(image, pattern, origin, region);
        EnqueueReadImage(image, CL_TRUE, origin, region, 0, 0, result);
        EXPECT_EQ(result[0], 8192);
        EXPECT_EQ(result[1], -8192);
        EXPECT_EQ(result[2], 16384);
        EXPECT_EQ(result[3], -16382);
    }
}

TEST_F(WithCommandQueue, 1DBufferImageMapPitches) {
    const size_t IMAGE_WIDTH = 128;
    const size_t ROW_PITCH = IMAGE_WIDTH * sizeof(cl_float4) + 64;
    auto buffer = CreateBuffer(CL_MEM_READ_WRITE, ROW_PITCH, nullptr);

    cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE1D_BUFFER, // image_type
        IMAGE_WIDTH,                  // image_width
        1,                            // image_height
        1,                            // image_depth
        1,                            // image_array_size
        ROW_PITCH,                    // image_row_pitch
        0,                            // image_slice_pitch
        0,                            // num_mip_levels
        0,                            // num_samples
        buffer,                       // buffer
    };

    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    const size_t origin[3] = {0, 0, 0};
    const size_t region[3] = {IMAGE_WIDTH, 1, 1};
    size_t row_pitch = 0;
    size_t slice_pitch = 0xdeadbeef;
    auto map_ptr = EnqueueMapImage<cl_uchar>(
        image, CL_TRUE, CL_MAP_READ, origin, region, &row_pitch, &slice_pitch);
    EXPECT_EQ(row_pitch, ROW_PITCH);
    EXPECT_EQ(slice_pitch, 0u);

    EnqueueUnmapMemObject(image, map_ptr);
    Finish();
}

struct host_buffer_cleanup_data {
    void* ptr;
    size_t size;
    std::atomic<bool> called;
};

static void clear_and_free_host_buffer(cl_mem memobj, void* user_data) {
    auto* data = static_cast<host_buffer_cleanup_data*>(user_data);
    memset(data->ptr, 0, data->size);
    free(data->ptr);
    data->called.store(true);
}

TEST_F(WithCommandQueue, 1DBufferImageUseHostPtrReleaseAfterUnmap) {
    const size_t IMAGE_WIDTH = 128;
    auto buffer_size = IMAGE_WIDTH * sizeof(cl_uchar4);
    void* host_ptr = malloc(buffer_size);
    ASSERT_NE(host_ptr, nullptr);
    memset(host_ptr, 0x42, buffer_size);

    auto buffer = CreateBuffer(CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR,
                               buffer_size, host_ptr);

    cl_image_format format = {CL_RGBA, CL_UNSIGNED_INT8};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE1D_BUFFER, // image_type
        IMAGE_WIDTH,                  // image_width
        1,                            // image_height
        1,                            // image_depth
        1,                            // image_array_size
        0,                            // image_row_pitch
        0,                            // image_slice_pitch
        0,                            // num_mip_levels
        0,                            // num_samples
        buffer,                       // buffer
    };

    auto event = CreateUserEvent();

    auto image = CreateImage(CL_MEM_READ_WRITE, &format, &desc);

    host_buffer_cleanup_data cleanup_data = {host_ptr, buffer_size, false};
    clSetMemObjectDestructorCallback(image, clear_and_free_host_buffer,
                                     &cleanup_data);

    const size_t origin[3] = {0, 0, 0};
    const size_t region[3] = {IMAGE_WIDTH, 1, 1};
    auto map_ptr = EnqueueMapImage<cl_uchar>(image, CL_TRUE, CL_MAP_WRITE,
                                             origin, region, nullptr, nullptr);
    memset(map_ptr, 0x7F, buffer_size);

    EnqueueUnmapMemObject(image, map_ptr, 1, (const cl_event*)&event, nullptr);
    EXPECT_FALSE(cleanup_data.called);

    cl_mem released_image = image.release();
    clReleaseMemObject(released_image);
    EXPECT_FALSE(cleanup_data.called);

    SetUserEventStatus(event, CL_COMPLETE);
    Finish();
    EXPECT_TRUE(cleanup_data.called);

    std::vector<cl_uchar> read_data(buffer_size, 0);
    EnqueueReadBuffer(buffer, CL_TRUE, 0, buffer_size, read_data.data());
    for (size_t i = 0; i < buffer_size; i++) {
        EXPECT_EQ(read_data[i], 0x7F);
    }
}

TEST_F(WithCommandQueue, CopyImageOverlap) {
    using Vec3 = std::array<size_t, 3>;
    cl_image_format format = {CL_RGBA, CL_UNSIGNED_INT8};
    auto image = [&](cl_mem_object_type type, size_t width, size_t height,
                     size_t depth, size_t array_size, cl_mem buffer) {
        cl_image_desc desc = {type, width, height, depth, array_size};
        desc.buffer = buffer;
        return CreateImage(CL_MEM_READ_WRITE, &format, &desc);
    };
    auto copy = [&](cl_mem src, cl_mem dst, Vec3 src_origin, Vec3 dst_origin,
                    Vec3 region) {
        return clEnqueueCopyImage(m_queue, src, dst, src_origin.data(),
                                  dst_origin.data(), region.data(), 0, nullptr,
                                  nullptr);
    };

    // Same image: regions overlap only if they intersect in every dimension
    // (the array index is the last dimension of image arrays).
    struct {
        cl_mem_object_type type;
        size_t height, depth, array_size, dims;
    } cases[] = {
        {CL_MEM_OBJECT_IMAGE1D, 1, 1, 1, 1},
        {CL_MEM_OBJECT_IMAGE1D_ARRAY, 1, 1, 4, 2},
        {CL_MEM_OBJECT_IMAGE2D, 4, 1, 1, 2},
        {CL_MEM_OBJECT_IMAGE2D_ARRAY, 4, 1, 4, 3},
        {CL_MEM_OBJECT_IMAGE3D, 4, 4, 1, 3},
    };
    for (auto& c : cases) {
        auto img = image(c.type, 8, c.height, c.depth, c.array_size, nullptr);
        Vec3 region = {4, c.dims > 1 ? 2u : 1u, c.dims > 2 ? 2u : 1u};
        EXPECT_EQ(copy(img, img, {0, 0, 0}, {2, region[1] - 1, region[2] - 1},
                       region),
                  CL_MEM_COPY_OVERLAP);
        for (size_t d = 0; d < c.dims; d++) {
            Vec3 adjacent = {0, 0, 0};
            adjacent[d] = region[d];
            EXPECT_CL_SUCCESS(copy(img, img, {0, 0, 0}, adjacent, region));
        }
    }

    // 1D image buffers: overlap is checked on the backing buffer, including
    // sub-buffer offsets. Sub-buffer offsets must also satisfy Vulkan's
    // minTexelBufferOffsetAlignment (at most 256 bytes).
    cl_uint align_bits;
    GetDeviceInfo(CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(align_bits),
                  &align_bits, nullptr);
    const size_t align = align_bits / 8 < 256 ? 256 : align_bits / 8;
    const size_t texels = align / sizeof(cl_uchar4);
    auto buffer = CreateBuffer(CL_MEM_READ_WRITE, 3 * align, nullptr);
    auto other_buffer = CreateBuffer(CL_MEM_READ_WRITE, 2 * align, nullptr);
    // sub0 covers texels [0, 2 * texels) and sub1 [texels, 3 * texels).
    auto sub0 = CreateSubBuffer(buffer, CL_MEM_READ_WRITE, 0, 2 * align);
    auto sub1 = CreateSubBuffer(buffer, CL_MEM_READ_WRITE, align, 2 * align);
    auto sub0_img =
        image(CL_MEM_OBJECT_IMAGE1D_BUFFER, 2 * texels, 1, 1, 1, sub0);
    auto sub1_img =
        image(CL_MEM_OBJECT_IMAGE1D_BUFFER, 2 * texels, 1, 1, 1, sub1);
    auto other_img =
        image(CL_MEM_OBJECT_IMAGE1D_BUFFER, 2 * texels, 1, 1, 1, other_buffer);
    auto img_1d = image(CL_MEM_OBJECT_IMAGE1D, 8, 1, 1, 1, nullptr);
    const Vec3 region = {3, 1, 1};

    EXPECT_EQ(copy(sub0_img, sub0_img, {1, 0, 0}, {3, 0, 0}, region),
              CL_MEM_COPY_OVERLAP);
    EXPECT_EQ(copy(sub1_img, sub0_img, {0, 0, 0}, {texels - 1, 0, 0}, region),
              CL_MEM_COPY_OVERLAP);
    EXPECT_CL_SUCCESS(
        copy(sub0_img, sub1_img, {texels - 3, 0, 0}, {0, 0, 0}, region));
    EXPECT_CL_SUCCESS(copy(sub0_img, sub1_img, {0, 0, 0}, {0, 0, 0}, region));
    EXPECT_CL_SUCCESS(copy(sub0_img, other_img, {0, 0, 0}, {0, 0, 0}, region));
    EXPECT_CL_SUCCESS(copy(sub0_img, img_1d, {0, 0, 0}, {0, 0, 0}, region));

    Finish();
}

#ifdef CLVK_UNIT_TESTING_ENABLED

TEST_F(WithCommandQueue, ImageInitAtCreation) {
    auto cfg =
        CLVK_CONFIG_SCOPED_OVERRIDE(init_image_at_creation, bool, true, true);

    const size_t IMAGE_WIDTH = 16;
    const cl_uchar init_value = 0xAB;
    std::vector<cl_uchar> host_data(IMAGE_WIDTH, init_value);
    std::vector<cl_uchar> read_data(IMAGE_WIDTH, 0);

    cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
    cl_image_desc desc = {
        CL_MEM_OBJECT_IMAGE1D, // image_type
        IMAGE_WIDTH,           // image_width
        1,                     // image_height
        1,                     // image_depth
        0,                     // image_array_size
        0,                     // image_row_pitch
        0,                     // image_slice_pitch
        0,                     // num_mip_levels
        0,                     // num_samples
        nullptr,               // buffer
    };
    auto image = CreateImage(CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, &format,
                             &desc, host_data.data());

    // Read the data back from the image.
    size_t origin[3] = {0, 0, 0};
    size_t region[3] = {IMAGE_WIDTH, 1, 1};
    EnqueueReadImage(image, CL_FALSE, origin, region, 0, 0, read_data.data());
    Finish();

    // Check that we got the values copied from the initial host pointer.
    bool success = true;
    for (int i = 0; i < IMAGE_WIDTH; ++i) {
        auto val = read_data[i];
        if (val != init_value) {
            printf("Failed comparison at data[%d]: expected %d but got %d\n", i,
                   init_value, val);
            success = false;
        }
    }
    EXPECT_TRUE(success);
}

TEST_F(WithCommandQueue, FillImageOnDevice) {
    auto cfg =
        CLVK_CONFIG_SCOPED_OVERRIDE(fill_image_on_device, bool, true, true);

    using Vec3 = std::array<size_t, 3>;

    auto test_partial_fill = [this](cl_mem_flags flags, cl_mem_object_type type,
                                    const cl_image_format& format, size_t width,
                                    size_t height, size_t depth,
                                    size_t array_size, const Vec3& fill_origin,
                                    const Vec3& fill_region, auto sentinel,
                                    auto fill_color) {
        using ElemT = typename decltype(sentinel)::value_type;
        static_assert(std::tuple_size_v<decltype(sentinel)> == 4);
        static_assert(std::tuple_size_v<decltype(fill_color)> == 4);

        const size_t rows =
            (type == CL_MEM_OBJECT_IMAGE1D_ARRAY) ? array_size : height;
        const size_t slices =
            (type == CL_MEM_OBJECT_IMAGE2D_ARRAY) ? array_size : depth;

        cl_image_desc desc = {
            type,       // image_type
            width,      // image_width
            height,     // image_height
            depth,      // image_depth
            array_size, // image_array_size
            0,          // image_row_pitch
            0,          // image_slice_pitch
            0,          // num_mip_levels
            0,          // num_samples
            nullptr,    // buffer
        };

        auto image = CreateImage(flags, &format, &desc, nullptr);

        const size_t num_texels = width * rows * slices;
        std::vector<ElemT> init_data(num_texels * 4);
        for (size_t i = 0; i < num_texels; ++i) {
            for (size_t c = 0; c < 4; ++c) {
                init_data[i * 4 + c] = sentinel[c];
            }
        }

        const Vec3 full_origin = {0, 0, 0};
        const Vec3 full_region = {width, rows, slices};
        EnqueueWriteImage(image, CL_TRUE, full_origin.data(),
                          full_region.data(), 0, 0, init_data.data());
        EnqueueFillImage(image, fill_color.data(), fill_origin.data(),
                         fill_region.data());

        std::vector<ElemT> read_data(num_texels * 4);
        EnqueueReadImage(image, CL_TRUE, full_origin.data(), full_region.data(),
                         0, 0, read_data.data());

        for (size_t z = 0; z < slices; ++z) {
            for (size_t y = 0; y < rows; ++y) {
                for (size_t x = 0; x < width; ++x) {
                    const bool inside = x >= fill_origin[0] &&
                                        x < fill_origin[0] + fill_region[0] &&
                                        y >= fill_origin[1] &&
                                        y < fill_origin[1] + fill_region[1] &&
                                        z >= fill_origin[2] &&
                                        z < fill_origin[2] + fill_region[2];
                    const size_t base = ((z * rows + y) * width + x) * 4;
                    for (size_t c = 0; c < 4; ++c) {
                        const ElemT expected =
                            inside ? static_cast<ElemT>(fill_color[c])
                                   : sentinel[c];
                        if constexpr (std::is_floating_point_v<ElemT>) {
                            EXPECT_FLOAT_EQ(read_data[base + c], expected)
                                << "at (" << x << ", " << y << ", " << z
                                << ") channel " << c;
                        } else {
                            EXPECT_EQ(read_data[base + c], expected)
                                << "at (" << x << ", " << y << ", " << z
                                << ") channel " << c;
                        }
                    }
                }
            }
        }
    };

    const cl_image_format rgba_u8 = {CL_RGBA, CL_UNSIGNED_INT8};
    const cl_image_format rgba_s8 = {CL_RGBA, CL_SIGNED_INT8};
    const cl_image_format rgba_f32 = {CL_RGBA, CL_FLOAT};

    // 1D image with non-zero origin and partial region
    test_partial_fill(CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE1D, rgba_u8, 8, 1,
                      1, 1, {2, 0, 0}, {4, 1, 1},
                      std::array<cl_uchar, 4>{0x01, 0x02, 0x03, 0x04},
                      std::array<cl_uint, 4>{0x21, 0x22, 0x23, 0x24});

    // 1D image array with non-zero layer offset and partial slice region
    test_partial_fill(CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE1D_ARRAY, rgba_u8,
                      8, 1, 1, 4, {1, 1, 0}, {4, 2, 1},
                      std::array<cl_uchar, 4>{0x31, 0x32, 0x33, 0x34},
                      std::array<cl_uint, 4>{0x41, 0x42, 0x43, 0x44});

    // 2D CL_MEM_READ_WRITE partial region with non-zero origin and distinct
    // channels
    test_partial_fill(CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D, rgba_u8, 8, 8,
                      1, 1, {2, 1, 0}, {4, 5, 1},
                      std::array<cl_uchar, 4>{0xAA, 0xBB, 0xCC, 0xDD},
                      std::array<cl_uint, 4>{0x11, 0x22, 0x33, 0x44});

    // Second 2D uint fill with a different color and CL_MEM_WRITE_ONLY
    test_partial_fill(CL_MEM_WRITE_ONLY, CL_MEM_OBJECT_IMAGE2D, rgba_u8, 8, 8,
                      1, 1, {1, 2, 0}, {3, 4, 1},
                      std::array<cl_uchar, 4>{0x10, 0x20, 0x30, 0x40},
                      std::array<cl_uint, 4>{0x55, 0x66, 0x77, 0x88});

    // 2D CL_MEM_READ_ONLY partial region (staging buffer copy path)
    test_partial_fill(CL_MEM_READ_ONLY, CL_MEM_OBJECT_IMAGE2D, rgba_u8, 8, 8, 1,
                      1, {1, 3, 0}, {5, 3, 1},
                      std::array<cl_uchar, 4>{0xFE, 0xDC, 0xBA, 0x98},
                      std::array<cl_uint, 4>{0xA1, 0xB2, 0xC3, 0xD4});

    // 2D default flags (0 -> writable) with signed integer format
    // (write_imagei)
    test_partial_fill(0, CL_MEM_OBJECT_IMAGE2D, rgba_s8, 8, 8, 1, 1, {3, 2, 0},
                      {3, 4, 1}, std::array<cl_char, 4>{1, -2, 3, -4},
                      std::array<cl_int, 4>{-10, 20, -30, 40});

    // 2D image array with non-zero layer offset and partial slice region
    test_partial_fill(CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D_ARRAY, rgba_u8,
                      8, 8, 1, 4, {1, 2, 1}, {4, 3, 2},
                      std::array<cl_uchar, 4>{0x12, 0x34, 0x56, 0x78},
                      std::array<cl_uint, 4>{0x91, 0x92, 0x93, 0x94});

    // 3D image with float format (write_imagef), non-zero origin, and partial
    // region
    test_partial_fill(CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE3D, rgba_f32, 8, 8,
                      4, 1, {2, 1, 1}, {3, 4, 2},
                      std::array<cl_float, 4>{-1.0f, -2.0f, -3.0f, -4.0f},
                      std::array<cl_float, 4>{1.25f, 2.5f, 3.75f, 4.0f});
}

static void CL_CALLBACK context_destructor_cb(cl_context, void* user_data) {
    std::unique_ptr<std::promise<void>> done(
        static_cast<std::promise<void>*>(user_data));
    done->set_value();
}

TEST(Images, ImageInitAtCreationAndFillImageOnDeviceDestroyContext) {
    auto cfg_init =
        CLVK_CONFIG_SCOPED_OVERRIDE(init_image_at_creation, bool, true, true);
    auto cfg_fill =
        CLVK_CONFIG_SCOPED_OVERRIDE(fill_image_on_device, bool, true, true);

    cl_int err;
    cl_context ctx =
        clCreateContext(nullptr, 1, &gDevice, nullptr, nullptr, &err);
    ASSERT_CL_SUCCESS(err);

    auto done = std::make_unique<std::promise<void>>();
    auto destroyed = done->get_future();
    err =
        clSetContextDestructorCallback(ctx, context_destructor_cb, done.get());
    ASSERT_CL_SUCCESS(err);
    done.release();

    {
        holder<cl_command_queue> queue(
            clCreateCommandQueue(ctx, gDevice, 0, &err));
        ASSERT_CL_SUCCESS(err);

        std::array<cl_uchar, 16 * 4> host_data{};
        cl_image_format format = {CL_RGBA, CL_UNSIGNED_INT8};
        cl_image_desc desc = {
            CL_MEM_OBJECT_IMAGE1D, // image_type
            16,                    // image_width
            1,                     // image_height
            1,                     // image_depth
            0,                     // image_array_size
            0,                     // image_row_pitch
            0,                     // image_slice_pitch
            0,                     // num_mip_levels
            0,                     // num_samples
            nullptr,               // buffer
        };
        holder<cl_mem> image(
            clCreateImage(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          &format, &desc, host_data.data(), &err));
        ASSERT_CL_SUCCESS(err);

        const std::array<cl_uint, 4> fill_color = {1, 2, 3, 4};
        const size_t origin[3] = {0, 0, 0};
        const size_t region[3] = {16, 1, 1};
        err = clEnqueueFillImage(queue, image, fill_color.data(), origin,
                                 region, 0, nullptr, nullptr);
        ASSERT_CL_SUCCESS(err);
        ASSERT_CL_SUCCESS(clFinish(queue));
    }

    ASSERT_CL_SUCCESS(clReleaseContext(ctx));

    EXPECT_EQ(destroyed.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
}

#endif
