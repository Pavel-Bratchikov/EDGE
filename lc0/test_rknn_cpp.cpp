#include <iostream>
#include <vector>
#include <cstdlib>

#include "rknn_api.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " model.rknn\n";
        return 1;
    }

    rknn_context ctx = 0;

    // Загружаем RKNN-модель по пути к файлу.
    int ret = rknn_init(
        &ctx,
        static_cast<void*>(argv[1]),
        0,
        0,
        nullptr
    );

    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_init failed: " << ret << "\n";
        return 1;
    }

    std::cout << "RKNN model loaded successfully\n";

    // Получаем количество входов и выходов.
    rknn_input_output_num io_num{};

    ret = rknn_query(
        ctx,
        RKNN_QUERY_IN_OUT_NUM,
        &io_num,
        sizeof(io_num)
    );

    if (ret != RKNN_SUCC) {
        std::cerr << "Query IN_OUT_NUM failed: " << ret << "\n";
        rknn_destroy(ctx);
        return 1;
    }

    std::cout << "Inputs: " << io_num.n_input
              << ", outputs: " << io_num.n_output << "\n";

    // Информация о входном тензоре.
    rknn_tensor_attr input_attr{};
    input_attr.index = 0;

    ret = rknn_query(
        ctx,
        RKNN_QUERY_INPUT_ATTR,
        &input_attr,
        sizeof(input_attr)
    );

    if (ret != RKNN_SUCC) {
        std::cerr << "Query INPUT_ATTR failed: " << ret << "\n";
        rknn_destroy(ctx);
        return 1;
    }

    std::cout << "\nInput:\n";
    std::cout << "  Name: " << input_attr.name << "\n";
    std::cout << "  Dimensions: ";

    for (uint32_t i = 0; i < input_attr.n_dims; ++i) {
        std::cout << input_attr.dims[i] << " ";
    }

    std::cout << "\n  Format: " << get_format_string(input_attr.fmt)
              << "\n  Type: " << input_attr.type
              << "\n  Elements: " << input_attr.n_elems << "\n";

    // Наш ONNX-вход: [1, 112, 8, 8], float32, NCHW.
    if (io_num.n_input != 1 ||
        input_attr.n_elems != 112 * 8 * 8 ||
        input_attr.fmt != RKNN_TENSOR_NHWC ||
        input_attr.n_dims != 4 ||
        input_attr.dims[0] != 1 ||
        input_attr.dims[1] != 8 ||
        input_attr.dims[2] != 8 ||
        input_attr.dims[3] != 112) {
        std::cerr << "Unexpected input tensor format or dimensions\n";
        rknn_destroy(ctx);
        return 1;
    }

    std::vector<float> input(input_attr.n_elems, 0.0f);

    rknn_input input_desc{};
    input_desc.index = 0;
    input_desc.buf = input.data();
    input_desc.size = input.size() * sizeof(float);
    input_desc.pass_through = 0;
    input_desc.type = RKNN_TENSOR_FLOAT32;
    input_desc.fmt = RKNN_TENSOR_NHWC;

    ret = rknn_inputs_set(ctx, 1, &input_desc);

    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_inputs_set failed: " << ret << "\n";
        rknn_destroy(ctx);
        return 1;
    }

    // Запускаем inference.
    ret = rknn_run(ctx, nullptr);

    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_run failed: " << ret << "\n";
        rknn_destroy(ctx);
        return 1;
    }

    std::cout << "\nInference completed\n";

    // Запрашиваем описание выходных тензоров.
    std::vector<rknn_tensor_attr> output_attrs(io_num.n_output);
    std::vector<rknn_output> outputs(io_num.n_output);

    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        auto& attr = output_attrs[i];
        attr.index = i;

        ret = rknn_query(
            ctx,
            RKNN_QUERY_OUTPUT_ATTR,
            &attr,
            sizeof(attr)
        );

        if (ret != RKNN_SUCC) {
            std::cerr << "Query OUTPUT_ATTR failed: " << ret << "\n";
            rknn_destroy(ctx);
            return 1;
        }

        std::cout << "\nOutput " << i << ":\n";
        std::cout << "  Name: " << attr.name << "\n";
        std::cout << "  Dimensions: ";

        for (uint32_t j = 0; j < attr.n_dims; ++j) {
            std::cout << attr.dims[j] << " ";
        }

        std::cout << "\n  Elements: " << attr.n_elems
                  << "\n  Bytes: " << attr.size << "\n";

        outputs[i] = {};
        outputs[i].index = i;
        outputs[i].want_float = 1;
        outputs[i].is_prealloc = 0;
    }

    // Получаем выходы в формате float32.
    ret = rknn_outputs_get(
        ctx,
        io_num.n_output,
        outputs.data(),
        nullptr
    );

    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_outputs_get failed: " << ret << "\n";
        rknn_destroy(ctx);
        return 1;
    }

    std::cout << "\nOutput values:\n";

    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        const float* values =
            static_cast<const float*>(outputs[i].buf);

        std::cout << output_attrs[i].name << ": ";

        const uint32_t count =
            std::min(output_attrs[i].n_elems, 5u);

        for (uint32_t j = 0; j < count; ++j) {
            std::cout << values[j] << " ";
        }

        std::cout << "\n";
    }

    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
    rknn_destroy(ctx);

    std::cout << "\nTest successful!\n";

    return 0;
}
