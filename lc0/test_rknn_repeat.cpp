#include <iostream>
#include <vector>

#include "rknn_api.h"

int main(int argc, char** argv) {
    if (argc != 2) return 1;

    rknn_context ctx = 0;

    int ret = rknn_init(
        &ctx, static_cast<void*>(argv[1]), 0, 0, nullptr);

    if (ret != RKNN_SUCC) {
        std::cerr << "init error: " << ret << "\n";
        return 1;
    }

    std::vector<float> input(112 * 8 * 8, 0.0f);

    rknn_input in{};
    in.index = 0;
    in.buf = input.data();
    in.size = input.size() * sizeof(float);
    in.type = RKNN_TENSOR_FLOAT32;
    in.fmt = RKNN_TENSOR_NHWC;

    rknn_output out[3]{};

    for (int i = 0; i < 3; ++i) {
        out[i].index = i;
        out[i].want_float = 1;
        out[i].is_prealloc = 0;
    }

    for (int i = 0; i < 100; ++i) {
        ret = rknn_inputs_set(ctx, 1, &in);
        if (ret != RKNN_SUCC) {
            std::cerr << "inputs_set error: " << ret << "\n";
            break;
        }

        ret = rknn_run(ctx, nullptr);
        if (ret != RKNN_SUCC) {
            std::cerr << "run error: " << ret << "\n";
            break;
        }

        ret = rknn_outputs_get(ctx, 3, out, nullptr);
        if (ret != RKNN_SUCC) {
            std::cerr << "outputs_get error: " << ret << "\n";
            break;
        }

        if (!out[0].buf || !out[1].buf || !out[2].buf) {
            std::cerr << "Null output buffer\n";
            rknn_outputs_release(ctx, 3, out);
            break;
        }

        ret = rknn_outputs_release(ctx, 3, out);
        if (ret != RKNN_SUCC) {
            std::cerr << "outputs_release error: " << ret << "\n";
            break;
        }

        if ((i + 1) % 10 == 0) {
            std::cout << "Inference " << i + 1 << "/100 OK\n";
        }
    }

    rknn_destroy(ctx);
    return 0;
}
