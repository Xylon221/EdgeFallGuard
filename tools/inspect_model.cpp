#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <iostream>
#include <vector>
#include "rknn_api.h"

static unsigned char *load_file(const char *path, int *size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { std::cerr << "open failed: " << strerror(errno) << std::endl; return nullptr; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp); rewind(fp);
    unsigned char *data = new unsigned char[sz];
    fread(data, 1, sz, fp); fclose(fp);
    *size = (int)sz;
    return data;
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "/home/orangepi/Work/CHAPT3/model/yolov5s.rknn";
    std::cout << "Inspecting: " << model_path << std::endl;

    int model_size = 0;
    unsigned char *model_data = load_file(model_path, &model_size);
    if (!model_data) return -1;
    std::cout << "Model size: " << model_size << " bytes" << std::endl;

    rknn_context ctx;
    int ret = rknn_init(&ctx, model_data, model_size, 0, NULL);
    if (ret < 0) { std::cerr << "rknn_init failed: " << ret << std::endl; return -1; }

    rknn_sdk_version ver;
    rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver));
    std::cout << "SDK: " << ver.api_version << " / driver: " << ver.drv_version << std::endl;

    rknn_input_output_num io_num;
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    std::cout << "\nInputs: " << io_num.n_input << ", Outputs: " << io_num.n_output << std::endl;

    std::cout << "\n=== INPUT TENSORS ===" << std::endl;
    for (uint32_t i = 0; i < io_num.n_input; i++) {
        rknn_tensor_attr attr;
        attr.index = i;
        rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr));
        printf("  [%u] name='%s' dims=[", attr.index, attr.name);
        for (uint32_t d = 0; d < attr.n_dims; d++) printf("%u%s", attr.dims[d], d+1<attr.n_dims?", ":"");
        printf("] n_elems=%u size=%u bytes fmt=%d type=%d qnt=%d scale=%f zp=%d\n",
               attr.n_elems, attr.size, attr.fmt, attr.type, attr.qnt_type, attr.scale, attr.zp);
    }

    std::cout << "\n=== OUTPUT TENSORS ===" << std::endl;
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        rknn_tensor_attr attr;
        attr.index = i;
        rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr));
        printf("  [%u] name='%s' dims=[", attr.index, attr.name);
        for (uint32_t d = 0; d < attr.n_dims; d++) printf("%u%s", attr.dims[d], d+1<attr.n_dims?", ":"");
        printf("] n_elems=%u size=%u bytes fmt=%d type=%d qnt=%d scale=%f zp=%d\n",
               attr.n_elems, attr.size, attr.fmt, attr.type, attr.qnt_type, attr.scale, attr.zp);
    }

    // Memory info
    rknn_perf_detail perf;
    ret = rknn_query(ctx, RKNN_QUERY_MEM_SIZE, nullptr, 0);
    std::cout << "\nMemory query done." << std::endl;

    rknn_destroy(ctx);
    delete[] model_data;
    return 0;
}
