#include "rknn_detector.h"
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <iostream>
#include <algorithm>
#include <chrono>

// YOLOv5n 输入尺寸
#define MODEL_INPUT_W 320
#define MODEL_INPUT_H 320
#define MODEL_INPUT_C 3

static const float CONF_THRESHOLD = 0.35f;
static const float NMS_THRESHOLD  = 0.45f;

RKNN_Detector::RKNN_Detector()
    : ctx(0), model_width(MODEL_INPUT_W), model_height(MODEL_INPUT_H),
      model_channel(MODEL_INPUT_C), model_fmt(1),
      img_width(640), img_height(480), model_data(nullptr), model_size(0) {}

RKNN_Detector::~RKNN_Detector() {
    if (ctx) {
        rknn_destroy(ctx);
        ctx = 0;
    }
    if (model_data) {
        free(model_data);
        model_data = nullptr;
    }
}

unsigned char *RKNN_Detector::load_file(const char *path, int *size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        std::cerr << "Failed to open model: " << path << " (" << strerror(errno) << ")" << std::endl;
        return nullptr;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    rewind(fp);
    if (sz <= 0) {
        fclose(fp);
        return nullptr;
    }
    unsigned char *data = new (std::nothrow) unsigned char[sz];
    if (!data) {
        fclose(fp);
        return nullptr;
    }
    if (fread(data, 1, sz, fp) != static_cast<size_t>(sz)) {
        fclose(fp);
        delete[] data;
        return nullptr;
    }
    fclose(fp);
    *size = static_cast<int>(sz);
    return data;
}

bool RKNN_Detector::load(const std::string &model_path) {
    model_data = load_file(model_path.c_str(), &model_size);
    if (!model_data) return false;

    int ret = rknn_init(&ctx, model_data, model_size, RKNN_FLAG_PRIOR_HIGH, nullptr);
    if (ret < 0) {
        std::cerr << "rknn_init failed, ret=" << ret << std::endl;
        return false;
    }

    rknn_sdk_version ver;
    rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver));
    std::cout << "RKNN SDK: " << ver.api_version << ", driver: " << ver.drv_version << std::endl;

    rknn_input_output_num io_num;
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    std::cout << "Model inputs: " << io_num.n_input << ", outputs: " << io_num.n_output << std::endl;

    rknn_tensor_attr in_attr;
    in_attr.index = 0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));

    if (in_attr.fmt == RKNN_TENSOR_NHWC) {
        model_fmt = 1;
        model_height = in_attr.dims[1];
        model_width  = in_attr.dims[2];
        model_channel = in_attr.dims[3];
    } else {
        model_fmt = 0;
        model_channel = in_attr.dims[1];
        model_height  = in_attr.dims[2];
        model_width   = in_attr.dims[3];
    }
    std::cout << "Input: " << model_width << "x" << model_height
              << "x" << model_channel << " fmt=" << (model_fmt ? "NHWC" : "NCHW") << std::endl;

    return true;
}

std::vector<PersonBox> RKNN_Detector::detect(const cv::Mat &frame) {
    std::vector<PersonBox> persons;
    if (!ctx) return persons;

    img_height = frame.rows;
    img_width  = frame.cols;

    // 预处理: resize + BGR→RGB
    cv::Mat resized, rgb;
    cv::resize(frame, resized, cv::Size(model_width, model_height));
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // 设置输入
    rknn_input input;
    memset(&input, 0, sizeof(input));
    input.index = 0;
    input.type  = RKNN_TENSOR_UINT8;
    input.size  = model_width * model_height * model_channel;
    input.buf   = rgb.data;
    input.pass_through = false;
    input.fmt   = RKNN_TENSOR_NHWC;

    int ret = rknn_inputs_set(ctx, 1, &input);
    if (ret < 0) {
        std::cerr << "rknn_inputs_set failed: " << ret << std::endl;
        return persons;
    }

    // 推理
    ret = rknn_run(ctx, nullptr);
    if (ret < 0) {
        std::cerr << "rknn_run failed: " << ret << std::endl;
        return persons;
    }

    // 获取输出
    rknn_input_output_num io_num;
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));

    std::vector<rknn_output> outputs(io_num.n_output);
    memset(outputs.data(), 0, sizeof(rknn_output) * io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        outputs[i].want_float = 1;
    }

    ret = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
    if (ret < 0) {
        std::cerr << "rknn_outputs_get failed: " << ret << std::endl;
        return persons;
    }

    // 解析输出: output[0]=boxes, output[1]=scores, output[2]=classes
    // 此为 YOLOv5 转 RKNN 后含 post-process 的输出格式
    if (io_num.n_output >= 3 &&
        outputs[0].size > 0 && outputs[1].size > 0) {

        float *boxes  = reinterpret_cast<float *>(outputs[0].buf);
        float *scores = reinterpret_cast<float *>(outputs[1].buf);
        // 可选 output[2] = class_ids

        int count = outputs[0].size / (sizeof(float) * 4);
        int score_count = outputs[1].size / sizeof(float);

        std::vector<PersonBox> raw;
        for (int i = 0; i < count && i < score_count; i++) {
            if (scores[i] < CONF_THRESHOLD) continue;

            float cx = boxes[i * 4 + 0] * img_width;
            float cy = boxes[i * 4 + 1] * img_height;
            float w  = boxes[i * 4 + 2] * img_width;
            float h  = boxes[i * 4 + 3] * img_height;

            PersonBox pb;
            pb.bbox = cv::Rect(
                std::max(0, static_cast<int>(cx - w / 2)),
                std::max(0, static_cast<int>(cy - h / 2)),
                static_cast<int>(w),
                static_cast<int>(h)
            );
            pb.confidence = scores[i];
            raw.push_back(pb);
        }

        // NMS
        std::vector<int> nms_indices;
        std::vector<cv::Rect> rects;
        std::vector<float> confs;
        for (const auto &p : raw) {
            rects.push_back(p.bbox);
            confs.push_back(p.confidence);
        }
        cv::dnn::NMSBoxes(rects, confs, CONF_THRESHOLD, NMS_THRESHOLD, nms_indices);

        for (int idx : nms_indices) {
            persons.push_back(raw[idx]);
        }
    }

    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
    return persons;
}
