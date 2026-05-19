#include "rknn_detector.h"
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <iostream>
#include <algorithm>
#include <cmath>

static const float CONF_THRESHOLD = 0.45f;
static const float NMS_THRESHOLD  = 0.45f;

// YOLOv5s anchors for 640×640 input
static const int ANCHORS[3][6] = {
    {10, 13,   16, 30,   33, 23},     // stride 8
    {30, 61,   62, 45,   59, 119},     // stride 16
    {116, 90,  156, 198,  373, 326}    // stride 32
};

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float deqnt(int8_t val, int32_t zp, float scale) {
    return (static_cast<float>(val) - static_cast<float>(zp)) * scale;
}

RKNN_Detector::RKNN_Detector()
    : ctx(0), model_width(640), model_height(640), model_channel(3),
      img_width(640), img_height(480),
      model_data(nullptr), model_size(0)
{
    output_scales[0] = output_scales[1] = output_scales[2] = 1.0f;
    output_zps[0] = output_zps[1] = output_zps[2] = 0;
}

RKNN_Detector::~RKNN_Detector() {
    if (ctx) { rknn_destroy(ctx); ctx = 0; }
    if (model_data) { free(model_data); model_data = nullptr; }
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
    if (sz <= 0) { fclose(fp); return nullptr; }
    unsigned char *data = new (std::nothrow) unsigned char[sz];
    if (!data) { fclose(fp); return nullptr; }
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

    // 查询输入属性
    rknn_tensor_attr in_attr;
    in_attr.index = 0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));

    if (in_attr.fmt == RKNN_TENSOR_NHWC) {
        model_height = in_attr.dims[1];
        model_width  = in_attr.dims[2];
        model_channel = in_attr.dims[3];
    } else {
        model_channel = in_attr.dims[1];
        model_height  = in_attr.dims[2];
        model_width   = in_attr.dims[3];
    }
    std::cout << "Input: " << model_width << "x" << model_height
              << "x" << model_channel
              << " type=" << in_attr.type << " qnt=" << in_attr.qnt_type
              << " scale=" << in_attr.scale << " zp=" << in_attr.zp << std::endl;

    // 查询输出属性
    for (uint32_t i = 0; i < io_num.n_output && i < 3; i++) {
        rknn_tensor_attr attr;
        attr.index = i;
        rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr));
        output_scales[i] = attr.scale;
        output_zps[i]    = attr.zp;
        std::cout << "Output[" << i << "]: dims=[" << attr.dims[0] << "," << attr.dims[1]
                  << "," << attr.dims[2] << "," << attr.dims[3]
                  << "] scale=" << attr.scale << " zp=" << attr.zp << std::endl;
    }

    return true;
}

void RKNN_Detector::decode_output(int8_t *output, float scale, int32_t zp,
                                   int grid_h, int grid_w, int stride,
                                   const int anchors[6],
                                   std::vector<PersonBox> &persons) {
    // output shape: [1, 255, grid_h, grid_w] (NCHW)
    // 255 = 3 × 85,  85 = 4(bbox) + 1(obj) + 80(class)
    const int num_anchors = 3;
    const int num_classes = 80;
    const int bbox_len    = 4;
    const int elem_per_anchor = bbox_len + 1 + num_classes;  // 85

    for (int a = 0; a < num_anchors; a++) {
        int channel_start = a * elem_per_anchor;

        for (int gy = 0; gy < grid_h; gy++) {
            for (int gx = 0; gx < grid_w; gx++) {
                // NCHW layout: index = c * (H*W) + gy * W + gx
                int base = channel_start * grid_h * grid_w + gy * grid_w + gx;

                // bbox 4 values
                float tx = deqnt(output[base + 0 * grid_h * grid_w], zp, scale);
                float ty = deqnt(output[base + 1 * grid_h * grid_w], zp, scale);
                float tw = deqnt(output[base + 2 * grid_h * grid_w], zp, scale);
                float th = deqnt(output[base + 3 * grid_h * grid_w], zp, scale);

                // objectness
                float obj = deqnt(output[base + 4 * grid_h * grid_w], zp, scale);

                float box_obj = sigmoid(obj);

                // 快速过滤: obj 太低直接跳过 class scores 检查
                if (box_obj < 0.3f) continue;

                // 找最大 class score
                float max_cls = 0.0f;
                int cls_id = -1;
                for (int c = 0; c < num_classes; c++) {
                    float cls_val = deqnt(
                        output[base + (bbox_len + 1 + c) * grid_h * grid_w],
                        zp, scale);
                    float cls_prob = sigmoid(cls_val);
                    if (cls_prob > max_cls) {
                        max_cls = cls_prob;
                        cls_id = c;
                    }
                }

                float confidence = box_obj * max_cls;
                if (confidence < CONF_THRESHOLD || cls_id != 0) continue;  // 只取 person (class 0)

                // YOLOv5 decode
                float cx = (sigmoid(tx) * 2.0f - 0.5f + static_cast<float>(gx)) * static_cast<float>(stride);
                float cy = (sigmoid(ty) * 2.0f - 0.5f + static_cast<float>(gy)) * static_cast<float>(stride);
                float w  = std::pow(sigmoid(tw) * 2.0f, 2) * static_cast<float>(anchors[a * 2]);
                float h  = std::pow(sigmoid(th) * 2.0f, 2) * static_cast<float>(anchors[a * 2 + 1]);

                // 缩放到原始图像尺寸
                float scale_x = static_cast<float>(img_width)  / static_cast<float>(model_width);
                float scale_y = static_cast<float>(img_height) / static_cast<float>(model_height);

                int left   = std::max(0, static_cast<int>((cx - w / 2.0f) * scale_x));
                int top    = std::max(0, static_cast<int>((cy - h / 2.0f) * scale_y));
                int rw     = static_cast<int>(w * scale_x);
                int rh     = static_cast<int>(h * scale_y);

                PersonBox pb;
                pb.bbox = cv::Rect(left, top, rw, rh);
                pb.confidence = confidence;
                persons.push_back(pb);
            }
        }
    }
}

std::vector<PersonBox> RKNN_Detector::detect(const cv::Mat &frame) {
    std::vector<PersonBox> persons;
    if (!ctx) return persons;

    img_height = frame.rows;
    img_width  = frame.cols;

    // 预处理: resize → BGR→RGB → uint8→int8 量化
    cv::Mat resized, rgb, int8_mat;
    cv::resize(frame, resized, cv::Size(model_width, model_height));
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // INT8 量化: 模型用 zp=-128, scale=0.003922,
    // int8_val = uint8_val - 128
    int8_mat.create(model_height, model_width, CV_8UC3);
    const uint8_t *src = rgb.ptr<uint8_t>();
    int8_t *dst = int8_mat.ptr<int8_t>();
    for (int i = 0; i < model_height * model_width * 3; i++) {
        dst[i] = static_cast<int8_t>(static_cast<int>(src[i]) - 128);
    }

    // 设置输入
    rknn_input input;
    memset(&input, 0, sizeof(input));
    input.index = 0;
    input.type  = RKNN_TENSOR_INT8;
    input.fmt   = RKNN_TENSOR_NHWC;
    input.size  = model_width * model_height * model_channel;
    input.buf   = int8_mat.data;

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
        outputs[i].want_float = 0;   // 获取 INT8 原始输出, 自己反量化
    }

    ret = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
    if (ret < 0) {
        std::cerr << "rknn_outputs_get failed: " << ret << std::endl;
        return persons;
    }

    // 解码 3 个输出头
    // Output 0: stride 8,  80×80 grid
    // Output 1: stride 16, 40×40 grid
    // Output 2: stride 32, 20×20 grid
    std::vector<PersonBox> raw;
    if (io_num.n_output >= 3) {
        decode_output(reinterpret_cast<int8_t *>(outputs[0].buf),
                      output_scales[0], output_zps[0],
                      80, 80, 8, ANCHORS[0], raw);
        decode_output(reinterpret_cast<int8_t *>(outputs[1].buf),
                      output_scales[1], output_zps[1],
                      40, 40, 16, ANCHORS[1], raw);
        decode_output(reinterpret_cast<int8_t *>(outputs[2].buf),
                      output_scales[2], output_zps[2],
                      20, 20, 32, ANCHORS[2], raw);
    }

    rknn_outputs_release(ctx, io_num.n_output, outputs.data());

    // NMS
    if (!raw.empty()) {
        std::vector<cv::Rect> rects;
        std::vector<float> confs;
        for (const auto &p : raw) {
            rects.push_back(p.bbox);
            confs.push_back(p.confidence);
        }
        std::vector<int> indices;
        cv::dnn::NMSBoxes(rects, confs, CONF_THRESHOLD, NMS_THRESHOLD, indices);
        for (int idx : indices) {
            persons.push_back(raw[idx]);
        }
    }

    return persons;
}
