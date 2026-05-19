#ifndef RKNN_DETECTOR_H
#define RKNN_DETECTOR_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <cstdint>
#include "rknn_api.h"

struct PersonBox {
    cv::Rect bbox;
    float confidence;
};

class RKNN_Detector {
public:
    RKNN_Detector();
    ~RKNN_Detector();

    bool load(const std::string &model_path);
    std::vector<PersonBox> detect(const cv::Mat &frame);

    int inputWidth()  const { return model_width; }
    int inputHeight() const { return model_height; }

private:
    unsigned char *load_file(const char *path, int *size);

    // YOLOv5 后处理: decode 3 个特征图输出
    void decode_output(int8_t *output, float scale, int32_t zp,
                       int grid_h, int grid_w, int stride,
                       const int anchors[6],
                       std::vector<PersonBox> &persons);

    rknn_context ctx;
    int model_width;
    int model_height;
    int model_channel;

    // 3 个输出头的 scale/zp
    float output_scales[3];
    int32_t output_zps[3];

    // 当前帧尺寸
    int img_width;
    int img_height;

    unsigned char *model_data;
    int model_size;
};

#endif
