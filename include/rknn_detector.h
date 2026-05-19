#ifndef RKNN_DETECTOR_H
#define RKNN_DETECTOR_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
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

private:
    unsigned char *load_file(const char *path, int *size);
    void parse_output(std::vector<PersonBox> &persons);

    rknn_context ctx;
    int model_width;
    int model_height;
    int model_channel;
    int model_fmt;   // 0=NCHW, 1=NHWC

    int img_width;
    int img_height;

    unsigned char *model_data;
    int model_size;
};

#endif
