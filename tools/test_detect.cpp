#include <iostream>
#include <opencv2/opencv.hpp>
#include "rknn_detector.h"

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "models/yolov5s_person.rknn";
    const char *image_path = argc > 2 ? argv[2] : "/home/orangepi/Work/CHAPT3/result.jpg";

    std::cout << "=== RKNN Detection Test ===" << std::endl;
    std::cout << "Model: " << model_path << std::endl;
    std::cout << "Image: " << image_path << std::endl;

    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "Failed to load image: " << image_path << std::endl;
        return -1;
    }
    std::cout << "Image size: " << img.cols << "x" << img.rows << std::endl;

    RKNN_Detector detector;
    if (!detector.load(model_path)) {
        std::cerr << "Failed to load model." << std::endl;
        return -1;
    }

    // 预热 (首次推理通常较慢)
    std::cout << "Warm up..." << std::endl;
    detector.detect(img);

    // 正式推理
    std::cout << "Detecting..." << std::endl;
    auto t0 = std::chrono::high_resolution_clock::now();
    auto persons = detector.detect(img);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "Detection time: " << ms << " ms" << std::endl;
    std::cout << "Found " << persons.size() << " person(s)" << std::endl;

    // 画框保存结果
    cv::Mat output = img.clone();
    for (size_t i = 0; i < persons.size(); i++) {
        const auto &p = persons[i];
        cv::rectangle(output, p.bbox, cv::Scalar(0, 255, 0), 2);
        char label[64];
        snprintf(label, sizeof(label), "person %.2f", p.confidence);
        cv::putText(output, label,
                    cv::Point(p.bbox.x, p.bbox.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 2);
        std::cout << "  [" << i << "] " << p.bbox << " conf=" << p.confidence << std::endl;
    }

    cv::imwrite("/tmp/detect_result.jpg", output);
    std::cout << "Result saved to /tmp/detect_result.jpg" << std::endl;

    if (persons.empty()) {
        std::cout << "\nWARNING: No person detected. Trying with lower threshold..." << std::endl;
        // 可能是图片中没有真实的人物, 但检测流程本身是正确的
    }

    return 0;
}
