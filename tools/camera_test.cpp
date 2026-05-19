#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include "rknn_detector.h"
#include "fall_analyzer.h"

int main(int argc, char **argv) {
    std::string model_path = argc > 1 ? argv[1] : "../models/yolov5s_person.rknn";
    int cam_idx = argc > 2 ? std::atoi(argv[2]) : 0;

    std::cout << "=== EdgeFallGuard Camera Test ===" << std::endl;
    std::cout << "Model:  " << model_path << std::endl;
    std::cout << "Camera: /dev/video" << cam_idx << std::endl;

    cv::VideoCapture cap(cam_idx);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open camera." << std::endl;
        return -1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    int w = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int h = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    std::cout << "Resolution: " << w << "x" << h << std::endl;

    RKNN_Detector detector;
    if (!detector.load(model_path)) {
        std::cerr << "Failed to load model." << std::endl;
        return -1;
    }

    FallAnalyzer analyzer;

    cv::Mat frame;
    int idx = 0;
    int falls = 0;

    // 预热
    std::cout << "Warm up..." << std::endl;
    if (!cap.read(frame)) return -1;
    detector.detect(frame);
    std::cout << "Ready. Capturing 100 frames..." << std::endl;

    auto t0 = std::chrono::high_resolution_clock::now();
    double total_infer_ms = 0;

    while (idx < 100 && cap.read(frame)) {
        auto t_infer = std::chrono::high_resolution_clock::now();
        auto persons = detector.detect(frame);
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_infer).count();
        total_infer_ms += ms;

        // 分析跌倒
        bool fallen = false;
        if (persons.empty()) {
            analyzer.update({});
        } else {
            analyzer.update(persons);
        }
        fallen = analyzer.getTrack().fallen;

        // 标注
        for (const auto &p : persons) {
            cv::Scalar color = fallen ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
            cv::rectangle(frame, p.bbox, color, 2);
        }
        if (fallen) {
            cv::putText(frame, "FALL!", cv::Point(10, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 1.0,
                        cv::Scalar(0, 0, 255), 2);
            falls++;
            // 保存跌倒帧
            char fname[128];
            snprintf(fname, sizeof(fname), "/tmp/fall_%03d.jpg", falls);
            cv::imwrite(fname, frame);
            std::cout << "FALL #" << falls << " saved to " << fname << std::endl;
        }

        if (idx % 30 == 0) {
            std::cout << "  frame " << idx << ": " << persons.size()
                      << " persons, " << ms << " ms" << std::endl;
        }
        idx++;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Frames:       " << idx << std::endl;
    std::cout << "Falls:        " << falls << std::endl;
    std::cout << "Avg infer:    " << (total_infer_ms / idx) << " ms" << std::endl;
    std::cout << "Total time:   " << total_ms << " ms" << std::endl;
    std::cout << "Avg FPS:      " << (idx / total_ms * 1000.0) << std::endl;

    // 保存最后一帧
    cv::imwrite("/tmp/camera_test_last.jpg", frame);
    std::cout << "Last frame saved to /tmp/camera_test_last.jpg" << std::endl;

    return 0;
}
