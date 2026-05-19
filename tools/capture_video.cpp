#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <cstdio>
#include <sys/stat.h>
#include <sys/types.h>
#include "rknn_detector.h"
#include "fall_analyzer.h"

int main(int argc, char **argv) {
    std::string model_path = argc > 1 ? argv[1] : "../models/yolov5s_person.rknn";
    int cam_idx = argc > 2 ? std::atoi(argv[2]) : 0;
    int duration_sec = argc > 3 ? std::atoi(argv[3]) : 10;
    std::string out_dir = argc > 4 ? argv[4] : "../output";

    std::cout << "=== EdgeFallGuard Video Capture ===" << std::endl;
    std::cout << "Model:     " << model_path << std::endl;
    std::cout << "Camera:    /dev/video" << cam_idx << std::endl;
    std::cout << "Duration:  " << duration_sec << "s" << std::endl;
    std::cout << "Output:    " << out_dir << "/" << std::endl;

    // 创建输出目录
    mkdir(out_dir.c_str(), 0755);
    std::string frames_dir = out_dir + "/frames";
    mkdir(frames_dir.c_str(), 0755);

    cv::VideoCapture cap(cam_idx);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open camera." << std::endl;
        return -1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    double cam_fps = cap.get(cv::CAP_PROP_FPS);
    if (cam_fps <= 0) cam_fps = 15.0;
    int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    std::cout << "Camera: " << w << "x" << h << " @ " << cam_fps << "fps" << std::endl;

    RKNN_Detector detector;
    if (!detector.load(model_path)) {
        std::cerr << "Failed to load model." << std::endl;
        return -1;
    }

    FallAnalyzer analyzer;

    // 预热
    cv::Mat frame;
    if (!cap.read(frame)) return -1;
    detector.detect(frame);

    int max_frames = static_cast<int>(duration_sec * cam_fps);
    int idx = 0;
    int falls = 0;
    int persons_frames = 0;
    double total_infer_ms = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::cout << "\nCapturing ~" << max_frames << " frames..." << std::endl;

    while (idx < max_frames && cap.read(frame)) {
        auto t1 = std::chrono::high_resolution_clock::now();
        auto persons = detector.detect(frame);
        double infer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t1).count();
        total_infer_ms += infer_ms;

        if (!persons.empty()) persons_frames++;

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
            char label[64];
            snprintf(label, sizeof(label), "person %.2f", p.confidence);
            cv::putText(frame, label,
                        cv::Point(p.bbox.x, std::max(0, p.bbox.y - 5)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
        }

        // 底部状态栏
        char status[128];
        snprintf(status, sizeof(status), "Frame:%d | Persons:%zu | Infer:%.0fms | Falls:%d",
                 idx, persons.size(), infer_ms, falls);
        cv::rectangle(frame, cv::Rect(0, h - 24, w, 24), cv::Scalar(0, 0, 0), -1);
        cv::putText(frame, status, cv::Point(5, h - 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45,
                    cv::Scalar(0, 255, 255), 1);

        if (fallen) {
            cv::putText(frame, "FALL DETECTED!", cv::Point(10, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 1.0,
                        cv::Scalar(0, 0, 255), 2);
            falls++;
        }

        // 存帧
        char fname[256];
        snprintf(fname, sizeof(fname), "%s/frame_%04d.jpg", frames_dir.c_str(), idx);
        cv::imwrite(fname, frame);

        if (idx % 15 == 0) {
            std::cout << "  frame " << idx << "/" << max_frames
                      << " | persons: " << persons.size()
                      << " | infer: " << infer_ms << "ms" << std::endl;
        }
        idx++;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t0).count();
    double actual_fps = idx / total_sec;
    double avg_infer = idx > 0 ? total_infer_ms / idx : 0;

    cap.release();

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Frames saved:  " << idx << " → " << frames_dir << "/" << std::endl;
    std::cout << "Actual FPS:    " << actual_fps << std::endl;
    std::cout << "Avg infer:     " << avg_infer << "ms" << std::endl;
    std::cout << "Person frames: " << persons_frames << "/" << idx
              << " (" << (100.0 * persons_frames / idx) << "%)" << std::endl;
    std::cout << "Falls:         " << falls << std::endl;

    // 用 ffmpeg 合成视频
    std::cout << "\nAssembling video with ffmpeg..." << std::endl;
    char cmd[512];
    std::string out_video = out_dir + "/camera_test_10s.mp4";
    snprintf(cmd, sizeof(cmd),
             "ffmpeg -y -framerate %.1f -i %s/frame_%%04d.jpg "
             "-c:v libx264 -pix_fmt yuv420p -r 15 %s 2>&1",
             actual_fps, frames_dir.c_str(), out_video.c_str());

    int ret = system(cmd);
    if (ret == 0) {
        std::cout << "Video created: " << out_video << std::endl;
    } else {
        std::cout << "ffmpeg failed (ret=" << ret << "), frames saved individually." << std::endl;
    }

    return 0;
}
