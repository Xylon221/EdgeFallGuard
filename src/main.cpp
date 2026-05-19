#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iomanip>

#include "SafeQueue.h"
#include "camera_capture.h"
#include "rknn_detector.h"
#include "fall_analyzer.h"

// ===== 穿越队列的数据包 =====
struct FrameData {
    cv::Mat frame;
    int64_t timestamp_us;
    int frame_index;
};

struct DetectResult {
    int frame_index;
    int64_t timestamp_us;
    std::vector<PersonBox> persons;
    cv::Mat frame;  // 原始帧, 供标注用
};

struct DisplayFrame {
    cv::Mat frame;  // 已标注 bbox + fall 状态
    bool fallen;
};

// ===== 性能统计 =====
struct PerfStats {
    std::atomic<int> totalFramesDetected{0};
    std::atomic<int> totalFallsDetected{0};
    std::atomic<bool> running{true};
};

// ===== T1: 摄像头采集线程 =====
void captureThread(CameraCapture &cam, SafeQueue<FrameData> &rawQueue,
                   PerfStats &stats) {
    std::cout << "[Capture] started." << std::endl;
    int idx = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    while (stats.running.load()) {
        FrameData data;
        if (!cam.read(data.frame)) {
            std::cerr << "[Capture] read failed." << std::endl;
            break;
        }
        data.frame_index = idx++;
        data.timestamp_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - t0).count();
        rawQueue.push(data);
    }
    stats.running.store(false);
    std::cout << "[Capture] finished, " << idx << " frames." << std::endl;
}

// ===== T2: NPU 检测线程 =====
void detectThread(SafeQueue<FrameData> &rawQueue,
                  SafeQueue<DetectResult> &resultQueue,
                  RKNN_Detector &detector, int thread_id, PerfStats &stats) {
    std::cout << "[Detect-" << thread_id << "] started." << std::endl;

    while (stats.running.load() || !rawQueue.empty()) {
        FrameData data;
        if (!rawQueue.try_pop(data)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        DetectResult res;
        res.frame_index = data.frame_index;
        res.timestamp_us = data.timestamp_us;
        res.frame = data.frame;  // 保留原始帧
        res.persons = detector.detect(data.frame);
        stats.totalFramesDetected++;

        resultQueue.push(res);
    }
    std::cout << "[Detect-" << thread_id << "] finished." << std::endl;
}

// ===== T3: 跌倒分析 + 标注线程 =====
void analyzeThread(SafeQueue<DetectResult> &resultQueue,
                   SafeQueue<DisplayFrame> &displayQueue,
                   PerfStats &stats) {
    std::cout << "[Analyze] started." << std::endl;
    FallAnalyzer analyzer;
    int falls = 0;
    int frames_processed = 0;

    while (stats.running.load() || !resultQueue.empty()) {
        DetectResult res;
        if (!resultQueue.try_pop(res)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        bool fallen = false;
        if (res.persons.empty()) {
            analyzer.update({});
        } else {
            analyzer.update(res.persons);
        }
        fallen = analyzer.getTrack().fallen;

        if (fallen && frames_processed > 0) {
            falls++;
            stats.totalFallsDetected.store(falls);
            std::cout << "\n  *** FALL DETECTED! (#" << falls << ") ***\n" << std::endl;
        }

        // 标注帧
        cv::Mat annotated;
        if (!res.frame.empty()) {
            annotated = res.frame.clone();
            for (const auto &p : res.persons) {
                cv::Scalar color = fallen ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
                cv::rectangle(annotated, p.bbox, color, 2);
                char label[64];
                snprintf(label, sizeof(label), "person %.2f", p.confidence);
                cv::putText(annotated, label,
                            cv::Point(p.bbox.x, std::max(0, p.bbox.y - 5)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
            }
            if (fallen) {
                cv::putText(annotated, "FALL DETECTED!",
                            cv::Point(10, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 1.0,
                            cv::Scalar(0, 0, 255), 2);
            }
        }

        DisplayFrame df;
        df.frame = annotated;
        df.fallen = fallen;
        displayQueue.push(df);
        frames_processed++;
    }
    std::cout << "[Analyze] finished, " << falls << " falls in "
              << frames_processed << " frames." << std::endl;
}

// ===== T4: 显示线程 =====
void displayThread(SafeQueue<DisplayFrame> &displayQueue, PerfStats &stats) {
    std::cout << "[Display] started. Press ESC to quit." << std::endl;

    bool window_created = false;

    while (stats.running.load() || !displayQueue.empty()) {
        DisplayFrame df;
        if (!displayQueue.try_pop(df)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        if (!df.frame.empty()) {
            if (!window_created) {
                cv::namedWindow("EdgeFallGuard", cv::WINDOW_NORMAL);
                window_created = true;
            }
            cv::imshow("EdgeFallGuard", df.frame);

            if (df.fallen) {
                std::cout << "\a" << std::flush;  // 终端响铃
            }
        }

        int key = cv::waitKey(1);
        if (key == 27) {  // ESC
            stats.running.store(false);
            break;
        }
    }

    cv::destroyAllWindows();
    std::cout << "[Display] finished." << std::endl;
}

void printUsage(const char *prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  -d N       Camera device index (default: 0)\n"
              << "  -m PATH    RKNN model path (default: models/yolov5s_person.rknn)\n"
              << "  -t N       Detection threads (default: 1)\n"
              << "  -h         Show this help\n"
              << std::endl;
}

int main(int argc, char *argv[]) {
    std::cout << "EdgeFallGuard v1.0\n";
    std::cout << "==================\n";

    int cam_index = 0;
    std::string model_path = "models/yolov5s_person.rknn";
    int detect_threads = 1;

    for (int i = 1; i < argc; i++) {
        std::string arg(argv[i]);
        if (arg == "-d" && i + 1 < argc) {
            cam_index = std::atoi(argv[++i]);
        } else if (arg == "-m" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "-t" && i + 1 < argc) {
            detect_threads = std::atoi(argv[++i]);
        } else if (arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
    }
    if (detect_threads < 1) detect_threads = 1;

    std::cout << "Camera:    /dev/video" << cam_index << "\n"
              << "Model:     " << model_path << "\n"
              << "Threads:   " << detect_threads << "\n"
              << std::endl;

    // ---- 初始化 ----
    CameraCapture cam;
    if (!cam.open(cam_index)) {
        std::cerr << "Failed to open camera." << std::endl;
        return -1;
    }

    RKNN_Detector detector;
    if (!detector.load(model_path)) {
        std::cerr << "Failed to load model." << std::endl;
        return -1;
    }

    SafeQueue<FrameData> rawQueue;
    SafeQueue<DetectResult> resultQueue;
    SafeQueue<DisplayFrame> displayQueue;
    PerfStats stats;

    // ---- 启动流水线 ----
    auto t_total = std::chrono::high_resolution_clock::now();

    std::thread t_capture(captureThread, std::ref(cam),
                          std::ref(rawQueue), std::ref(stats));

    std::vector<std::thread> detectors;
    for (int i = 0; i < detect_threads; i++) {
        detectors.emplace_back(detectThread,
                               std::ref(rawQueue), std::ref(resultQueue),
                               std::ref(detector), i, std::ref(stats));
    }

    std::thread t_analyze(analyzeThread,
                          std::ref(resultQueue), std::ref(displayQueue),
                          std::ref(stats));

    std::thread t_display(displayThread,
                          std::ref(displayQueue), std::ref(stats));

    // 等待显示线程结束 (用户按 ESC)
    t_display.join();
    stats.running.store(false);

    // 等待其他线程
    t_capture.join();
    for (auto &t : detectors) t.join();
    t_analyze.join();

    cam.release();

    // ---- 性能报告 ----
    auto t_end = std::chrono::high_resolution_clock::now();
    double totalMs = std::chrono::duration<double, std::milli>(t_end - t_total).count();
    int frames = stats.totalFramesDetected.load();
    int falls  = stats.totalFallsDetected.load();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n========================================================\n";
    std::cout << "              Performance Report\n";
    std::cout << "========================================================\n";
    std::cout << "  Frames detected:  " << frames << "\n";
    std::cout << "  Falls detected:   " << falls << "\n";
    std::cout << "  Total time:       " << totalMs << " ms\n";
    if (frames > 0 && totalMs > 0) {
        std::cout << "  Avg FPS:          " << (frames / totalMs * 1000.0) << "\n";
    }
    std::cout << "========================================================\n\n";

    return 0;
}
