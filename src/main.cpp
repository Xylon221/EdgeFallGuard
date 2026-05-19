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
};

struct DisplayFrame {
    cv::Mat frame;
    bool fallen;
};

// ===== 性能统计 =====
struct PerfStats {
    std::atomic<int> rawQueueDepth{0};
    std::atomic<int> resultQueueDepth{0};
    std::atomic<int> displayQueueDepth{0};
    std::atomic<int> totalFramesDetected{0};
    std::atomic<int> totalFallsDetected{0};
    std::atomic<bool> running{true};

    double captureTimeMs  = 0;
    double detectTimeMs   = 0;
    double analyzeTimeMs  = 0;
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
            std::cerr << "[Capture] read failed, stopping." << std::endl;
            break;
        }
        data.frame_index = idx++;
        data.timestamp_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - t0).count();

        stats.rawQueueDepth.store(static_cast<int>(rawQueue.size()));
        rawQueue.push(data);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    stats.captureTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.running.store(false);
    std::cout << "[Capture] finished, " << idx << " frames." << std::endl;
}

// ===== T2: NPU 检测线程 (可 N 个并行) =====
void detectThread(SafeQueue<FrameData> &rawQueue,
                  SafeQueue<DetectResult> &resultQueue,
                  RKNN_Detector &detector, int thread_id, PerfStats &stats) {
    std::cout << "[Detect-" << thread_id << "] started." << std::endl;
    int local_detected = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    while (stats.running.load() || !rawQueue.empty()) {
        FrameData data;
        if (!rawQueue.try_pop(data)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        DetectResult res;
        res.frame_index = data.frame_index;
        res.timestamp_us = data.timestamp_us;
        res.persons = detector.detect(data.frame);
        local_detected++;

        stats.resultQueueDepth.store(static_cast<int>(resultQueue.size()));
        resultQueue.push(res);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    stats.detectTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.totalFramesDetected += local_detected;
    std::cout << "[Detect-" << thread_id << "] finished, "
              << local_detected << " frames." << std::endl;
}

// ===== T3: 跌倒分析线程 =====
void analyzeThread(SafeQueue<DetectResult> &resultQueue,
                   SafeQueue<DisplayFrame> &displayQueue,
                   PerfStats &stats) {
    std::cout << "[Analyze] started." << std::endl;
    FallAnalyzer analyzer;
    int falls = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    while (stats.running.load() || !resultQueue.empty()) {
        DetectResult res;
        if (!resultQueue.try_pop(res)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        if (res.persons.empty()) {
            analyzer.update({});
        } else {
            analyzer.update(res.persons);
        }
        bool fallen = analyzer.getTrack().fallen;

        if (fallen) {
            falls++;
            stats.totalFallsDetected.store(falls);
            std::cout << "\n  *** FALL DETECTED! (#" << falls << ") ***\n" << std::endl;
        }

        DisplayFrame df;
        df.frame = cv::Mat();
        // 不在此线程画框，交给显示线程
        df.fallen = fallen;

        stats.displayQueueDepth.store(static_cast<int>(displayQueue.size()));
        displayQueue.push(df);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    stats.analyzeTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[Analyze] finished, " << falls << " falls detected." << std::endl;
}

// ===== T4: 显示线程 =====
void displayThread(SafeQueue<DisplayFrame> &displayQueue, PerfStats &stats) {
    std::cout << "[Display] started." << std::endl;

    while (stats.running.load() || !displayQueue.empty()) {
        DisplayFrame df;
        if (!displayQueue.try_pop(df)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        // 显示状态文本
        if (df.fallen) {
            std::cout << "\a";  // 终端响铃
        }

        // 按 ESC 可退出
        int key = cv::waitKey(1);
        if (key == 27) {
            stats.running.store(false);
            break;
        }
    }

    cv::destroyAllWindows();
    std::cout << "[Display] finished." << std::endl;
}

// ===== 用法 =====
void printUsage(const char *prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  -d N       Camera device index (default: 0)\n"
              << "  -m PATH    RKNN model path (default: models/yolov5n_person.rknn)\n"
              << "  -t N       Detection threads (default: 1)\n"
              << "  -h         Show this help\n"
              << std::endl;
}

// ===== 主函数 =====
int main(int argc, char *argv[]) {
    std::cout << "EdgeFallGuard v1.0 — Elderly Fall Detection\n";
    std::cout << "============================================\n";

    // 解析命令行参数
    int cam_index = 0;
    std::string model_path = "models/yolov5n_person.rknn";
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

    // ---- 创建窗口 ----
    cv::namedWindow("EdgeFallGuard", cv::WINDOW_NORMAL);
    cv::resizeWindow("EdgeFallGuard", cam.getWidth(), cam.getHeight());

    // ---- 启动流水线 ----
    auto t_total = std::chrono::high_resolution_clock::now();

    // T1
    std::thread t_capture(captureThread, std::ref(cam),
                          std::ref(rawQueue), std::ref(stats));

    // T2 (可多个)
    std::vector<std::thread> detectors;
    for (int i = 0; i < detect_threads; i++) {
        detectors.emplace_back(detectThread,
                               std::ref(rawQueue), std::ref(resultQueue),
                               std::ref(detector), i, std::ref(stats));
    }

    // T3
    std::thread t_analyze(analyzeThread,
                          std::ref(resultQueue), std::ref(displayQueue),
                          std::ref(stats));

    // T4
    std::thread t_display(displayThread,
                          std::ref(displayQueue), std::ref(stats));

    // ---- 等待 T4 结束 (用户按 ESC 或 fall 停止) ----
    t_display.join();
    stats.running.store(false);

    // ---- 等待其余线程结束 ----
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
    std::cout << "  Total frames detected: " << frames << "\n";
    std::cout << "  Falls detected:        " << falls << "\n";
    std::cout << "  Detect threads:        " << detect_threads << "\n";
    std::cout << "--------------------------------------------------------\n";
    std::cout << "  Total time:            " << totalMs << " ms\n";
    if (frames > 0) {
        std::cout << "  Avg FPS:               " << (frames / totalMs * 1000.0) << "\n";
    }
    std::cout << "========================================================\n\n";

    return 0;
}
