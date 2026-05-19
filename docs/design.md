# EdgeFallGuard — 基于 RK3588 的老年人跌倒检测系统

## 设计概述

### 硬件平台

- Orange Pi 5 / Rockchip RK3588
- NPU: 3 核, 6 TOPS, INT8/FP16
- VPU: H.264/H.265 硬件编解码 (rkmpp)
- CPU: 4×Cortex-A76 + 4×Cortex-A55
- 视频输入: USB 摄像头 (V4L2)

### 技术栈

| 层 | 技术 |
|----|------|
| 语言 | C++11 |
| AI 推理 | RKNN API (Rockchip NPU SDK) |
| 视频 I/O | OpenCV 4.x (USB 摄像头) + FFmpeg + rkmpp (VPU 备用) |
| 模型 | YOLOv5n (3.5MB, INT8, ~3ms/NPU) |
| 并发 | std::thread, SafeQueue |
| 构建 | CMake 3.14+ |
| 测试 | Google Test |

---

## 架构

```
USB摄像头 → CameraCapture → rawQueue → NPUDetector → resultQueue → FallAnalyzer → displayQueue → Display

   Thread 1: 摄像头采集循环
   Thread 2: NPU 推理 (可扩展为 N 线程)
   Thread 3: 跌倒判定 + 画面标注
   Thread 4: OpenCV imshow 显示
```

### 数据包结构

```cpp
struct FrameData {
    cv::Mat frame;
    int64_t timestamp_us;
    int frame_index;
};

struct PersonBox {
    cv::Rect bbox;
    float confidence;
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
```

### 队列流

```
rawQueue:      FrameData          (采集 → 检测)
resultQueue:   DetectResult       (检测 → 分析)
displayQueue:  DisplayFrame       (分析 → 显示)
```

---

## 跌倒检测算法

仅使用 bbox, 不依赖关键点, 三个信号加权融合:

### 信号 1: 宽高比变化 (weight 0.35)

- 站立时 bbox 窄高: w/h ≈ 0.4~0.7
- 跌倒时 bbox 宽扁: w/h > 1.2
- 触发条件: current AR > 1.3

### 信号 2: 质心下坠速度 (weight 0.35)

- 维护 15 帧滑动窗口
- 计算: dy/dt = (cy_now - cy_15frames_ago) / (h_person × dt)
- 归一化到人体身高比例
- 触发条件: dy/dt > 0.25

### 信号 3: 高度骤减 (weight 0.30)

- 动态基线高度: 历史最大 h_baseline
- 触发条件: h_now / h_baseline < 0.55

### 综合判定

```
score = 0.35 × [AR>1.3] + 0.35 × [dy>0.25] + 0.30 × [h_ratio<0.55]
连续 10 帧 score > 0.65 → FALL DETECTED
检测到跌倒后锁定期 60 帧, 避免重复告警
```

### 去重机制

- 锁定窗口: 触发一次后 60 帧内不再触发
- 坐下/弯腰: 只会命中 1 个条件, score < 0.65

---

## 模型

### YOLOv5n

- 输入: 320×320, BGR→RGB, 归一化 1/255
- 输出: 85×40×40 + 85×20×20 + 85×10×10 (3 个检测头)
- 85 = 4(bbox) + 1(obj) + 80(classes), 只取 class=0 (person)
- NMS: IoU 阈值 0.45
- 置信度阈值: 0.35

### 转换流程

```
YOLOv5n.pt → ONNX → RKNN (INT8 量化)
```

---

## 项目结构

```
EdgeFallGuard/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── SafeQueue.h               # 线程安全阻塞队列
│   ├── camera_capture.h          # USB 摄像头采集
│   ├── rknn_detector.h           # RKNN 推理
│   └── fall_analyzer.h           # 跌倒判定
├── src/
│   ├── main.cpp                  # 流水线编排 + 显示
│   ├── camera_capture.cpp        # OpenCV V4L2 封装
│   ├── rknn_detector.cpp         # RKNN init/infer/NMS
│   └── fall_analyzer.cpp         # 窗口追踪 + 评分
├── models/
│   └── yolov5n_person.rknn       # RKNN 模型文件
├── scripts/
│   ├── build.sh
│   └── convert_model.py          # ONNX → RKNN
├── tests/
│   ├── CMakeLists.txt
│   └── test_fall_analyzer.cpp
├── docs/
│   └── design.md
└── .gitignore
```

---

## 依赖

```
OpenCV 4.x (core, imgproc, highgui, videoio, dnn)
librknnrt.so (Rockchip NPU Runtime)
CMake 3.14+
C++11
```

---

## 构建与运行

```bash
./scripts/build.sh

./build/edge_fall_guard                # 默认 /dev/video0
./build/edge_fall_guard -d 0           # 指定摄像头索引
./build/edge_fall_guard -m model.rknn  # 指定模型路径
./build/edge_fall_guard -t 2           # 2 个 NPU 检测线程
```

---

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| -d N | 摄像头设备索引 | 0 |
| -m PATH | RKNN 模型文件路径 | models/yolov5n_person.rknn |
| -t N | 检测线程数 (NPU 多核并行) | 1 |

---

## 性能预估

```
640×480 @ 30fps USB 摄像头, YOLOv5n INT8 320×320:

  阶段              耗时/帧    运行资源
  ─────────────────────────────────────
  摄像头采集         ~1ms      USB 总线
  NPU 推理           ~3ms      NPU 单核
  预处理+后处理+NMS  ~2ms      A76
  跌倒算法           ~0.3ms    A55
  画面显示           ~1ms      GPU
  ─────────────────────────────────────
  流水线总延迟       ~6ms      → 30fps 无压力
```

---

## V2 规划 (后续)

- Web Dashboard 实时监控 + 告警推送
- RTSP/IP 摄像头支持 (VPU 硬解码)
- 姿态关键点模型 (YOLOv8-pose), 更精准的跌倒判定
- 跌倒片段录制 (VPU 硬编码)
- MQTT/HTTP 告警通知
- 多相机支持
