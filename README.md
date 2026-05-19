# EdgeFallGuard

**基于 RK3588 的老年人跌倒检测系统**

利用 RK3588 NPU (6 TOPS) + 多线程流水线 + USB 摄像头实现实时跌倒检测。

```
Platform:   Orange Pi 5 (Rockchip RK3588)
NPU:        3-core, 6 TOPS, INT8
Model:      YOLOv5n (3.5MB, ~3ms/NPU)
Video:      USB Camera (V4L2)
Build:      CMake 3.14+ / C++11 / OpenCV 4.x
```

## 架构

```
USB摄像头 → CameraCapture → rawQueue → NPUDetector → resultQueue → FallAnalyzer → displayQueue → Display

   T1 采集线程    T2 检测线程(N个)    T3 分析线程    T4 显示线程
```

## 快速开始

### 前置依赖

- C++11 编译器
- OpenCV 4.x
- RKNN Runtime (librknnrt.so)
- CMake 3.14+

### 获取模型

将 YOLOv5n RKNN 模型放入 `models/` 目录:

```bash
# 方法1: 自行转换 (需要 rknn-toolkit2)
python3 scripts/convert_model.py --input yolov5n.onnx --output models/yolov5n_person.rknn

# 方法2: 使用已有模型
cp /path/to/yolov5n.rknn models/yolov5n_person.rknn
```

### 构建

```bash
./scripts/build.sh

# Debug + 测试
./scripts/build.sh --debug --test
```

### 运行

```bash
./build/edge_fall_guard                    # 默认 /dev/video0
./build/edge_fall_guard -d 1               # 指定摄像头
./build/edge_fall_guard -m model.rknn -t 2 # 自定义模型 + 2检测线程
```

### 运行测试

```bash
cd build
cmake -DBUILD_TESTS=ON .. && make -j$(nproc)
ctest --output-on-failure
```

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-d N` | 摄像头设备索引 | 0 |
| `-m PATH` | RKNN 模型路径 | models/yolov5n_person.rknn |
| `-t N` | NPU 检测线程数 | 1 |
| `-h` | 显示帮助 | — |

按 `ESC` 退出程序。

## 项目结构

```
EdgeFallGuard/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── SafeQueue.h               # 线程安全阻塞队列
│   ├── camera_capture.h          # USB 摄像头采集
│   ├── rknn_detector.h           # RKNN 推理封装
│   └── fall_analyzer.h           # 跌倒判定算法
├── src/
│   ├── main.cpp                  # 4 线程流水线编排
│   ├── camera_capture.cpp        # OpenCV V4L2 封装
│   ├── rknn_detector.cpp         # RKNN init/infer/NMS
│   └── fall_analyzer.cpp         # bbox 追踪 + 3 信号评分
├── models/                       # .rknn 模型文件
├── scripts/
│   ├── build.sh
│   └── convert_model.py
├── tests/
│   ├── CMakeLists.txt
│   └── test_fall_analyzer.cpp
└── docs/
    └── design.md                 # 详细设计文档
```

## 跌倒检测算法

仅使用 bbox，三信号加权融合:

| 信号 | 触发条件 | 权重 |
|------|---------|------|
| 宽高比 (w/h) | > 1.3 | 0.35 |
| 质心下坠速度 | > 0.25 (相对身高) | 0.35 |
| 高度骤减 | < 0.55×基线高度 | 0.30 |

连续 10 帧 score > 0.65 → 触发跌倒告警 (含 60 帧锁定去重)

## License

MIT
