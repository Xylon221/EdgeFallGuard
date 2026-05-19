#ifndef FALL_ANALYZER_H
#define FALL_ANALYZER_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <deque>
#include <cstdint>
#include "rknn_detector.h"

// 单人追踪状态
struct PersonTrack {
    int track_id;
    std::deque<cv::Rect> bbox_history;   // 最近 15 帧 bbox
    double baseline_h;                     // 动态基线高度 (历史最大)
    bool fallen;
    int fallen_lock;                       // 触发锁定剩余帧数
    int consecutive_fallen;                // 连续跌倒帧计数

    PersonTrack() : track_id(-1), baseline_h(0.0), fallen(false),
                    fallen_lock(0), consecutive_fallen(0) {}
};

class FallAnalyzer {
public:
    FallAnalyzer();

    // 每帧调用: 输入当前帧检测到的 person bbox 列表
    // 返回: 是否检测到跌倒
    bool update(const std::vector<PersonBox> &persons);

    // 获取当前追踪的人
    const PersonTrack& getTrack() const { return track; }

private:
    PersonTrack track;
    int frame_count;

    static const int WINDOW_SIZE    = 15;
    static const int CONFIRM_FRAMES = 10;
    static const int LOCK_FRAMES    = 60;

    static constexpr float AR_THRESHOLD      = 1.3f;
    static constexpr float VELOCITY_THRESHOLD = 0.25f;
    static constexpr float HEIGHT_RATIO_THRESHOLD = 0.55f;
    static constexpr float SCORE_THRESHOLD   = 0.65f;
    static constexpr float W_AR     = 0.35f;
    static constexpr float W_VEL    = 0.35f;
    static constexpr float W_HEIGHT = 0.30f;
};

#endif
