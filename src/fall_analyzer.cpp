#include "fall_analyzer.h"
#include <algorithm>
#include <cmath>

FallAnalyzer::FallAnalyzer() : frame_count(0) {}

bool FallAnalyzer::update(const std::vector<PersonBox> &persons) {
    frame_count++;

    // 选置信度最高的人
    const PersonBox *best = nullptr;
    float best_conf = 0.0f;
    for (const auto &p : persons) {
        if (p.confidence > best_conf) {
            best_conf = p.confidence;
            best = &p;
        }
    }

    // 没人检测到: 重置追踪
    if (!best) {
        track = PersonTrack();
        track.consecutive_fallen = 0;
        return false;
    }

    cv::Rect bbox = best->bbox;

    // 更新 bbox 历史 (保持窗口大小)
    track.bbox_history.push_back(bbox);
    while (static_cast<int>(track.bbox_history.size()) > WINDOW_SIZE) {
        track.bbox_history.pop_front();
    }

    // 更新动态基线高度
    if (bbox.height > track.baseline_h) {
        track.baseline_h = bbox.height;
    }

    // 锁定期内直接返回之前状态
    if (track.fallen_lock > 0) {
        track.fallen_lock--;
        return track.fallen;
    }

    // 窗口不够时不判定
    int n = static_cast<int>(track.bbox_history.size());
    if (n < WINDOW_SIZE) return false;

    // ===== 信号 1: 宽高比 =====
    float ar = static_cast<float>(bbox.width) / std::max(1, bbox.height);
    bool hit_ar = (ar > AR_THRESHOLD);

    // ===== 信号 2: 质心下坠速度 (相对身高) =====
    // 取窗口首帧和末帧的 cy 差值
    const cv::Rect &old = track.bbox_history.front();
    float cy_old = old.y + old.height / 2.0f;
    float cy_new = bbox.y + bbox.height / 2.0f;
    float dy = cy_new - cy_old;
    double h_ref = std::max(1.0, track.baseline_h);
    float velocity = dy / (h_ref * n);
    bool hit_vel = (velocity > VELOCITY_THRESHOLD);

    // ===== 信号 3: 高度骤减 =====
    double h_ratio = static_cast<double>(bbox.height) / std::max(1.0, track.baseline_h);
    bool hit_h = (h_ratio < HEIGHT_RATIO_THRESHOLD);

    // ===== 加权评分 =====
    float score = W_AR     * (hit_ar  ? 1.0f : 0.0f)
                + W_VEL    * (hit_vel ? 1.0f : 0.0f)
                + W_HEIGHT * (hit_h   ? 1.0f : 0.0f);

    // ===== 时序确认 =====
    if (score >= SCORE_THRESHOLD) {
        track.consecutive_fallen++;
    } else {
        track.consecutive_fallen = std::max(0, track.consecutive_fallen - 1);
    }

    if (track.consecutive_fallen >= CONFIRM_FRAMES) {
        track.consecutive_fallen = 0;
        track.fallen_lock = LOCK_FRAMES;  // 锁定 60 帧
        track.fallen = true;
        return true;
    }

    track.fallen = false;
    return false;
}
