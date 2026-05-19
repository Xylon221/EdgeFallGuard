#include <gtest/gtest.h>
#include <vector>
#include "fall_analyzer.h"

// 辅助: 构造 PersonBox
static PersonBox makePerson(int x, int y, int w, int h, float conf = 0.8f) {
    PersonBox p;
    p.bbox = cv::Rect(x, y, w, h);
    p.confidence = conf;
    return p;
}

// 测试: 空输入不触发
TEST(FallAnalyzer, NoPersonReturnsFalse) {
    FallAnalyzer fa;
    for (int i = 0; i < 30; i++) {
        EXPECT_FALSE(fa.update({}));
    }
}

// 测试: 站立姿势不触发 (窄高 bbox)
TEST(FallAnalyzer, StandingPersonNotFall) {
    FallAnalyzer fa;
    // 站立: 窄高 bbox, w=100, h=300
    std::vector<PersonBox> persons = { makePerson(200, 100, 100, 300) };
    for (int i = 0; i < 30; i++) {
        bool result = fa.update(persons);
        // 可能前 15 帧窗口不满, 之后稳定站立不应触发
        if (i >= 14) {
            EXPECT_FALSE(result);
        }
    }
}

// 测试: 突然宽高比变化 + 高度骤减触发跌倒
TEST(FallAnalyzer, SuddenFallDetected) {
    FallAnalyzer fa;

    // 前 15 帧: 正常站立
    for (int i = 0; i < 15; i++) {
        std::vector<PersonBox> persons = { makePerson(200, 100, 100, 300) };
        fa.update(persons);
    }

    // 后 15 帧: 跌倒 (宽扁 bbox + y 下移 + 高度减小)
    // 注意: 需要持续触发到 CONFIRM_FRAMES=10 帧
    bool detected = false;
    for (int i = 0; i < 15; i++) {
        // 宽高比: w/h = 280/120 = 2.33 > 1.3
        // 高度比: 120/300 = 0.4 < 0.55
        // 质心下坠: cy_new-cy_old 变化显著
        std::vector<PersonBox> persons = { makePerson(150, 320, 280, 120) };
        detected = fa.update(persons);
        if (detected) break;
    }
    EXPECT_TRUE(detected);
}

// 测试: 锁定期间不重复触发
TEST(FallAnalyzer, LockPeriodNoRepeat) {
    FallAnalyzer fa;

    // 站立
    for (int i = 0; i < 15; i++) {
        fa.update({ makePerson(200, 100, 100, 300) });
    }
    // 跌倒
    bool first = false;
    for (int i = 0; i < 15; i++) {
        if (fa.update({ makePerson(150, 320, 280, 120) })) {
            first = true;
            break;
        }
    }
    EXPECT_TRUE(first);

    // 锁定期间不应再触发
    bool second = false;
    for (int i = 0; i < 10; i++) {
        if (fa.update({ makePerson(150, 320, 280, 120) })) {
            second = true;
            break;
        }
    }
    EXPECT_FALSE(second);
}

// 测试: 检测不到人后重置
TEST(FallAnalyzer, ResetOnEmpty) {
    FallAnalyzer fa;

    // 站立
    for (int i = 0; i < 15; i++) {
        fa.update({ makePerson(200, 100, 100, 300) });
    }

    // 检测不到人
    for (int i = 0; i < 5; i++) {
        EXPECT_FALSE(fa.update({}));
    }

    // 重新检测到站立
    for (int i = 0; i < 30; i++) {
        EXPECT_FALSE(fa.update({ makePerson(200, 100, 100, 300) }));
    }
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
