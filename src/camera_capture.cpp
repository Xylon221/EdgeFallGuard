#include "camera_capture.h"
#include <iostream>

CameraCapture::CameraCapture()
    : width(640), height(480), fps(30.0) {}

CameraCapture::~CameraCapture() {
    release();
}

bool CameraCapture::open(int device_index) {
    if (!cap.open(device_index)) {
        std::cerr << "Failed to open camera device " << device_index << std::endl;
        return false;
    }

    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, 30);

    width  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    fps    = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0) fps = 30.0;

    std::cout << "Camera opened: " << width << "x" << height
              << " @ " << fps << " fps" << std::endl;
    return true;
}

bool CameraCapture::read(cv::Mat &frame) {
    return cap.read(frame);
}

void CameraCapture::release() {
    if (cap.isOpened()) {
        cap.release();
    }
}

int CameraCapture::getWidth() const  { return width; }
int CameraCapture::getHeight() const { return height; }
double CameraCapture::getFPS() const { return fps; }
bool CameraCapture::isOpened() const { return cap.isOpened(); }
