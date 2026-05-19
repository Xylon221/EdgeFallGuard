#ifndef CAMERA_CAPTURE_H
#define CAMERA_CAPTURE_H

#include <opencv2/opencv.hpp>
#include <string>

class CameraCapture {
public:
    CameraCapture();
    ~CameraCapture();

    bool open(int device_index = 0);
    bool read(cv::Mat &frame);
    void release();

    int  getWidth() const;
    int  getHeight() const;
    double getFPS() const;
    bool isOpened() const;

private:
    cv::VideoCapture cap;
    int width;
    int height;
    double fps;
};

#endif
