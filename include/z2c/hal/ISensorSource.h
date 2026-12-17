#pragma once

#include "z2c/hal/RgbdFrame.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace z2c {

class ISensorSource {
public:
    virtual ~ISensorSource() = default;

    virtual bool open() = 0;
    virtual void close() = 0;
    virtual bool isOpen() const = 0;
    virtual CameraIntrinsics intrinsics() const = 0;
    virtual bool grabFrame(RgbdFrame& out_frame) = 0;
    virtual std::string deviceName() const = 0;
    virtual int estimatedTotalFrames() const { return -1; }
    virtual bool restart() {
        close();
        return open();
    }
    virtual bool hasGroundTruthPose() const { return false; }
    virtual void getGroundTruthPose(cv::Matx33d& out_R, cv::Vec3d& out_t) const {
        out_R = cv::Matx33d::eye();
        out_t = cv::Vec3d(0.0, 0.0, 0.0);
    }
};

class RealSenseLiveSource final : public ISensorSource {
public:
    RealSenseLiveSource(int width = 640, int height = 480, int fps = 30, bool enable_imu = false);
    ~RealSenseLiveSource() override;

    bool open() override;
    void close() override;
    bool isOpen() const override;
    CameraIntrinsics intrinsics() const override;
    bool grabFrame(RgbdFrame& out_frame) override;
    std::string deviceName() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

class RealSenseBagSource final : public ISensorSource {
public:
    explicit RealSenseBagSource(std::string bag_path, bool realtime_pacing = false, bool loop = false);
    ~RealSenseBagSource() override;

    bool open() override;
    void close() override;
    bool isOpen() const override;
    CameraIntrinsics intrinsics() const override;
    bool grabFrame(RgbdFrame& out_frame) override;
    std::string deviceName() const override;
    int estimatedTotalFrames() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

// Replays recorded sessions created by TMVisionary / Zero2CAD (rgb/, depth_raw/, intrinsics.json, imu.csv)
class FolderDatasetSource final : public ISensorSource {
public:
    explicit FolderDatasetSource(std::string session_dir, bool loop = false);
    ~FolderDatasetSource() override = default;

    bool open() override;
    void close() override;
    bool isOpen() const override { return _opened; }
    CameraIntrinsics intrinsics() const override { return _intrinsics; }
    bool grabFrame(RgbdFrame& out_frame) override;
    std::string deviceName() const override { return "Dataset(" + _session_dir + ")"; }
    int estimatedTotalFrames() const override { return static_cast<int>(_rgb_files.size()); }

private:
    std::string _session_dir;
    bool _loop = false;
    bool _opened = false;
    size_t _cursor = 0;
    CameraIntrinsics _intrinsics;
    std::vector<std::string> _rgb_files;
    std::vector<std::string> _depth_files;
    std::vector<ImuSample> _imu_samples;
    size_t _imu_cursor = 0;
};

// Static single RGB + 16-bit Depth image pair source (auto-loads companion intrinsics.json / dump_meta.txt)
class StaticRgbdPairSource final : public ISensorSource {
public:
    StaticRgbdPairSource(std::string rgb_path,
                         std::string depth_path,
                         const CameraIntrinsics& explicit_intr = CameraIntrinsics());
    ~StaticRgbdPairSource() override = default;

    bool open() override;
    void close() override { _opened = false; }
    bool isOpen() const override { return _opened; }
    CameraIntrinsics intrinsics() const override { return _intrinsics; }
    bool grabFrame(RgbdFrame& out_frame) override;
    std::string deviceName() const override { return "StaticRGBD(" + _rgb_path + ")"; }
    int estimatedTotalFrames() const override { return 1; }

    static CameraIntrinsics autoDetectIntrinsics(const std::string& rgb_path, int img_w, int img_h);

private:
    std::string _rgb_path;
    std::string _depth_path;
    CameraIntrinsics _intrinsics;
    RgbdFrame _cached_frame;
    bool _opened = false;
};

// Bounded-RAM asynchronous recorder writing rgb/*.png, depth_raw/*.png, intrinsics.json, imu.csv, poses.json
class AsyncRingRecorder {
public:
    AsyncRingRecorder() = default;
    ~AsyncRingRecorder();

    bool start(const std::string& session_dir,
               const CameraIntrinsics& intr,
               int min_interval_ms = 33,
               size_t max_queue_size = 48);

    void enqueue(const RgbdFrame& frame, const cv::Matx44d& pose_c2w = cv::Matx44d::eye());
    int stop();

    bool isRecording() const noexcept { return _recording.load(std::memory_order_acquire); }
    int savedCount() const noexcept { return _saved_count.load(std::memory_order_acquire); }
    int droppedCount() const noexcept { return _dropped_count.load(std::memory_order_acquire); }
    const std::string& sessionDir() const noexcept { return _session_dir; }

private:
    struct Packet {
        int index = 0;
        cv::Mat bgr;
        cv::Mat depth_u16;
        cv::Matx44d pose = cv::Matx44d::eye();
        std::vector<ImuSample> imu;
    };

    void writerLoop();

    std::string _session_dir;
    CameraIntrinsics _intrinsics;
    int _min_interval_ms = 33;
    size_t _max_queue_size = 48;

    std::atomic<bool> _recording{false};
    std::atomic<bool> _stop_req{false};
    std::atomic<int> _saved_count{0};
    std::atomic<int> _dropped_count{0};
    int _next_index = 0;

    std::chrono::steady_clock::time_point _last_enqueue;
    std::mutex _mtx;
    std::condition_variable _cv;
    std::deque<Packet> _queue;
    std::thread _worker;
    std::vector<std::pair<int, cv::Matx44d>> _poses;
};

} // namespace z2c
