#include "z2c/hal/ISensorSource.h"

#if defined(Z2C_HAS_REALSENSE)
#include <librealsense2/rs.hpp>
#endif
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <regex>
#include <sstream>

namespace fs = std::filesystem;

namespace z2c {

// ─── RealSenseLiveSource & RealSenseBagSource ────────────────────────────────

#if defined(Z2C_HAS_REALSENSE)

struct RealSenseLiveSource::Impl {
    int req_w = 640;
    int req_h = 480;
    int req_fps = 30;
    bool req_imu = false;
    rs2::pipeline pipe;
    rs2::config cfg;
    std::unique_ptr<rs2::align> align;
    rs2::sensor motion_sensor;
    bool motion_started = false;
    mutable std::mutex imu_mtx;
    std::deque<ImuSample> pending_imu;
    std::atomic<bool> opened{false};
    std::atomic<bool> stop_worker{false};
    std::thread capture_thread;
    mutable std::mutex frame_mtx;
    RgbdFrame latest_frame;
    uint64_t latest_seq = 0;
    uint64_t consumed_seq = 0;
    CameraIntrinsics intr;
    std::string dev_name = "RealSense D400 (Live)";

    bool extractRgbdFromFrameset(const rs2::frameset& fs_raw, RgbdFrame& out_f) {
        rs2::frameset aligned = align ? align->process(fs_raw) : fs_raw;
        rs2::video_frame cf = aligned.get_color_frame();
        rs2::depth_frame df = aligned.get_depth_frame();
        if (!cf || !df) return false;

        const int w = cf.get_width();
        const int h = cf.get_height();
        cv::Mat raw_col(h, w, CV_8UC3, const_cast<void*>(cf.get_data()), cf.get_stride_in_bytes());
        if (cf.get_profile().format() == RS2_FORMAT_RGB8) {
            cv::cvtColor(raw_col, out_f.rgb, cv::COLOR_RGB2BGR);
        } else {
            out_f.rgb = raw_col.clone();
        }

        cv::Mat d16(df.get_height(), df.get_width(), CV_16UC1,
                    const_cast<void*>(df.get_data()), df.get_stride_in_bytes());
        if (d16.cols != w || d16.rows != h) {
            cv::resize(d16, out_f.depth_z16, cv::Size(w, h), 0.0, 0.0, cv::INTER_NEAREST);
        } else {
            out_f.depth_z16 = d16.clone();
        }

        out_f.intrinsics = intr.scaledTo(w, h);
        out_f.width = static_cast<uint32_t>(w);
        out_f.height = static_cast<uint32_t>(h);
        out_f.color_stride_bytes = static_cast<uint32_t>(out_f.rgb.step[0]);
        out_f.depth_stride_bytes = static_cast<uint32_t>(out_f.depth_z16.step[0]);
        out_f.depth_scale = intr.depth_scale;
        out_f.rgb_timestamp_ms = cf.get_timestamp();
        out_f.depth_timestamp_ms = df.get_timestamp();
        {
            std::lock_guard<std::mutex> lk(imu_mtx);
            out_f.imu_samples.assign(pending_imu.begin(), pending_imu.end());
            pending_imu.clear();
        }
        return out_f.valid() && !out_f.rgb.empty();
    }

    void captureLoop() {
        uint64_t err_cnt = 0;
        while (!stop_worker.load(std::memory_order_acquire)) {
            try {
                rs2::frameset fs_raw;
                if (!pipe.try_wait_for_frames(&fs_raw, 500)) continue;
                RgbdFrame next_f;
                if (!extractRgbdFromFrameset(fs_raw, next_f)) continue;

                std::lock_guard<std::mutex> lk(frame_mtx);
                latest_frame = std::move(next_f);
                ++latest_seq;
            } catch (const rs2::error& e) {
                if (++err_cnt <= 5 || (err_cnt % 100 == 0)) {
                    std::cerr << "[RealSenseLiveSource] rs2::error: " << e.what() << "\n";
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            } catch (const std::exception& e) {
                if (++err_cnt <= 5 || (err_cnt % 100 == 0)) {
                    std::cerr << "[RealSenseLiveSource] exception: " << e.what() << "\n";
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
    }
};

RealSenseLiveSource::RealSenseLiveSource(int width, int height, int fps, bool enable_imu)
    : _impl(std::make_unique<Impl>()) {
    _impl->req_w = width;
    _impl->req_h = height;
    _impl->req_fps = fps;
    _impl->req_imu = enable_imu;
}

RealSenseLiveSource::~RealSenseLiveSource() { close(); }

bool RealSenseLiveSource::open() {
    if (_impl->opened) return true;

    auto startAndWarmup = [&](int w, int h, int fps, bool use_default_profile, RgbdFrame& first_frame) -> bool {
        try {
            _impl->cfg = rs2::config();
            if (!use_default_profile) {
                _impl->cfg.enable_stream(RS2_STREAM_COLOR, w, h, RS2_FORMAT_RGB8, fps);
                _impl->cfg.enable_stream(RS2_STREAM_DEPTH, w, h, RS2_FORMAT_Z16, fps);
            }
            rs2::pipeline_profile profile = use_default_profile ? _impl->pipe.start() : _impl->pipe.start(_impl->cfg);

            _impl->align = std::make_unique<rs2::align>(RS2_STREAM_COLOR);
            auto dev = profile.get_device();
            if (dev.supports(RS2_CAMERA_INFO_NAME)) {
                _impl->dev_name = dev.get_info(RS2_CAMERA_INFO_NAME);
            }
            double d_scale = 0.001;
            try {
                d_scale = dev.first<rs2::depth_sensor>().get_depth_scale();
            } catch (...) {}

            auto vsp = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
            const rs2_intrinsics rs_intr = vsp.get_intrinsics();
            _impl->intr = CameraIntrinsics(rs_intr.width, rs_intr.height,
                                           rs_intr.fx, rs_intr.fy,
                                           rs_intr.ppx, rs_intr.ppy, d_scale);

            bool got_first = false;
            for (int i = 0; i < 6; ++i) {
                rs2::frameset warmup;
                if (_impl->pipe.try_wait_for_frames(&warmup, 500)) {
                    RgbdFrame tmp;
                    if (_impl->extractRgbdFromFrameset(warmup, tmp)) {
                        first_frame = std::move(tmp);
                        got_first = true;
                        if (i >= 2) break;
                    }
                }
            }
            if (!got_first) {
                try { _impl->pipe.stop(); } catch (...) {}
                return false;
            }
            return true;
        } catch (const std::exception& e) {
            std::cerr << "[RealSenseLiveSource] start (" << w << "x" << h << "@" << fps
                      << ", def=" << use_default_profile << ") failed: " << e.what() << "\n";
            try { _impl->pipe.stop(); } catch (...) {}
            return false;
        }
    };

    RgbdFrame first_frame;
    bool ok = startAndWarmup(_impl->req_w, _impl->req_h, _impl->req_fps, false, first_frame);
    if (!ok) {
        std::cerr << "[RealSenseLiveSource] Retrying 640x480 @ 15 FPS (USB 2.1 / low-bandwidth fallback)...\n";
        ok = startAndWarmup(640, 480, 15, false, first_frame);
    }
    if (!ok) {
        std::cerr << "[RealSenseLiveSource] Retrying default RealSense stream profile...\n";
        ok = startAndWarmup(0, 0, 0, true, first_frame);
    }
    if (!ok) return false;

    if (_impl->req_imu) {
        try {
            auto dev = _impl->pipe.get_active_profile().get_device();
            bool found_motion = false;
            for (auto&& s : dev.query_sensors()) {
                if (!s.is<rs2::motion_sensor>()) continue;
                std::vector<rs2::stream_profile> chosen;
                bool has_accel = false, has_gyro = false;
                for (const auto& sp : s.get_stream_profiles()) {
                    if (sp.format() != RS2_FORMAT_MOTION_XYZ32F) continue;
                    if (!has_accel && sp.stream_type() == RS2_STREAM_ACCEL) {
                        chosen.push_back(sp);
                        has_accel = true;
                    } else if (!has_gyro && sp.stream_type() == RS2_STREAM_GYRO) {
                        chosen.push_back(sp);
                        has_gyro = true;
                    }
                }
                if (!chosen.empty()) {
                    s.open(chosen);
                    Impl* impl_ptr = _impl.get();
                    s.start([impl_ptr](rs2::frame f) {
                        if (auto mf = f.as<rs2::motion_frame>()) {
                            const rs2_vector md = mf.get_motion_data();
                            ImuSample sample;
                            sample.timestamp_ns = static_cast<uint64_t>(std::max(0.0, mf.get_timestamp()) * 1e6);
                            sample.is_accel = (f.get_profile().stream_type() == RS2_STREAM_ACCEL);
                            sample.data = cv::Vec3d(md.x, md.y, md.z);
                            std::lock_guard<std::mutex> lk(impl_ptr->imu_mtx);
                            if (impl_ptr->pending_imu.size() >= 512) {
                                impl_ptr->pending_imu.pop_front();
                            }
                            impl_ptr->pending_imu.push_back(sample);
                        }
                    });
                    _impl->motion_sensor = s;
                    _impl->motion_started = true;
                    found_motion = true;
                    break;
                }
            }
            if (!found_motion) {
                std::cerr << "[RealSenseLiveSource] Connected device has no hardware IMU sensor; continuing RGB-D without IMU.\n";
            }
        } catch (const std::exception& e) {
            std::cerr << "[RealSenseLiveSource] IMU stream unavailable (" << e.what() << "); continuing RGB-D without IMU.\n";
            if (_impl->motion_started) {
                try { _impl->motion_sensor.stop(); } catch (...) {}
                try { _impl->motion_sensor.close(); } catch (...) {}
                _impl->motion_started = false;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(_impl->frame_mtx);
        _impl->latest_frame = std::move(first_frame);
        _impl->latest_seq = 1;
        _impl->consumed_seq = 0;
    }
    _impl->stop_worker.store(false, std::memory_order_release);
    _impl->opened.store(true, std::memory_order_release);
    _impl->capture_thread = std::thread(&Impl::captureLoop, _impl.get());
    return true;
}

void RealSenseLiveSource::close() {
    _impl->stop_worker.store(true, std::memory_order_release);
    if (_impl->capture_thread.joinable()) {
        _impl->capture_thread.join();
    }
    if (_impl->motion_started) {
        try { _impl->motion_sensor.stop(); } catch (...) {}
        try { _impl->motion_sensor.close(); } catch (...) {}
        _impl->motion_started = false;
    }
    {
        std::lock_guard<std::mutex> lk(_impl->imu_mtx);
        _impl->pending_imu.clear();
    }
    if (_impl->opened.exchange(false)) {
        try { _impl->pipe.stop(); } catch (...) {}
    }
}

bool RealSenseLiveSource::isOpen() const { return _impl->opened.load(std::memory_order_acquire); }
CameraIntrinsics RealSenseLiveSource::intrinsics() const { return _impl->intr; }
std::string RealSenseLiveSource::deviceName() const { return _impl->dev_name; }

bool RealSenseLiveSource::grabFrame(RgbdFrame& out_frame) {
    if (!_impl->opened.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lk(_impl->frame_mtx);
    if (_impl->latest_seq == 0 || _impl->latest_seq == _impl->consumed_seq || !_impl->latest_frame.valid()) {
        return false;
    }
    _impl->consumed_seq = _impl->latest_seq;
    out_frame = _impl->latest_frame;
    return true;
}

// ─── RealSenseBagSource ─────────────────────────────────────────────────────

struct RealSenseBagSource::Impl {
    std::string bag_path;
    bool realtime = false;
    bool loop = false;
    rs2::pipeline pipe;
    rs2::config cfg;
    std::unique_ptr<rs2::align> align;
    bool opened = false;
    CameraIntrinsics intr;
    int est_frames = -1;
    uint64_t last_frame_num = 0;

    // Background 3-frame aligned prefetch ring so UI never blocks on rs2::align or wait_for_frames!
    std::thread prefetch_thread;
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<RgbdFrame> prefetched;
    bool stop_prefetch = false;
    bool eof_reached = false;

    bool decodeOne(RgbdFrame& out_frame) {
        try {
            rs2::frameset fs_raw;
            if (!pipe.poll_for_frames(&fs_raw)) {
                if (!pipe.try_wait_for_frames(&fs_raw, 450)) {
                    return false;
                }
            }
            rs2::video_frame raw_cf = fs_raw.get_color_frame();
            if (!loop && raw_cf) {
                const uint64_t fnum = raw_cf.get_frame_number();
                if (last_frame_num > 0 && fnum < last_frame_num) {
                    return false;
                }
                last_frame_num = fnum;
            }
            rs2::frameset aligned = align ? align->process(fs_raw) : fs_raw;
            rs2::video_frame cf = aligned.get_color_frame();
            rs2::depth_frame df = aligned.get_depth_frame();
            if (!cf || !df) return false;

            const int w = cf.get_width();
            const int h = cf.get_height();
            cv::Mat raw_c(h, w, CV_8UC3, const_cast<void*>(cf.get_data()), cf.get_stride_in_bytes());
            if (cf.get_profile().format() == RS2_FORMAT_RGB8) {
                cv::cvtColor(raw_c, out_frame.rgb, cv::COLOR_RGB2BGR);
            } else {
                out_frame.rgb = raw_c.clone();
            }

            cv::Mat raw_d(df.get_height(), df.get_width(), CV_16UC1,
                          const_cast<void*>(df.get_data()), df.get_stride_in_bytes());
            if (raw_d.cols != w || raw_d.rows != h) {
                cv::resize(raw_d, out_frame.depth_z16, cv::Size(w, h), 0.0, 0.0, cv::INTER_NEAREST);
            } else {
                out_frame.depth_z16 = raw_d.clone();
            }

            out_frame.intrinsics = intr.scaledTo(w, h);
            out_frame.width = static_cast<uint32_t>(w);
            out_frame.height = static_cast<uint32_t>(h);
            out_frame.color_stride_bytes = static_cast<uint32_t>(out_frame.rgb.step[0]);
            out_frame.depth_stride_bytes = static_cast<uint32_t>(out_frame.depth_z16.step[0]);
            out_frame.depth_scale = intr.depth_scale;
            out_frame.rgb_timestamp_ms = cf.get_timestamp();
            out_frame.depth_timestamp_ms = df.get_timestamp();
            return true;
        } catch (...) {
            return false;
        }
    }

    void prefetchLoop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&] { return stop_prefetch || prefetched.size() < 3; });
                if (stop_prefetch) break;
            }
            RgbdFrame f;
            if (decodeOne(f) && f.valid()) {
                std::lock_guard<std::mutex> lk(q_mtx);
                prefetched.push_back(std::move(f));
                q_cv.notify_all();
            } else {
                std::lock_guard<std::mutex> lk(q_mtx);
                eof_reached = true;
                q_cv.notify_all();
                break;
            }
        }
    }
};

RealSenseBagSource::RealSenseBagSource(std::string bag_path, bool realtime_pacing, bool loop)
    : _impl(std::make_unique<Impl>()) {
    _impl->bag_path = std::move(bag_path);
    _impl->realtime = realtime_pacing;
    _impl->loop = loop;
}

RealSenseBagSource::~RealSenseBagSource() { close(); }

bool RealSenseBagSource::open() {
    if (_impl->opened) return true;
    bool pipe_started = false;
    try {
        _impl->cfg = rs2::config();
        _impl->cfg.enable_device_from_file(_impl->bag_path, false);
        auto profile = _impl->pipe.start(_impl->cfg);
        pipe_started = true;
        _impl->align = std::make_unique<rs2::align>(RS2_STREAM_COLOR);

        auto dev = profile.get_device();
        if (auto pb = dev.as<rs2::playback>()) {
            pb.set_real_time(_impl->realtime);
            const auto dur_ms = std::chrono::duration_cast<std::chrono::milliseconds>(pb.get_duration()).count();
            if (dur_ms > 0) {
                _impl->est_frames = std::max(1, static_cast<int>(std::round(dur_ms * 30.0 / 1000.0)));
            }
        }
        _impl->last_frame_num = 0;

        double d_scale = 0.001;
        try {
            d_scale = dev.first<rs2::depth_sensor>().get_depth_scale();
        } catch (...) {}

        auto vsp = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
        const rs2_intrinsics rs_intr = vsp.get_intrinsics();
        _impl->intr = CameraIntrinsics(rs_intr.width, rs_intr.height,
                                       rs_intr.fx, rs_intr.fy,
                                       rs_intr.ppx, rs_intr.ppy, d_scale);
        _impl->prefetched.clear();
        _impl->stop_prefetch = false;
        _impl->eof_reached = false;
        _impl->opened = true;
        _impl->prefetch_thread = std::thread(&Impl::prefetchLoop, _impl.get());
        return true;
    } catch (const std::exception& e) {
        if (pipe_started) {
            try { _impl->pipe.stop(); } catch (...) {}
        }
        std::cerr << "[RealSenseBagSource] open failed: " << e.what() << "\n";
        return false;
    }
}

void RealSenseBagSource::close() {
    {
        std::lock_guard<std::mutex> lk(_impl->q_mtx);
        _impl->stop_prefetch = true;
    }
    _impl->q_cv.notify_all();
    if (_impl->prefetch_thread.joinable()) {
        _impl->prefetch_thread.join();
    }
    if (_impl->opened) {
        try { _impl->pipe.stop(); } catch (...) {}
        _impl->opened = false;
    }
    _impl->prefetched.clear();
}

bool RealSenseBagSource::isOpen() const { return _impl->opened; }
CameraIntrinsics RealSenseBagSource::intrinsics() const { return _impl->intr; }
std::string RealSenseBagSource::deviceName() const { return "Bag(" + _impl->bag_path + ")"; }
int RealSenseBagSource::estimatedTotalFrames() const { return _impl->est_frames; }

bool RealSenseBagSource::grabFrame(RgbdFrame& out_frame) {
    if (!_impl->opened) return false;
    {
        std::unique_lock<std::mutex> lk(_impl->q_mtx);
        _impl->q_cv.wait_for(lk, std::chrono::milliseconds(500), [&] {
            return !_impl->prefetched.empty() || _impl->eof_reached || _impl->stop_prefetch;
        });
        if (!_impl->prefetched.empty()) {
            out_frame = std::move(_impl->prefetched.front());
            _impl->prefetched.pop_front();
            _impl->q_cv.notify_one();
            return true;
        }
    }
    if (_impl->loop) {
        close();
        if (open()) return grabFrame(out_frame);
    }
    return false;
}

#else

struct RealSenseLiveSource::Impl {
    int req_w = 640;
    int req_h = 480;
    int req_fps = 30;
    bool req_imu = false;
};

RealSenseLiveSource::RealSenseLiveSource(int width, int height, int fps, bool enable_imu)
    : _impl(std::make_unique<Impl>()) {
    _impl->req_w = width;
    _impl->req_h = height;
    _impl->req_fps = fps;
    _impl->req_imu = enable_imu;
}

RealSenseLiveSource::~RealSenseLiveSource() = default;

bool RealSenseLiveSource::open() {
    std::cerr << "[RealSenseLiveSource] Built without librealsense2 support (Z2C_WITH_REALSENSE=OFF).\n";
    return false;
}

void RealSenseLiveSource::close() {}
bool RealSenseLiveSource::isOpen() const { return false; }
CameraIntrinsics RealSenseLiveSource::intrinsics() const { return CameraIntrinsics{}; }
bool RealSenseLiveSource::grabFrame(RgbdFrame&) { return false; }
std::string RealSenseLiveSource::deviceName() const { return "RealSense (disabled)"; }

struct RealSenseBagSource::Impl {
    std::string bag_path;
};

RealSenseBagSource::RealSenseBagSource(std::string bag_path, bool /*realtime_pacing*/, bool /*loop*/)
    : _impl(std::make_unique<Impl>()) {
    _impl->bag_path = std::move(bag_path);
}

RealSenseBagSource::~RealSenseBagSource() = default;

bool RealSenseBagSource::open() {
    std::cerr << "[RealSenseBagSource] Built without librealsense2 support (Z2C_WITH_REALSENSE=OFF).\n";
    return false;
}

void RealSenseBagSource::close() {}
bool RealSenseBagSource::isOpen() const { return false; }
CameraIntrinsics RealSenseBagSource::intrinsics() const { return CameraIntrinsics{}; }
std::string RealSenseBagSource::deviceName() const { return "Bag(" + _impl->bag_path + ", disabled)"; }
int RealSenseBagSource::estimatedTotalFrames() const { return -1; }
bool RealSenseBagSource::grabFrame(RgbdFrame&) { return false; }

#endif  // Z2C_HAS_REALSENSE

// ─── FolderDatasetSource ────────────────────────────────────────────────────

FolderDatasetSource::FolderDatasetSource(std::string session_dir, bool loop)
    : _session_dir(std::move(session_dir)), _loop(loop) {}

bool FolderDatasetSource::open() {
    _rgb_files.clear();
    _depth_files.clear();
    _imu_samples.clear();
    _cursor = 0;
    _imu_cursor = 0;

    const fs::path base(_session_dir);
    const fs::path rgb_dir = base / "rgb";
    fs::path depth_dir = base / "depth_raw";
    if (!fs::is_directory(depth_dir)) depth_dir = base / "depth";
    if (!fs::is_directory(rgb_dir) || !fs::is_directory(depth_dir)) return false;

    std::vector<fs::path> rgbs;
    for (const auto& entry : fs::directory_iterator(rgb_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string ext = entry.path().extension().string();
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
            rgbs.push_back(entry.path());
        }
    }
    std::sort(rgbs.begin(), rgbs.end());
    for (const auto& rp : rgbs) {
        const fs::path dp = depth_dir / (rp.stem().string() + ".png");
        if (fs::exists(dp)) {
            _rgb_files.push_back(rp.string());
            _depth_files.push_back(dp.string());
        }
    }
    if (_rgb_files.empty()) return false;

    // Parse intrinsics.json if available
    _intrinsics = CameraIntrinsics(640, 480, 615.0, 615.0, 320.0, 240.0, 0.001);
    const fs::path intr_path = base / "intrinsics.json";
    if (fs::exists(intr_path)) {
        std::ifstream in(intr_path);
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        auto parseNum = [&](const std::string& key, double def_val) -> double {
            std::regex re("\"" + key + "\"\\s*:\\s*([-+]?[0-9]*\\.?[0-9]+([eE][-+]?[0-9]+)?)");
            std::smatch m;
            if (std::regex_search(content, m, re)) return std::stod(m[1].str());
            return def_val;
        };
        const int w = static_cast<int>(parseNum("width", 640));
        const int h = static_cast<int>(parseNum("height", 480));
        const double fx = parseNum("fx", 615.0);
        const double fy = parseNum("fy", 615.0);
        const double cx = parseNum("cx", parseNum("ppx", w * 0.5));
        const double cy = parseNum("cy", parseNum("ppy", h * 0.5));
        double ds = parseNum("depth_scale", 1000.0);
        if (ds > 1.0) ds = 1.0 / ds; // convert 1000.0 units/m -> 0.001 m/unit
        _intrinsics = CameraIntrinsics(w, h, fx, fy, cx, cy, ds);
    } else {
        std::cerr << "[FolderDatasetSource] Warning: intrinsics.json missing in "
                  << _session_dir << "; using scaled default profile.\n";
    }

    // Scale base intrinsics to the actual first-frame resolution so intrinsics() matches frame dimensions
    cv::Mat probe_bgr = cv::imread(_rgb_files[0], cv::IMREAD_COLOR);
    if (!probe_bgr.empty()) {
        _intrinsics = _intrinsics.scaledTo(probe_bgr.cols, probe_bgr.rows);
    }

    // Parse imu.csv (timestamp_ns,type,x,y,z) if recorded in the session
    const fs::path imu_path = base / "imu.csv";
    if (fs::exists(imu_path)) {
        std::ifstream imu_in(imu_path);
        std::string line;
        while (std::getline(imu_in, line)) {
            if (line.empty() || line.find("timestamp") != std::string::npos) continue;
            std::stringstream ss(line);
            std::string tok_ts, tok_type, tok_x, tok_y, tok_z;
            if (!std::getline(ss, tok_ts, ',')) continue;
            if (!std::getline(ss, tok_type, ',')) continue;
            if (!std::getline(ss, tok_x, ',')) continue;
            if (!std::getline(ss, tok_y, ',')) continue;
            if (!std::getline(ss, tok_z, ',')) continue;
            try {
                ImuSample sample;
                sample.timestamp_ns = std::stoull(tok_ts);
                sample.is_accel = (tok_type.find("gyro") == std::string::npos);
                sample.data = cv::Vec3d(std::stod(tok_x), std::stod(tok_y), std::stod(tok_z));
                if (std::isfinite(sample.data[0]) && std::isfinite(sample.data[1]) && std::isfinite(sample.data[2])) {
                    _imu_samples.push_back(sample);
                }
            } catch (...) {
                continue;
            }
        }
        std::stable_sort(_imu_samples.begin(), _imu_samples.end(),
                         [](const ImuSample& a, const ImuSample& b) {
                             return a.timestamp_ns < b.timestamp_ns;
                         });
    }

    _opened = true;
    return true;
}

void FolderDatasetSource::close() { _opened = false; }

bool FolderDatasetSource::grabFrame(RgbdFrame& out_frame) {
    if (!_opened || _rgb_files.empty()) return false;
    if (_cursor >= _rgb_files.size()) {
        if (_loop) {
            _cursor = 0;
            _imu_cursor = 0;
        } else {
            return false;
        }
    }

    const size_t frame_idx = _cursor;
    cv::Mat bgr = cv::imread(_rgb_files[_cursor], cv::IMREAD_COLOR);
    cv::Mat d16 = cv::imread(_depth_files[_cursor], cv::IMREAD_UNCHANGED);
    ++_cursor;
    if (bgr.empty() || d16.empty() || d16.type() != CV_16UC1) return false;

    if (d16.cols != bgr.cols || d16.rows != bgr.rows) {
        cv::resize(d16, d16, bgr.size(), 0.0, 0.0, cv::INTER_NEAREST);
    }

    out_frame.rgb = std::move(bgr);
    out_frame.depth_z16 = std::move(d16);
    out_frame.width = static_cast<uint32_t>(out_frame.rgb.cols);
    out_frame.height = static_cast<uint32_t>(out_frame.rgb.rows);
    out_frame.intrinsics = _intrinsics.scaledTo(out_frame.rgb.cols, out_frame.rgb.rows);
    out_frame.depth_scale = out_frame.intrinsics.depth_scale;
    out_frame.color_stride_bytes = static_cast<uint32_t>(out_frame.rgb.step[0]);
    out_frame.depth_stride_bytes = static_cast<uint32_t>(out_frame.depth_z16.step[0]);
    out_frame.rgb_timestamp_ms = static_cast<double>(_cursor) * 33.333;
    out_frame.depth_timestamp_ms = out_frame.rgb_timestamp_ms;

    out_frame.imu_samples.clear();
    if (!_imu_samples.empty() && _imu_cursor < _imu_samples.size()) {
        const size_t total_frames = _rgb_files.size();
        if (total_frames <= 1 || frame_idx + 1 >= total_frames) {
            out_frame.imu_samples.assign(_imu_samples.begin() + static_cast<std::ptrdiff_t>(_imu_cursor),
                                         _imu_samples.end());
            _imu_cursor = _imu_samples.size();
        } else {
            const uint64_t t0 = _imu_samples.front().timestamp_ns;
            const uint64_t t1 = _imu_samples.back().timestamp_ns;
            if (t1 > t0) {
                const uint64_t win_end = t0 + ((t1 - t0) * (frame_idx + 1)) / total_frames;
                while (_imu_cursor < _imu_samples.size() && _imu_samples[_imu_cursor].timestamp_ns <= win_end) {
                    out_frame.imu_samples.push_back(_imu_samples[_imu_cursor++]);
                }
            } else {
                const size_t target_end = (_imu_samples.size() * (frame_idx + 1)) / total_frames;
                while (_imu_cursor < target_end && _imu_cursor < _imu_samples.size()) {
                    out_frame.imu_samples.push_back(_imu_samples[_imu_cursor++]);
                }
            }
        }
    }
    return true;
}

// ─── AsyncRingRecorder ──────────────────────────────────────────────────────

AsyncRingRecorder::~AsyncRingRecorder() {
    if (isRecording()) stop();
}

bool AsyncRingRecorder::start(const std::string& session_dir,
                              const CameraIntrinsics& intr,
                              int min_interval_ms,
                              size_t max_queue_size) {
    if (isRecording() || session_dir.empty() || !intr.valid() ||
        intr.depth_scale <= 1e-9 || !std::isfinite(intr.depth_scale)) {
        return false;
    }
    try {
        fs::create_directories(fs::path(session_dir) / "rgb");
        fs::create_directories(fs::path(session_dir) / "depth_raw");
    } catch (...) {
        return false;
    }

    _session_dir = session_dir;
    _intrinsics = intr;
    _min_interval_ms = std::max(0, min_interval_ms);
    _max_queue_size = std::max<size_t>(8, max_queue_size);
    _saved_count.store(0);
    _dropped_count.store(0);
    _next_index = 0;
    _poses.clear();
    _queue.clear();
    _stop_req.store(false);

    // Atomically write intrinsics.json compatible with both Zero2CAD and Python tools; fail-fast on I/O error
    const fs::path tmp_intr = fs::path(session_dir) / "intrinsics.json.tmp";
    const fs::path dst_intr = fs::path(session_dir) / "intrinsics.json";
    bool ok_io = false;
    {
        std::ofstream intr_out(tmp_intr);
        if (intr_out.is_open()) {
            const double inv_scale = 1.0 / intr.depth_scale;
            intr_out << std::fixed << std::setprecision(6)
                     << "{\n"
                     << "  \"width\": " << intr.width << ",\n"
                     << "  \"height\": " << intr.height << ",\n"
                     << "  \"fx\": " << intr.fx << ",\n"
                     << "  \"fy\": " << intr.fy << ",\n"
                     << "  \"cx\": " << intr.principalX() << ",\n"
                     << "  \"cy\": " << intr.principalY() << ",\n"
                     << "  \"depth_scale\": " << inv_scale << "\n"
                     << "}\n";
            intr_out.flush();
            ok_io = intr_out.good();
        }
    }
    std::error_code ec;
    if (ok_io) {
        fs::rename(tmp_intr, dst_intr, ec);
        if (ec) ok_io = false;
    }
    if (!ok_io) {
        fs::remove(tmp_intr, ec);
        return false;
    }

    _last_enqueue = std::chrono::steady_clock::now() - std::chrono::hours(1);
    _recording.store(true, std::memory_order_release);
    _worker = std::thread(&AsyncRingRecorder::writerLoop, this);
    return true;
}

void AsyncRingRecorder::enqueue(const RgbdFrame& frame, const cv::Matx44d& pose_c2w) {
    if (!isRecording() || !frame.valid() || frame.rgb.empty()) return;

    const auto now = std::chrono::steady_clock::now();
    const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(now - _last_enqueue).count();
    if (dt < _min_interval_ms) return;
    _last_enqueue = now;

    std::lock_guard<std::mutex> lk(_mtx);
    if (_queue.size() >= _max_queue_size) {
        _queue.pop_front(); // Ring-buffer drop oldest to bound RAM strictly
        _dropped_count.fetch_add(1, std::memory_order_relaxed);
    }

    Packet pkt;
    pkt.index = _next_index++;
    pkt.bgr = frame.rgb.clone();
    pkt.depth_u16 = frame.depth_z16.clone();
    pkt.pose = pose_c2w;
    pkt.imu = frame.imu_samples;
    _queue.push_back(std::move(pkt));
    _cv.notify_one();
}

int AsyncRingRecorder::stop() {
    if (!isRecording()) return _saved_count.load();
    _stop_req.store(true, std::memory_order_release);
    _cv.notify_all();
    if (_worker.joinable()) _worker.join();
    _recording.store(false, std::memory_order_release);

    std::ofstream pout(fs::path(_session_dir) / "poses.json");
    if (pout.is_open()) {
        pout << "{\n";
        for (size_t i = 0; i < _poses.size(); ++i) {
            char key[32];
            std::snprintf(key, sizeof(key), "cam_%03d", _poses[i].first);
            const auto& M = _poses[i].second;
            pout << "  \"" << key << "\": [";
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    pout << M(r, c) << ((r == 3 && c == 3) ? "" : ", ");
                }
            }
            pout << "]" << (i + 1 < _poses.size() ? "," : "") << "\n";
        }
        pout << "}\n";
    }
    return _saved_count.load();
}

void AsyncRingRecorder::writerLoop() {
    std::ofstream imu_out(fs::path(_session_dir) / "imu.csv");
    if (imu_out.is_open()) {
        imu_out << "timestamp_ns,type,x,y,z\n";
    }

    const std::vector<int> png_fast = {cv::IMWRITE_PNG_COMPRESSION, 1};
    while (true) {
        Packet pkt;
        {
            std::unique_lock<std::mutex> lk(_mtx);
            _cv.wait(lk, [&] { return !_queue.empty() || _stop_req.load(std::memory_order_acquire); });
            if (_queue.empty() && _stop_req.load(std::memory_order_acquire)) break;
            pkt = std::move(_queue.front());
            _queue.pop_front();
        }

        char stem[32];
        std::snprintf(stem, sizeof(stem), "%06d.png", pkt.index);
        const std::string rgb_path = (fs::path(_session_dir) / "rgb" / stem).string();
        const std::string dep_path = (fs::path(_session_dir) / "depth_raw" / stem).string();

        if (cv::imwrite(rgb_path, pkt.bgr, png_fast) && cv::imwrite(dep_path, pkt.depth_u16, png_fast)) {
            _poses.emplace_back(pkt.index, pkt.pose);
            _saved_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (imu_out.is_open()) {
            for (const auto& s : pkt.imu) {
                imu_out << s.timestamp_ns << "," << (s.is_accel ? "accel" : "gyro") << ","
                        << s.data[0] << "," << s.data[1] << "," << s.data[2] << "\n";
            }
        }
    }
}

// ─── StaticRgbdPairSource ───────────────────────────────────────────────────

StaticRgbdPairSource::StaticRgbdPairSource(std::string rgb_path,
                                           std::string depth_path,
                                           const CameraIntrinsics& explicit_intr)
    : _rgb_path(std::move(rgb_path)), _depth_path(std::move(depth_path)), _intrinsics(explicit_intr) {}

CameraIntrinsics StaticRgbdPairSource::autoDetectIntrinsics(const std::string& rgb_path, int img_w, int img_h) {
    const double def_fx = 0.955 * static_cast<double>(std::max(1, img_w));
    CameraIntrinsics intr(img_w, img_h, def_fx, def_fx, img_w * 0.5, img_h * 0.5, 0.001);

    const fs::path rp(rgb_path);
    const fs::path dir = rp.parent_path();
    const std::vector<fs::path> json_cands = {
        dir / "intrinsics.json",
        dir.parent_path() / "intrinsics.json",
        dir / "camera.json",
        dir.parent_path() / "camera.json"
    };
    for (const auto& jc : json_cands) {
        if (!fs::exists(jc)) continue;
        std::ifstream in(jc);
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        auto parseNum = [&](const std::string& key, double def_val) -> double {
            std::regex re("\"" + key + "\"\\s*:\\s*([-+]?[0-9]*\\.?[0-9]+([eE][-+]?[0-9]+)?)");
            std::smatch m;
            if (std::regex_search(content, m, re)) return std::stod(m[1].str());
            return def_val;
        };
        const double fx = parseNum("fx", 0.0);
        const double fy = parseNum("fy", fx);
        if (fx > 50.0) {
            const int cal_w = static_cast<int>(parseNum("width", img_w));
            const int cal_h = static_cast<int>(parseNum("height", img_h));
            const double cx = parseNum("cx", parseNum("ppx", cal_w * 0.5));
            const double cy = parseNum("cy", parseNum("ppy", cal_h * 0.5));
            double ds = parseNum("depth_scale", 0.001);
            if (ds > 1.0) ds = 1.0 / ds;
            return CameraIntrinsics(cal_w, cal_h, fx, fy, cx, cy, ds).scaledTo(img_w, img_h);
        }
    }

    // Companion dump_meta.txt support (from TMCAD debug snapshots)
    const fs::path meta_txt = dir / "dump_meta.txt";
    if (fs::exists(meta_txt)) {
        std::ifstream in(meta_txt);
        std::string line;
        int cal_w = img_w, cal_h = img_h;
        double fx = intr.fx, fy = intr.fy, cx = intr.cx, cy = intr.cy, ds = intr.depth_scale;
        while (std::getline(in, line)) {
            const auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = line.substr(0, eq);
            const double v = std::atof(line.substr(eq + 1).c_str());
            if (k.find("width") != std::string::npos && v >= 16.0) cal_w = static_cast<int>(std::round(v));
            else if (k.find("height") != std::string::npos && v >= 16.0) cal_h = static_cast<int>(std::round(v));
            else if (k.find("fx") != std::string::npos && v > 50.0) fx = v;
            else if (k.find("fy") != std::string::npos && v > 50.0) fy = v;
            else if ((k.find("cx") != std::string::npos || k.find("ppx") != std::string::npos) && v > 1.0) cx = v;
            else if ((k.find("cy") != std::string::npos || k.find("ppy") != std::string::npos) && v > 1.0) cy = v;
            else if (k.find("depth_scale") != std::string::npos && v > 0.0) ds = (v > 1.0) ? (1.0 / v) : v;
        }
        return CameraIntrinsics(cal_w, cal_h, fx, fy, cx, cy, ds).scaledTo(img_w, img_h);
    }

    return intr;
}

bool StaticRgbdPairSource::open() {
    cv::Mat bgr = cv::imread(_rgb_path, cv::IMREAD_COLOR);
    cv::Mat d16 = cv::imread(_depth_path, cv::IMREAD_UNCHANGED);
    if (bgr.empty() || d16.empty()) return false;

    if (d16.type() == CV_32FC1) {
        cv::Mat conv;
        d16.convertTo(conv, CV_16UC1, 1000.0);
        d16 = std::move(conv);
    } else if (d16.type() != CV_16UC1) {
        return false;
    }

    if (d16.cols != bgr.cols || d16.rows != bgr.rows) {
        cv::resize(d16, d16, bgr.size(), 0.0, 0.0, cv::INTER_NEAREST);
    }

    if (_intrinsics.fx <= 50.0) {
        _intrinsics = autoDetectIntrinsics(_rgb_path, bgr.cols, bgr.rows);
    } else {
        _intrinsics = _intrinsics.scaledTo(bgr.cols, bgr.rows);
    }

    _cached_frame.rgb = std::move(bgr);
    _cached_frame.depth_z16 = std::move(d16);
    _cached_frame.width = static_cast<uint32_t>(_cached_frame.rgb.cols);
    _cached_frame.height = static_cast<uint32_t>(_cached_frame.rgb.rows);
    _cached_frame.intrinsics = _intrinsics;
    _cached_frame.depth_scale = _intrinsics.depth_scale;
    _cached_frame.color_stride_bytes = static_cast<uint32_t>(_cached_frame.rgb.step[0]);
    _cached_frame.depth_stride_bytes = static_cast<uint32_t>(_cached_frame.depth_z16.step[0]);
    _opened = true;
    return true;
}

bool StaticRgbdPairSource::grabFrame(RgbdFrame& out_frame) {
    if (!_opened || !_cached_frame.valid()) return false;
    out_frame = _cached_frame;
    out_frame.rgb = _cached_frame.rgb.clone();
    out_frame.depth_z16 = _cached_frame.depth_z16.clone();
    return true;
}

} // namespace z2c
