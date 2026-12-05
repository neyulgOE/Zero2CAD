#include "UniversalPoseEstimator.h"
#include "z2c/hal/ISensorSource.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static double medianOf(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double percentileOf(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::round(p * (v.size() - 1))));
    return v[idx];
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <bag_path> <onnx_path> <out_dir> [--max-frames N] [--multi] [--temporal] [--no-overlays]\n";
        return 1;
    }

    const std::string bag_path = argv[1];
    const std::string onnx_path = argv[2];
    const std::string out_dir = argv[3];
    int max_frames = -1;
    bool multi_mode = false;
    bool use_temporal = false;
    bool save_overlays = true;

    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--max-frames" && i + 1 < argc) max_frames = std::stoi(argv[++i]);
        else if (arg == "--multi") multi_mode = true;
        else if (arg == "--temporal") use_temporal = true;
        else if (arg == "--no-overlays") save_overlays = false;
    }

    fs::create_directories(out_dir);
    if (save_overlays) fs::create_directories(fs::path(out_dir) / "overlays");

    tmcad::UniversalPoseEstimator estimator;
    if (!estimator.loadModelOnnx(onnx_path)) {
        std::cerr << "[eval_bag_pose] Failed to load ONNX: " << onnx_path << "\n";
        return 2;
    }
    estimator.setMultiInstanceMode(multi_mode, 4);
    estimator.setTemporalTrackingEnabled(use_temporal);

    z2c::RealSenseBagSource bag_src(bag_path, false);
    if (!bag_src.open()) {
        std::cerr << "[eval_bag_pose] Failed to open .bag: " << bag_path << "\n";
        return 3;
    }

    const std::string csv_path = (fs::path(out_dir) / "bag_eval.csv").string();
    std::ofstream csv(csv_path);
    csv << "frame_idx,num_accepted,accepted,confidence,rmse_mm,inlier_ratio,sil_iou,"
        << "tx,ty,tz,roll_deg,pitch_deg,yaw_deg,total_ms,method\n";

    int frame_idx = 0;
    int accepted_frames = 0;
    std::vector<double> confs, rmses_mm, latencies_ms, sil_ious;

    z2c::RgbdFrame frame;
    while ((max_frames < 0 || frame_idx < max_frames) && bag_src.grabFrame(frame)) {
        if (!frame.valid() || frame.rgb.empty()) {
            ++frame_idx;
            continue;
        }

        auto poses = estimator.estimateMultiObjects(frame.rgb, frame.depth_z16, frame.intrinsics);
        const double diag_m = estimator.realBoundingDiagM();
        const bool floor_mode = estimator.isFloorStanding();
        poses.erase(std::remove_if(poses.begin(), poses.end(), [&](const tmcad::ObjectPose& p) {
            const bool hold = (p.method == "TRACKED/HOLD" || p.method == "warm_start_icp");
            return !tmcad::DetectionAcceptancePolicy::isAccepted(p, diag_m, floor_mode, hold);
        }), poses.end());

        if (save_overlays) {
            cv::Mat vis = frame.rgb.clone();
            estimator.drawMultiOverlay(vis, poses, frame.intrinsics);
            char fname[64];
            std::snprintf(fname, sizeof(fname), "frame_%04d.jpg", frame_idx);
            cv::imwrite((fs::path(out_dir) / "overlays" / fname).string(), vis);
        }

        const bool acc = !poses.empty();
        float sil_iou = -1.0f;
        if (acc) {
            ++accepted_frames;
            confs.push_back(poses.front().confidence);
            rmses_mm.push_back(poses.front().rmse_m * 1000.0);
            sil_iou = estimator.computeMaskSilhouetteIoU(poses.front(), estimator.lastFgMask2D(), frame.intrinsics);
            if (sil_iou >= 0.0f) sil_ious.push_back(sil_iou);
        }
        latencies_ms.push_back(estimator.lastTotalLatencyMs());

        if (acc) {
            const auto& p = poses.front();
            csv << frame_idx << "," << poses.size() << ",1,"
                << std::fixed << std::setprecision(4) << p.confidence << ","
                << std::setprecision(2) << (p.rmse_m * 1000.0) << ","
                << std::setprecision(4) << p.inlier_ratio << ","
                << std::setprecision(4) << sil_iou << ","
                << p.t[0] << "," << p.t[1] << "," << p.t[2] << ","
                << p.roll_deg << "," << p.pitch_deg << "," << p.yaw_deg << ","
                << estimator.lastTotalLatencyMs() << "," << p.method << "\n";
        } else {
            csv << frame_idx << ",0,0,0,0,0,-1,0,0,0,0,0,0,"
                << std::fixed << std::setprecision(2) << estimator.lastTotalLatencyMs() << ",none\n";
        }
        ++frame_idx;
    }

    bag_src.close();
    std::cout << "[Zero2CAD eval_bag_pose] Frames: " << frame_idx
              << " | Accepted: " << accepted_frames
              << " (" << std::fixed << std::setprecision(1)
              << (frame_idx > 0 ? 100.0 * accepted_frames / frame_idx : 0.0) << "%)"
              << " | Med Conf: " << std::setprecision(3) << medianOf(confs)
              << " | Med RMSE: " << std::setprecision(2) << medianOf(rmses_mm) << " mm"
              << " | Med Sil_IoU: " << std::setprecision(3) << medianOf(sil_ious)
              << " | Lat p50/p95: " << std::setprecision(1) << medianOf(latencies_ms)
              << " / " << percentileOf(latencies_ms, 0.95) << " ms\n";
    return 0;
}
