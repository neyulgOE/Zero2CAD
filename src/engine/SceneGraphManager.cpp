#include "z2c/engine/SceneGraphManager.h"

namespace z2c {

bool SceneGraphManager::loadCadModelOnnx(const std::string& onnx_path,
                                         bool enable_multi_instance,
                                         bool enable_temporal) {
    if (!_cad_estimator.loadModelOnnx(onnx_path)) return false;
    _cad_estimator.setMultiInstanceMode(enable_multi_instance, 4);
    _cad_estimator.setTemporalTrackingEnabled(enable_temporal);
    return true;
}

int SceneGraphManager::spawnModelFreeFromClick(const RgbdFrame& frame,
                                               const cv::Point& click_uv,
                                               const std::string& label) {
    auto tracker = std::make_unique<ModelFreeTracker>(_next_free_id++);
    if (!tracker->initFromClick(frame, click_uv, label)) return -1;
    const int id = tracker->instanceId();
    _free_trackers.push_back(std::move(tracker));
    return id;
}

int SceneGraphManager::spawnModelFreeFromBox(const RgbdFrame& frame,
                                             const cv::Rect& box,
                                             const std::string& label) {
    auto tracker = std::make_unique<ModelFreeTracker>(_next_free_id++);
    if (!tracker->initFromBox(frame, box, label)) return -1;
    const int id = tracker->instanceId();
    _free_trackers.push_back(std::move(tracker));
    return id;
}

void SceneGraphManager::clearModelFreeObjects() {
    _free_trackers.clear();
}

std::vector<ObjectPose> SceneGraphManager::processFrame(const RgbdFrame& frame, bool run_cad_branch) {
    std::vector<ObjectPose> all_poses;
    if (!frame.valid()) return all_poses;

    if (run_cad_branch && _cad_estimator.isInitialized()) {
        auto cad_poses = _cad_estimator.estimateMultiObjects(frame.rgb, frame.depth_z16, frame.intrinsics);
        for (size_t i = 0; i < cad_poses.size(); ++i) {
            cad_poses[i].instance_id = static_cast<int>(i + 1);
            cad_poses[i].is_model_free = false;
            cad_poses[i].surface_coverage_ratio = 1.0f;
            all_poses.push_back(std::move(cad_poses[i]));
        }
    }

    for (auto& ft : _free_trackers) {
        ObjectPose fp = ft->processFrame(frame);
        if (fp.valid) {
            all_poses.push_back(std::move(fp));
        }
    }
    return all_poses;
}

void SceneGraphManager::drawSceneOverlay(cv::Mat& vis_bgr,
                                         const std::vector<ObjectPose>& poses,
                                         const CameraIntrinsics& intr) const {
    if (vis_bgr.empty()) return;

    std::vector<ObjectPose> cad_poses;
    for (const auto& p : poses) {
        if (!p.is_model_free) {
            cad_poses.push_back(p);
        }
    }
    if (!cad_poses.empty() && _cad_estimator.isInitialized()) {
        _cad_estimator.drawMultiOverlay(vis_bgr, cad_poses, intr);
    }

    for (const auto& p : poses) {
        if (p.is_model_free) {
            for (const auto& ft : _free_trackers) {
                if (ft->instanceId() == p.instance_id) {
                    ft->drawOverlay(vis_bgr, p, intr);
                    break;
                }
            }
        }
    }
}

} // namespace z2c
