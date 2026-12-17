#include "z2c/primitives/KeypointLandmarkBank.h"
#include "z2c/primitives/KissCompatibilityGraph.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace z2c {

KeypointLandmarkBank::KeypointLandmarkBank(size_t max_landmarks)
    : _max_landmarks(std::max<size_t>(32, max_landmarks)),
      _orb(cv::ORB::create(350, 1.2f, 4, 15, 0, 2, cv::ORB::HARRIS_SCORE, 19, 12)) {}

void KeypointLandmarkBank::clear() {
    _landmarks.clear();
}

int KeypointLandmarkBank::harvestKeypoints(const cv::Mat& gray,
                                           const cv::Mat& depth_z16,
                                           const cv::Mat& fg_mask_u8,
                                           const CameraIntrinsics& intr,
                                           const cv::Matx33d& R_cam_from_obj,
                                           const cv::Vec3d& t_cam_from_obj,
                                           int frame_idx,
                                           double merge_radius_m) {
    if (gray.empty() || gray.type() != CV_8UC1 ||
        depth_z16.empty() || depth_z16.type() != CV_16UC1 ||
        gray.size() != depth_z16.size() || !intr.valid()) {
        return 0;
    }
    if (!fg_mask_u8.empty() &&
        (fg_mask_u8.type() != CV_8UC1 || fg_mask_u8.size() != depth_z16.size())) {
        return 0;
    }

    cv::Mat eroded_mask;
    if (!fg_mask_u8.empty()) {
        cv::erode(fg_mask_u8, eroded_mask,
                  cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
    }

    std::vector<cv::KeyPoint> kpts;
    cv::Mat desc;
    _orb->detectAndCompute(gray, eroded_mask, kpts, desc);
    if (kpts.empty() || desc.empty() || desc.cols != 32) return 0;

    const cv::Matx33d R_oc = R_cam_from_obj.t();
    const double merge_sq = merge_radius_m * merge_radius_m;
    int added = 0;

    for (size_t i = 0; i < kpts.size(); ++i) {
        const int u = static_cast<int>(std::round(kpts[i].pt.x));
        const int v = static_cast<int>(std::round(kpts[i].pt.y));
        if (u < 2 || u >= depth_z16.cols - 2 || v < 2 || v >= depth_z16.rows - 2) continue;

        const uint16_t raw_z = depth_z16.at<uint16_t>(v, u);
        if (raw_z == 0) continue;
        const double z_m = intr.compensateDepthM(raw_z * intr.depth_scale);
        if (z_m < 0.12 || z_m > 2.50) continue;

        const cv::Vec3d p_cam((kpts[i].pt.x - intr.principalX()) * z_m / intr.fx,
                              (kpts[i].pt.y - intr.principalY()) * z_m / intr.fy,
                              z_m);
        const cv::Vec3d p_obj = R_oc * (p_cam - t_cam_from_obj);
        const cv::Vec3d view_dir_obj = R_oc * (-p_cam * (1.0 / cv::norm(p_cam)));

        std::array<uint64_t, 4> d64{0, 0, 0, 0};
        std::memcpy(d64.data(), desc.ptr<uint8_t>(static_cast<int>(i)), 32);

        // Merge with existing nearby landmark if present
        int merged_idx = -1;
        for (size_t li = 0; li < _landmarks.size(); ++li) {
            const cv::Vec3d diff(p_obj[0] - _landmarks[li].pos_obj.x,
                                 p_obj[1] - _landmarks[li].pos_obj.y,
                                 p_obj[2] - _landmarks[li].pos_obj.z);
            if (diff.dot(diff) <= merge_sq) {
                merged_idx = static_cast<int>(li);
                break;
            }
        }

        if (merged_idx >= 0) {
            auto& lm = _landmarks[merged_idx];
            const float alpha = 1.0f / static_cast<float>(std::min(20, lm.observations + 1));
            lm.pos_obj.x = (1.0f - alpha) * lm.pos_obj.x + alpha * static_cast<float>(p_obj[0]);
            lm.pos_obj.y = (1.0f - alpha) * lm.pos_obj.y + alpha * static_cast<float>(p_obj[1]);
            lm.pos_obj.z = (1.0f - alpha) * lm.pos_obj.z + alpha * static_cast<float>(p_obj[2]);
            if (hammingDistance256(lm.desc_u64, d64) <= 48) {
                lm.desc_u64 = d64;
            }
            lm.observations++;
            lm.last_seen_frame = frame_idx;
        } else {
            ObjectLandmark3D lm;
            lm.pos_obj = cv::Point3f(static_cast<float>(p_obj[0]),
                                     static_cast<float>(p_obj[1]),
                                     static_cast<float>(p_obj[2]));
            lm.normal_obj = cv::Vec3f(static_cast<float>(view_dir_obj[0]),
                                      static_cast<float>(view_dir_obj[1]),
                                      static_cast<float>(view_dir_obj[2]));
            lm.desc_u64 = d64;
            lm.observations = 1;
            lm.last_seen_frame = frame_idx;

            if (_landmarks.size() < _max_landmarks) {
                _landmarks.push_back(lm);
            } else {
                // Evict stalest single-observation landmark
                auto evict = std::min_element(_landmarks.begin(), _landmarks.end(),
                                              [](const ObjectLandmark3D& a, const ObjectLandmark3D& b) {
                                                  if (a.observations != b.observations)
                                                      return a.observations < b.observations;
                                                  return a.last_seen_frame < b.last_seen_frame;
                                              });
                *evict = lm;
            }
            ++added;
        }
    }
    return added;
}

bool KeypointLandmarkBank::relocalizeOrAnchorPose(const cv::Mat& gray,
                                                  const cv::Mat& depth_z16,
                                                  const CameraIntrinsics& intr,
                                                  cv::Matx33d& out_R_cam_from_obj,
                                                  cv::Vec3d& out_t_cam_from_obj,
                                                  int* out_inliers,
                                                  const cv::Rect& search_roi) const {
    if (_landmarks.size() < 8 || gray.empty() || gray.type() != CV_8UC1 || !intr.valid()) return false;
    if (!depth_z16.empty() &&
        (depth_z16.type() != CV_16UC1 || depth_z16.size() != gray.size())) {
        return false;
    }

    cv::Rect roi = search_roi & cv::Rect(0, 0, gray.cols, gray.rows);
    const bool use_roi = (roi.width >= 48 && roi.height >= 48);
    cv::Mat sub_gray = use_roi ? gray(roi) : gray;

    std::vector<cv::KeyPoint> kpts;
    cv::Mat desc;
    _orb->detectAndCompute(sub_gray, cv::noArray(), kpts, desc);
    if (kpts.size() < 6 || desc.empty() || desc.cols != 32) return false;

    std::vector<std::array<uint64_t, 4>> frame_descs(kpts.size());
    for (size_t i = 0; i < kpts.size(); ++i) {
        if (use_roi) {
            kpts[i].pt.x += static_cast<float>(roi.x);
            kpts[i].pt.y += static_cast<float>(roi.y);
        }
        std::memcpy(frame_descs[i].data(), desc.ptr<uint8_t>(static_cast<int>(i)), 32);
    }

    // Lowe ratio + Hamming threshold matching via hardware popcntll with 1-to-1 keypoint deduplication
    std::vector<int> best_lm_for_kp(frame_descs.size(), -1);
    std::vector<int> best_dist_for_kp(frame_descs.size(), 257);

    for (size_t li = 0; li < _landmarks.size(); ++li) {
        const auto& lm = _landmarks[li];
        int best_d = 257;
        int second_d = 257;
        int best_j = -1;
        for (size_t j = 0; j < frame_descs.size(); ++j) {
            const int d = hammingDistance256(lm.desc_u64, frame_descs[j]);
            if (d < best_d) {
                second_d = best_d;
                best_d = d;
                best_j = static_cast<int>(j);
            } else if (d < second_d) {
                second_d = d;
            }
        }
        if (best_j >= 0 && best_d <= 54 && best_d < static_cast<int>(0.80f * second_d)) {
            if (best_d < best_dist_for_kp[best_j]) {
                best_dist_for_kp[best_j] = best_d;
                best_lm_for_kp[best_j] = static_cast<int>(li);
            }
        }
    }

    std::vector<cv::Point3f> obj_pts;
    std::vector<cv::Point2f> img_pts;
    std::vector<Correspondence3D> corrs_3d;

    for (size_t j = 0; j < frame_descs.size(); ++j) {
        const int li = best_lm_for_kp[j];
        if (li < 0) continue;
        const auto& lm = _landmarks[static_cast<size_t>(li)];
        const int best_d = best_dist_for_kp[j];

        obj_pts.push_back(lm.pos_obj);
        img_pts.push_back(kpts[j].pt);

        if (!depth_z16.empty()) {
            const int u = static_cast<int>(std::round(kpts[j].pt.x));
            const int v = static_cast<int>(std::round(kpts[j].pt.y));
            if (u >= 0 && u < depth_z16.cols && v >= 0 && v < depth_z16.rows) {
                const uint16_t rz = depth_z16.at<uint16_t>(v, u);
                if (rz > 0) {
                    const double zm = intr.compensateDepthM(rz * intr.depth_scale);
                    if (zm >= 0.12 && zm <= 2.50) {
                        Correspondence3D c;
                        c.p_obs = cv::Vec3f(
                            static_cast<float>((kpts[j].pt.x - intr.principalX()) * zm / intr.fx),
                            static_cast<float>((kpts[j].pt.y - intr.principalY()) * zm / intr.fy),
                            static_cast<float>(zm));
                        c.q_cad = cv::Vec3f(lm.pos_obj.x, lm.pos_obj.y, lm.pos_obj.z);
                        c.weight = 1.0f - static_cast<float>(best_d) / 64.0f;
                        corrs_3d.push_back(c);
                    }
                }
            }
        }
    }

    // Prefer 3D-3D KISS Compatibility Graph when >= 5 depth-lifted matches exist (metric scale exact!)
    if (corrs_3d.size() >= 5) {
        KissCompatibilityGraph::Config gcfg;
        gcfg.distance_tol_m = 0.012;
        gcfg.min_pair_sep_m = 0.008;
        gcfg.min_clique_size = 4;
        gcfg.inlier_gate_m = 0.015;
        auto hyp = KissCompatibilityGraph::solveSingleBest(corrs_3d, gcfg);
        if (hyp.valid && hyp.inlier_indices.size() >= 5) {
            out_R_cam_from_obj = hyp.R;
            out_t_cam_from_obj = hyp.t;
            if (out_inliers) *out_inliers = static_cast<int>(hyp.inlier_indices.size());
            return true;
        }
    }

    // Fallback to 2D-3D EPnP RANSAC (works even when Depth has holes!)
    if (obj_pts.size() < 6) return false;
    const cv::Mat K = (cv::Mat_<double>(3, 3) <<
        intr.fx, 0.0, intr.principalX(),
        0.0, intr.fy, intr.principalY(),
        0.0, 0.0, 1.0);

    cv::Mat rvec, tvec, inliers_mat;
    const bool ok = cv::solvePnPRansac(obj_pts, img_pts, K, cv::noArray(),
                                       rvec, tvec, false, 120, 3.5f, 0.99,
                                       inliers_mat, cv::SOLVEPNP_EPNP);
    if (!ok || inliers_mat.rows < 6) return false;

    cv::Mat R_mat;
    cv::Rodrigues(rvec, R_mat);
    out_R_cam_from_obj = cv::Matx33d(reinterpret_cast<const double*>(R_mat.ptr<double>(0)));
    out_t_cam_from_obj = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    if (out_inliers) *out_inliers = inliers_mat.rows;
    return true;
}

} // namespace z2c
