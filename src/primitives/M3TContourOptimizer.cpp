#include "z2c/primitives/M3TContourOptimizer.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace z2c {

void M3TContourOptimizer::updateAppearanceModel(const cv::Mat& bgr, const cv::Mat& fg_mask_u8) {
    if (bgr.empty() || fg_mask_u8.empty() || bgr.size() != fg_mask_u8.size()) return;

    constexpr int kBins = 16 * 32 * 32;
    std::vector<float> fg_hist(kBins, 1.0f); // Laplace smoothing prior
    std::vector<float> bg_hist(kBins, 1.0f);

    cv::Mat dilated, eroded, bg_ring;
    const cv::Mat k_dil = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(25, 25));
    const cv::Mat k_ero = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::dilate(fg_mask_u8, dilated, k_dil);
    cv::erode(fg_mask_u8, eroded, k_ero);
    cv::subtract(dilated, fg_mask_u8, bg_ring);

    float fg_sum = static_cast<float>(kBins);
    float bg_sum = static_cast<float>(kBins);

    for (int y = 0; y < bgr.rows; ++y) {
        const auto* row_c = bgr.ptr<cv::Vec3b>(y);
        const auto* row_fg = eroded.ptr<uint8_t>(y);
        const auto* row_bg = bg_ring.ptr<uint8_t>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            const cv::Vec3b px = row_c[x];
            const int bin = ((px[2] >> 4) << 10) | ((px[1] >> 3) << 5) | (px[0] >> 3);
            if (row_fg[x] > 0) {
                fg_hist[bin] += 1.0f;
                fg_sum += 1.0f;
            } else if (row_bg[x] > 0) {
                bg_hist[bin] += 1.0f;
                bg_sum += 1.0f;
            }
        }
    }

    if (fg_sum < kBins + 40.0f || bg_sum < kBins + 40.0f) return;

    _fg_prob_lut.resize(kBins);
    const float inv_fg = 1.0f / fg_sum;
    const float inv_bg = 1.0f / bg_sum;
    for (int i = 0; i < kBins; ++i) {
        const float pf = fg_hist[i] * inv_fg;
        const float pb = bg_hist[i] * inv_bg;
        const float post = pf / std::max(1e-7f, pf + pb);
        if (!_model_ready) {
            _fg_prob_lut[i] = post;
        } else {
            _fg_prob_lut[i] = 0.80f * _fg_prob_lut[i] + 0.20f * post;
        }
    }
    _model_ready = true;
}

ContourLinearSystem6D M3TContourOptimizer::computeSystem(const cv::Mat& bgr,
                                                         const std::vector<cv::Vec3f>& surface_pts_obj,
                                                         const cv::Matx33d& R,
                                                         const cv::Vec3d& t,
                                                         const cv::Vec3d& pivot_cam,
                                                         const CameraIntrinsics& intr,
                                                         int line_half_len_px,
                                                         int max_contour_lines) const {
    ContourLinearSystem6D sys;
    if (!_model_ready || bgr.empty() || surface_pts_obj.empty() || !intr.valid()) return sys;

    const int W = bgr.cols;
    const int H = bgr.rows;
    const double fx = intr.fx;
    const double fy = intr.fy;
    const double cx = intr.principalX();
    const double cy = intr.principalY();

    // Render coarse 2x2 silhouette & depth buffer to extract clean outer contour correspondence points
    const int gw = W / 2;
    const int gh = H / 2;
    if (gw < 16 || gh < 16) return sys;

    cv::Mat mask_grid = cv::Mat::zeros(gh, gw, CV_8UC1);
    std::vector<int> pt_idx_grid(static_cast<size_t>(gw * gh), -1);
    std::vector<float> z_grid(static_cast<size_t>(gw * gh), 1e9f);

    const size_t step = std::max<size_t>(1, surface_pts_obj.size() / 4000);
    for (size_t i = 0; i < surface_pts_obj.size(); i += step) {
        const cv::Vec3d po(surface_pts_obj[i][0], surface_pts_obj[i][1], surface_pts_obj[i][2]);
        const cv::Vec3d pc = R * po + t;
        if (pc[2] <= 0.08) continue;
        const int gx = static_cast<int>(std::round((pc[0] * fx / pc[2] + cx) * 0.5));
        const int gy = static_cast<int>(std::round((pc[1] * fy / pc[2] + cy) * 0.5));
        if (gx >= 1 && gx < gw - 1 && gy >= 1 && gy < gh - 1) {
            const size_t flat = static_cast<size_t>(gy * gw + gx);
            mask_grid.at<uint8_t>(gy, gx) = 255;
            if (static_cast<float>(pc[2]) < z_grid[flat]) {
                z_grid[flat] = static_cast<float>(pc[2]);
                pt_idx_grid[flat] = static_cast<int>(i);
            }
        }
    }

    // Morphological close 3x3 to bridge sub-pixel sampling gaps on silhouette
    cv::Mat closed_grid;
    cv::morphologyEx(mask_grid, closed_grid, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

    struct ContourAnchor {
        int pt_idx;
        cv::Vec2d u_px;
        cv::Vec2d n_2d; // Outward unit normal in image space
    };
    std::vector<ContourAnchor> anchors;
    anchors.reserve(256);

    for (int gy = 2; gy < gh - 2; ++gy) {
        const auto* r_prev = closed_grid.ptr<uint8_t>(gy - 1);
        const auto* r_curr = closed_grid.ptr<uint8_t>(gy);
        const auto* r_next = closed_grid.ptr<uint8_t>(gy + 1);
        for (int gx = 2; gx < gw - 2; ++gx) {
            if (r_curr[gx] == 0) continue;
            if (r_curr[gx - 1] > 0 && r_curr[gx + 1] > 0 && r_prev[gx] > 0 && r_next[gx] > 0) continue;

            int pidx = pt_idx_grid[gy * gw + gx];
            if (pidx < 0) {
                for (int dy = -1; dy <= 1 && pidx < 0; ++dy) {
                    for (int dx = -1; dx <= 1 && pidx < 0; ++dx) {
                        pidx = pt_idx_grid[(gy + dy) * gw + (gx + dx)];
                    }
                }
            }
            if (pidx < 0) continue;

            // Outward normal points opposite to interior mask gradient
            const double gx_grad = static_cast<double>(r_curr[gx + 1]) - static_cast<double>(r_curr[gx - 1]);
            const double gy_grad = static_cast<double>(r_next[gx]) - static_cast<double>(r_prev[gx]);
            cv::Vec2d n_out(-gx_grad, -gy_grad);
            const double nl = cv::norm(n_out);
            if (nl < 1e-3) continue;
            n_out *= (1.0 / nl);

            const cv::Vec3d po(surface_pts_obj[pidx][0], surface_pts_obj[pidx][1], surface_pts_obj[pidx][2]);
            const cv::Vec3d pc = R * po + t;
            const cv::Vec2d u_exact(pc[0] * fx / pc[2] + cx, pc[1] * fy / pc[2] + cy);
            anchors.push_back({pidx, u_exact, n_out});
        }
    }

    if (anchors.empty()) return sys;

    const size_t a_step = std::max<size_t>(1, anchors.size() / static_cast<size_t>(std::max(16, max_contour_lines)));
    const int L = std::max(4, line_half_len_px);
    double abs_res_sum = 0.0;

    for (size_t ai = 0; ai < anchors.size(); ai += a_step) {
        const auto& anc = anchors[ai];
        const int margin = L + 2;
        if (anc.u_px[0] < margin || anc.u_px[0] >= W - margin ||
            anc.u_px[1] < margin || anc.u_px[1] >= H - margin) {
            continue;
        }

        // Evaluate smoothed step transition score along s in [-L .. +L]:
        // Inside s <= s* should have high fg_prob, outside s > s* should have high (1 - fg_prob)
        std::vector<float> p_fg(2 * L + 1, 0.5f);
        for (int s = -L; s <= L; ++s) {
            const int sx = static_cast<int>(std::round(anc.u_px[0] + s * anc.n_2d[0]));
            const int sy = static_cast<int>(std::round(anc.u_px[1] + s * anc.n_2d[1]));
            p_fg[s + L] = lookupFgProb(bgr.at<cv::Vec3b>(sy, sx));
        }

        float best_score = -1e9f;
        float second_score = -1e9f;
        int best_s = 0;
        for (int s_star = -L + 2; s_star <= L - 2; ++s_star) {
            float ll = 0.0f;
            for (int s = -L; s <= L; ++s) {
                const float pf = std::clamp(p_fg[s + L], 0.05f, 0.95f);
                ll += (s <= s_star) ? std::log(pf) : std::log(1.0f - pf);
            }
            if (ll > best_score) {
                second_score = best_score;
                best_score = ll;
                best_s = s_star;
            } else if (ll > second_score) {
                second_score = ll;
            }
        }

        // Sub-pixel parabola refinement & sharpness confidence gate
        const float contrast = (p_fg[0] + p_fg[1]) * 0.5f - (p_fg[2 * L] + p_fg[2 * L - 1]) * 0.5f;
        if (contrast < 0.22f) continue;

        const double res_px = static_cast<double>(best_s);
        // Tukey biweight in pixel space (c = L px)
        const double u_norm = res_px / static_cast<double>(L);
        if (std::abs(u_norm) >= 1.0) continue;
        const double t_w = 1.0 - u_norm * u_norm;
        const double w_robust = contrast * t_w * t_w;

        const cv::Vec3d po(surface_pts_obj[anc.pt_idx][0],
                           surface_pts_obj[anc.pt_idx][1],
                           surface_pts_obj[anc.pt_idx][2]);
        const cv::Vec3d q = R * po + t;
        const double inv_z = 1.0 / std::max(0.08, q[2]);

        // 2D projection Jacobian du/dq projected onto outward normal n_2d, scaled to metric units (m)
        // r_metric = (res_px * z / fx) so residual shares identical metric dimension (m) with Point-to-Plane ICP!
        const double px_to_m = q[2] / fx;
        const double r_m = res_px * px_to_m;

        // du/dq = [fx/z, 0, -fx*x/z^2; 0, fy/z, -fy*y/z^2]
        // n_m = px_to_m * (du/dq)^T * n_2d
        const cv::Vec3d grad_q(
            anc.n_2d[0],
            anc.n_2d[1] * (fy / fx),
            -(anc.n_2d[0] * q[0] + anc.n_2d[1] * (fy / fx) * q[1]) * inv_z);

        const cv::Vec3d lever = (q - pivot_cam).cross(grad_q);
        const double J[6] = {lever[0], lever[1], lever[2], grad_q[0], grad_q[1], grad_q[2]};

        for (int r = 0; r < 6; ++r) {
            sys.b[r] += w_robust * J[r] * r_m;
            for (int c = 0; c < 6; ++c) {
                sys.H(r, c) += w_robust * J[r] * J[c];
            }
        }
        abs_res_sum += std::abs(res_px);
        ++sys.valid_lines;
    }

    if (sys.valid_lines > 0) {
        sys.mean_abs_residual_px = abs_res_sum / static_cast<double>(sys.valid_lines);
    }
    return sys;
}

int M3TContourOptimizer::refinePoseContourOnly(const cv::Mat& bgr,
                                               const std::vector<cv::Vec3f>& surface_pts_obj,
                                               cv::Matx33d& io_R,
                                               cv::Vec3d& io_t,
                                               const CameraIntrinsics& intr,
                                               int iterations) const {
    int total_valid = 0;
    for (int it = 0; it < iterations; ++it) {
        const int half_len = std::max(5, 12 - it * 2);
        const auto sys = computeSystem(bgr, surface_pts_obj, io_R, io_t, io_t, intr, half_len, 140);
        if (sys.valid_lines < 10) break;
        total_valid = sys.valid_lines;

        cv::Matx<double, 6, 6> H_reg = sys.H;
        for (int k = 0; k < 6; ++k) H_reg(k, k) += (k < 3) ? 1e-4 : 1e-3;

        cv::Vec<double, 6> dx;
        if (!cv::solve(H_reg, sys.b, dx, cv::DECOMP_CHOLESKY)) break;

        cv::Vec3d dw(dx[0], dx[1], dx[2]);
        cv::Vec3d dt(dx[3], dx[4], dx[5]);
        const double w_norm = cv::norm(dw);
        if (w_norm > 0.12) dw *= (0.12 / w_norm);
        const double t_norm = cv::norm(dt);
        if (t_norm > 0.015) dt *= (0.015 / t_norm);

        const cv::Matx33d dR = so3Exp(dw);
        io_R = dR * io_R;
        io_t = io_t + dt;

        // Orthonormalize R via SVD
        cv::Mat U, W, Vt;
        cv::SVDecomp(cv::Mat(io_R), W, U, Vt);
        cv::Mat R_orth = U * Vt;
        if (cv::determinant(R_orth) < 0.0) {
            U.col(2) *= -1.0;
            R_orth = U * Vt;
        }
        io_R = cv::Matx33d(reinterpret_cast<const double*>(R_orth.ptr<double>(0)));
        if (w_norm < 1e-3 && t_norm < 2e-4) break;
    }
    return total_valid;
}

} // namespace z2c
