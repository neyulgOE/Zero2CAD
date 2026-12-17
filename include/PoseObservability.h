#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>

namespace tmcad {

struct IcpObservability6DoF {
    bool valid{false};

    cv::Vec3d rot_axes[3] = {
        cv::Vec3d(1.0, 0.0, 0.0),
        cv::Vec3d(0.0, 1.0, 0.0),
        cv::Vec3d(0.0, 0.0, 1.0)
    };
    double rot_obs[3] = {1.0, 1.0, 1.0};
    double rot_cond_ratio{1.0};

    cv::Vec3d trans_axes[3] = {
        cv::Vec3d(1.0, 0.0, 0.0),
        cv::Vec3d(0.0, 1.0, 0.0),
        cv::Vec3d(0.0, 0.0, 1.0)
    };
    double trans_obs[3] = {1.0, 1.0, 1.0};
    double trans_cond_ratio{1.0};

    int weak_rot_count{0};
    int weak_trans_count{0};

    bool has_weak_rot_axis{false};
    cv::Vec3d weak_axis_cam{0.0, -1.0, 0.0};

    double normal_consistency{1.0};
    int normal_valid_inliers{0};
    int total_inliers{0};

    bool weak_axis_snapped{false};
    double fs_lobe_violation{0.0};

    double minObservability() const noexcept {
        return std::min({rot_obs[0], rot_obs[1], rot_obs[2], trans_obs[0], trans_obs[1], trans_obs[2]});
    }
};

inline cv::Vec3d so3Log(const cv::Matx33d& dR) {
    const cv::Vec3d v(
        dR(2, 1) - dR(1, 2),
        dR(0, 2) - dR(2, 0),
        dR(1, 0) - dR(0, 1));
    const double v_norm = cv::norm(v);
    const double tr = dR(0, 0) + dR(1, 1) + dR(2, 2);
    const double cos_theta = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    const double theta = std::atan2(0.5 * v_norm, 0.5 * (tr - 1.0));

    if (theta < 1e-7) {
        return (0.5 + (theta * theta) / 12.0) * v;
    }
    if (theta <= 3.10 && v_norm > 1e-6) {
        return (theta / v_norm) * v;
    }

    // Near pi (theta -> 180 deg): 0.5*(dR + dR^T) = cos(theta)*I + (1 - cos(theta))*u*u^T
    const double inv_omc = 1.0 / std::max(1e-12, 1.0 - cos_theta);
    cv::Matx33d B;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double sym = 0.5 * (dR(r, c) + dR(c, r));
            B(r, c) = (sym - (r == c ? cos_theta : 0.0)) * inv_omc;
        }
    }
    int best_k = 0;
    if (B(1, 1) > B(best_k, best_k)) best_k = 1;
    if (B(2, 2) > B(best_k, best_k)) best_k = 2;

    cv::Vec3d u(B(0, best_k), B(1, best_k), B(2, best_k));
    const double u_norm = cv::norm(u);
    if (u_norm > 1e-12) {
        u *= (1.0 / u_norm);
    } else {
        u = cv::Vec3d(best_k == 0 ? 1.0 : 0.0,
                      best_k == 1 ? 1.0 : 0.0,
                      best_k == 2 ? 1.0 : 0.0);
    }
    if (v.dot(u) < 0.0) {
        u = -u;
    }
    return theta * u;
}

inline cv::Matx33d so3Exp(const cv::Vec3d& w) {
    const double th = cv::norm(w);
    if (th < 1e-8) {
        return cv::Matx33d(
            1.0,  -w[2],  w[1],
            w[2],  1.0,  -w[0],
           -w[1],  w[0],  1.0);
    }
    const cv::Vec3d u = w * (1.0 / th);
    const double c = std::cos(th);
    const double s = std::sin(th);
    const double t = 1.0 - c;
    const double x = u[0], y = u[1], z = u[2];
    return cv::Matx33d(
        t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, t * z * z + c);
}

// Compute 3x3 Schur-complement observability from a 6x6 Gauss-Newton Hessian H = [Hrr Hrt; Htr Htt]
inline IcpObservability6DoF analyzeHessianSchur6x6(const cv::Matx<double, 6, 6>& H,
                                                   double diag_m,
                                                   int inlier_count,
                                                   double normal_consistency = 1.0,
                                                   double obs_tau = 0.18) {
    IcpObservability6DoF obs;
    obs.total_inliers = inlier_count;
    obs.normal_consistency = normal_consistency;
    if (inlier_count < 6) return obs;

    cv::Matx33d Hrr, Hrt, Htr, Htt;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Hrr(r, c) = H(r, c);
            Hrt(r, c) = H(r, c + 3);
            Htr(r, c) = H(r + 3, c);
            Htt(r, c) = H(r + 3, c + 3);
        }
    }

    const double d = std::max(0.04, diag_m);
    const cv::Matx33d reg_t = cv::Matx33d::eye() * 1e-6;
    const cv::Matx33d reg_r = cv::Matx33d::eye() * (1e-6 * d * d);

    cv::Matx33d Htt_inv, Hrr_inv;
    cv::invert(Htt + reg_t, Htt_inv, cv::DECOMP_SVD);
    cv::invert(Hrr + reg_r, Hrr_inv, cv::DECOMP_SVD);

    const cv::Matx33d S_rr = Hrr - Hrt * Htt_inv * Htr;
    const cv::Matx33d S_tt = Htt - Htr * Hrr_inv * Hrt;

    cv::Vec3d eval_r, eval_t;
    cv::Matx33d evec_r, evec_t;
    cv::eigen(0.5 * (S_rr + S_rr.t()), eval_r, evec_r);
    cv::eigen(0.5 * (S_tt + S_tt.t()), eval_t, evec_t);

    const double floor_r = 0.04 * 48.0 * d * d;
    const double floor_t = 0.15 * 48.0;
    const double denom_r = std::max({1e-9, eval_r[0], floor_r});
    const double denom_t = std::max({1e-9, eval_t[0], floor_t});

    for (int k = 0; k < 3; ++k) {
        obs.rot_axes[k] = cv::Vec3d(evec_r(k, 0), evec_r(k, 1), evec_r(k, 2));
        obs.trans_axes[k] = cv::Vec3d(evec_t(k, 0), evec_t(k, 1), evec_t(k, 2));
        obs.rot_obs[k] = std::clamp(std::max(0.0, eval_r[k]) / denom_r, 0.0, 1.0);
        obs.trans_obs[k] = std::clamp(std::max(0.0, eval_t[k]) / denom_t, 0.0, 1.0);
        if (obs.rot_obs[k] < obs_tau) ++obs.weak_rot_count;
        if (obs.trans_obs[k] < obs_tau) ++obs.weak_trans_count;
    }

    obs.rot_cond_ratio = (eval_r[0] > 1e-9) ? std::max(0.0, eval_r[2]) / eval_r[0] : 0.0;
    obs.trans_cond_ratio = (eval_t[0] > 1e-9) ? std::max(0.0, eval_t[2]) / eval_t[0] : 0.0;
    obs.has_weak_rot_axis = (obs.rot_obs[2] < obs_tau);
    obs.weak_axis_cam = obs.rot_axes[2];
    obs.valid = true;
    return obs;
}

} // namespace tmcad

namespace z2c {
using IcpObservability6DoF = tmcad::IcpObservability6DoF;
using tmcad::so3Log;
using tmcad::so3Exp;
using tmcad::analyzeHessianSchur6x6;
} // namespace z2c
