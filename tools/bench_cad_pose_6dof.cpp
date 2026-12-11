#include "UniversalPoseEstimator.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr size_t kDescDim = 16;

struct CadModelSpec {
    std::string name;
    int symmetry_code{0}; // 0=asym, 1=cuboid D2, 2=SO(2) cylinder
    std::vector<cv::Vec3f> pts;
    std::vector<cv::Vec3f> normals;
    std::vector<cv::Vec3f> centroids;
    std::vector<float> cad_desc;
};

void makeDescriptor(const cv::Vec3f& p, const cv::Vec3f& n, float* out_desc) {
    const float x = p[0] * 18.0f;
    const float y = p[1] * 18.0f;
    const float z = p[2] * 18.0f;
    const float v[kDescDim] = {
        std::sin(x + 0.3f), std::cos(y - 0.5f), std::sin(z + 0.7f),
        std::sin(1.7f * x - 1.1f * y), std::cos(1.3f * y + 1.5f * z), std::sin(1.9f * z - 0.9f * x),
        std::cos(2.3f * x + 0.4f), std::sin(2.1f * y + 0.8f), std::cos(2.5f * z - 0.2f),
        n[0], n[1], n[2],
        std::sin(x + y + z), std::cos(x - y + 1.4f * z),
        0.5f * (p[0] * n[1] - p[1] * n[0]) * 20.0f,
        std::cos(1.5f * (x * 0.5f + y * 0.8f - z))
    };
    float nrm = 0.0f;
    for (size_t d = 0; d < kDescDim; ++d) nrm += v[d] * v[d];
    nrm = std::max(1e-6f, std::sqrt(nrm));
    for (size_t d = 0; d < kDescDim; ++d) out_desc[d] = v[d] / nrm;
}

void appendBoxPatch(std::vector<cv::Vec3f>& pts,
                    std::vector<cv::Vec3f>& nrms,
                    const cv::Vec3f& c,
                    const cv::Vec3f& half_ext,
                    int n_per_axis) {
    const float xs = 2.0f * half_ext[0] / std::max(1, n_per_axis - 1);
    const float ys = 2.0f * half_ext[1] / std::max(1, n_per_axis - 1);
    const float zs = 2.0f * half_ext[2] / std::max(1, n_per_axis - 1);
    for (int a = 0; a < n_per_axis; ++a) {
        for (int b = 0; b < n_per_axis; ++b) {
            const float u = -half_ext[0] + a * xs;
            const float v = -half_ext[1] + b * ys;
            pts.push_back(c + cv::Vec3f(u, v,  half_ext[2])); nrms.emplace_back(0.0f, 0.0f,  1.0f);
            pts.push_back(c + cv::Vec3f(u, v, -half_ext[2])); nrms.emplace_back(0.0f, 0.0f, -1.0f);

            const float uy = -half_ext[1] + a * ys;
            const float vz = -half_ext[2] + b * zs;
            pts.push_back(c + cv::Vec3f( half_ext[0], uy, vz)); nrms.emplace_back( 1.0f, 0.0f, 0.0f);
            pts.push_back(c + cv::Vec3f(-half_ext[0], uy, vz)); nrms.emplace_back(-1.0f, 0.0f, 0.0f);

            const float ux = -half_ext[0] + a * xs;
            pts.push_back(c + cv::Vec3f(ux,  half_ext[1], vz)); nrms.emplace_back(0.0f,  1.0f, 0.0f);
            pts.push_back(c + cv::Vec3f(ux, -half_ext[1], vz)); nrms.emplace_back(0.0f, -1.0f, 0.0f);
        }
    }
}

CadModelSpec buildAsymLBracket() {
    CadModelSpec spec;
    spec.name = "asym_lbracket";
    spec.symmetry_code = 0;
    appendBoxPatch(spec.pts, spec.normals, cv::Vec3f(0.0f, 0.0f, -0.028f), cv::Vec3f(0.048f, 0.032f, 0.012f), 11);
    appendBoxPatch(spec.pts, spec.normals, cv::Vec3f(-0.034f, 0.010f, 0.018f), cv::Vec3f(0.014f, 0.022f, 0.036f), 9);

    const size_t step = std::max<size_t>(1, spec.pts.size() / 120);
    for (size_t i = 0; i < spec.pts.size(); i += step) {
        spec.centroids.push_back(spec.pts[i]);
        const size_t off = spec.cad_desc.size();
        spec.cad_desc.resize(off + kDescDim);
        makeDescriptor(spec.pts[i], spec.normals[i], &spec.cad_desc[off]);
    }
    return spec;
}

CadModelSpec buildSymCuboid() {
    CadModelSpec spec;
    spec.name = "sym_cuboid";
    spec.symmetry_code = 1;
    appendBoxPatch(spec.pts, spec.normals, cv::Vec3f(0.0f, 0.0f, 0.0f), cv::Vec3f(0.040f, 0.030f, 0.025f), 13);

    const size_t step = std::max<size_t>(1, spec.pts.size() / 120);
    for (size_t i = 0; i < spec.pts.size(); i += step) {
        spec.centroids.push_back(spec.pts[i]);
        const size_t off = spec.cad_desc.size();
        spec.cad_desc.resize(off + kDescDim);
        makeDescriptor(spec.pts[i], spec.normals[i], &spec.cad_desc[off]);
    }
    return spec;
}

CadModelSpec buildSo2Cylinder() {
    CadModelSpec spec;
    spec.name = "so2_cylinder";
    spec.symmetry_code = 2;
    const float R = 0.035f;
    const float H = 0.095f;
    const int n_ang = 36;
    const int n_z = 18;
    for (int iz = 0; iz < n_z; ++iz) {
        const float z = -0.5f * H + H * static_cast<float>(iz) / std::max(1, n_z - 1);
        for (int ia = 0; ia < n_ang; ++ia) {
            const float th = static_cast<float>(2.0 * kPi * ia / n_ang);
            const float ct = std::cos(th), st = std::sin(th);
            spec.pts.emplace_back(R * ct, R * st, z);
            spec.normals.emplace_back(ct, st, 0.0f);
        }
    }
    for (int ir = 1; ir <= 6; ++ir) {
        const float r = R * static_cast<float>(ir) / 6.0f;
        const int m_a = std::max(8, ir * 6);
        for (int ia = 0; ia < m_a; ++ia) {
            const float th = static_cast<float>(2.0 * kPi * ia / m_a);
            spec.pts.emplace_back(r * std::cos(th), r * std::sin(th), 0.5f * H);
            spec.normals.emplace_back(0.0f, 0.0f, 1.0f);
            spec.pts.emplace_back(r * std::cos(th), r * std::sin(th), -0.5f * H);
            spec.normals.emplace_back(0.0f, 0.0f, -1.0f);
        }
    }
    const size_t step = std::max<size_t>(1, spec.pts.size() / 120);
    for (size_t i = 0; i < spec.pts.size(); i += step) {
        spec.centroids.push_back(spec.pts[i]);
        const size_t off = spec.cad_desc.size();
        spec.cad_desc.resize(off + kDescDim);
        makeDescriptor(spec.pts[i], spec.normals[i], &spec.cad_desc[off]);
    }
    return spec;
}

cv::Matx33d eulerDegToR(double rx_deg, double ry_deg, double rz_deg) {
    const double rx = rx_deg * kPi / 180.0;
    const double ry = ry_deg * kPi / 180.0;
    const double rz = rz_deg * kPi / 180.0;
    const cv::Matx33d Rx(1, 0, 0, 0, std::cos(rx), -std::sin(rx), 0, std::sin(rx), std::cos(rx));
    const cv::Matx33d Ry(std::cos(ry), 0, std::sin(ry), 0, 1, 0, -std::sin(ry), 0, std::cos(ry));
    const cv::Matx33d Rz(std::cos(rz), -std::sin(rz), 0, std::sin(rz), std::cos(rz), 0, 0, 0, 1);
    return Rz * Ry * Rx;
}

double rawRotErrDeg(const cv::Matx33d& R_gt, const cv::Matx33d& R_est) {
    const cv::Matx33d dR = R_gt.t() * R_est;
    const double tr = dR(0, 0) + dR(1, 1) + dR(2, 2);
    const double c = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    return std::acos(c) * 180.0 / kPi;
}

double symRotErrDeg(const cv::Matx33d& R_gt, const cv::Matx33d& R_est, int symmetry_code) {
    if (symmetry_code == 2) {
        const cv::Vec3d a_gt(R_gt(0, 2), R_gt(1, 2), R_gt(2, 2));
        const cv::Vec3d a_est(R_est(0, 2), R_est(1, 2), R_est(2, 2));
        return std::acos(std::clamp(std::abs(a_gt.dot(a_est)), 0.0, 1.0)) * 180.0 / kPi;
    }
    if (symmetry_code == 1) {
        static const cv::Matx33d kD2[4] = {
            cv::Matx33d( 1, 0, 0, 0,  1, 0, 0, 0,  1),
            cv::Matx33d( 1, 0, 0, 0, -1, 0, 0, 0, -1),
            cv::Matx33d(-1, 0, 0, 0,  1, 0, 0, 0, -1),
            cv::Matx33d(-1, 0, 0, 0, -1, 0, 0, 0,  1),
        };
        double best = 180.0;
        for (const auto& S : kD2) {
            best = std::min(best, rawRotErrDeg(R_gt * S, R_est));
        }
        return best;
    }
    return rawRotErrDeg(R_gt, R_est);
}

void computeAddMetricsMm(const std::vector<cv::Vec3f>& cad_pts,
                         const cv::Matx33d& R_gt, const cv::Vec3d& t_gt,
                         const cv::Matx33d& R_est, const cv::Vec3d& t_est,
                         double& out_add_mm, double& out_adds_mm) {
    const size_t step = std::max<size_t>(1, cad_pts.size() / 220);
    std::vector<cv::Vec3d> p_gt, p_est;
    p_gt.reserve(240);
    p_est.reserve(240);
    double sum_add = 0.0;
    for (size_t i = 0; i < cad_pts.size(); i += step) {
        const cv::Vec3d x(cad_pts[i]);
        const cv::Vec3d g = R_gt * x + t_gt;
        const cv::Vec3d e = R_est * x + t_est;
        p_gt.push_back(g);
        p_est.push_back(e);
        sum_add += cv::norm(g - e);
    }
    double sum_adds = 0.0;
    for (const auto& e : p_est) {
        double md = 1e9;
        for (const auto& g : p_gt) md = std::min(md, cv::norm(e - g));
        sum_adds += md;
    }
    out_add_mm = (sum_add / std::max<size_t>(1, p_gt.size())) * 1000.0;
    out_adds_mm = (sum_adds / std::max<size_t>(1, p_est.size())) * 1000.0;
}

enum class Scenario {
    CLEAN,
    OCC_25,
    OCC_45,
    STRUCT_COLLAPSE
};

const char* scenarioName(Scenario sc) {
    switch (sc) {
        case Scenario::CLEAN: return "clean";
        case Scenario::OCC_25: return "occ_25";
        case Scenario::OCC_45: return "occ_45";
        case Scenario::STRUCT_COLLAPSE: return "struct_collapse";
    }
    return "unknown";
}

void renderSyntheticObservation(const CadModelSpec& spec,
                                const cv::Matx33d& R_gt,
                                const cv::Vec3d& t_gt,
                                const CameraIntrinsics& intr,
                                Scenario sc,
                                std::mt19937& rng,
                                std::vector<cv::Vec3f>& out_obs_pts,
                                std::vector<float>& out_obs_desc,
                                cv::Mat& out_depth_z16) {
    out_obs_pts.clear();
    out_obs_desc.clear();
    out_depth_z16 = cv::Mat::zeros(intr.height, intr.width, CV_16UC1);

    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
    std::normal_distribution<float> depth_noise(0.0f, 0.0005f);
    std::normal_distribution<float> rand_desc(-1.0f, 1.0f);

    double occ_keep_frac = 1.0;
    double outlier_frac = 0.0;
    bool structured_collapse = false;
    if (sc == Scenario::OCC_25) {
        occ_keep_frac = 0.75;
        outlier_frac = 0.25;
    } else if (sc == Scenario::OCC_45) {
        occ_keep_frac = 0.55;
        outlier_frac = 0.45;
    } else if (sc == Scenario::STRUCT_COLLAPSE) {
        occ_keep_frac = 1.0;
        outlier_frac = 0.50;
        structured_collapse = true;
    }

    struct VisItem {
        cv::Vec3f cam_p;
        cv::Vec3f local_p;
        cv::Vec3f local_n;
        int u{0};
        int v{0};
    };
    std::vector<VisItem> vis;
    vis.reserve(spec.pts.size());
    float min_cam_x = 1e9f, max_cam_x = -1e9f;

    for (size_t i = 0; i < spec.pts.size(); ++i) {
        const cv::Vec3d p_c = R_gt * cv::Vec3d(spec.pts[i]) + t_gt;
        const cv::Vec3d n_c = R_gt * cv::Vec3d(spec.normals[i]);
        if (p_c[2] < 0.12) continue;
        // Front-facing visibility check (view ray from camera to surface: n_c . p_c < 0)
        if (n_c.dot(p_c) >= -0.05 * cv::norm(p_c)) continue;
        const int u = static_cast<int>(std::round(intr.fx * p_c[0] / p_c[2] + intr.cx));
        const int v = static_cast<int>(std::round(intr.fy * p_c[1] / p_c[2] + intr.cy));
        if (u < 1 || u >= intr.width - 1 || v < 1 || v >= intr.height - 1) continue;

        const float noisy_z = static_cast<float>(p_c[2]) + depth_noise(rng);
        const uint16_t d_mm = static_cast<uint16_t>(std::clamp(std::lround(noisy_z / intr.depth_scale), 1L, 65000L));
        uint16_t& pix = out_depth_z16.at<uint16_t>(v, u);
        if (pix == 0 || d_mm < pix) pix = d_mm;

        VisItem item;
        item.cam_p = cv::Vec3f(static_cast<float>(p_c[0]), static_cast<float>(p_c[1]), noisy_z);
        item.local_p = spec.pts[i];
        item.local_n = spec.normals[i];
        item.u = u;
        item.v = v;
        min_cam_x = std::min(min_cam_x, item.cam_p[0]);
        max_cam_x = std::max(max_cam_x, item.cam_p[0]);
        vis.push_back(item);
    }

    const float x_cut = min_cam_x + static_cast<float>(occ_keep_frac) * (max_cam_x - min_cam_x) + 1e-4f;
    if (occ_keep_frac < 0.99) {
        for (const auto& it : vis) {
            if (it.cam_p[0] > x_cut) {
                out_depth_z16.at<uint16_t>(it.v, it.u) = 0;
            }
        }
    }

    for (const auto& it : vis) {
        if (occ_keep_frac < 0.99 && it.cam_p[0] > x_cut) continue;
        out_obs_pts.push_back(it.cam_p);
        const size_t off = out_obs_desc.size();
        out_obs_desc.resize(off + kDescDim);
        if (uni01(rng) < outlier_frac) {
            if (structured_collapse) {
                std::copy_n(spec.cad_desc.data(), kDescDim, &out_obs_desc[off]);
            } else {
                float nrm = 0.0f;
                for (size_t d = 0; d < kDescDim; ++d) {
                    const float val = rand_desc(rng);
                    out_obs_desc[off + d] = val;
                    nrm += val * val;
                }
                nrm = std::max(1e-6f, std::sqrt(nrm));
                for (size_t d = 0; d < kDescDim; ++d) out_obs_desc[off + d] /= nrm;
            }
        } else {
            makeDescriptor(it.local_p, it.local_n, &out_obs_desc[off]);
        }
    }
}

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = q * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

struct BenchSummaryRow {
    std::string cad_name;
    std::string scenario;
    int trials{0};
    double valid_rate{0.0};
    double accept_rate{0.0};
    double p50_trans_mm{0.0};
    double p95_trans_mm{0.0};
    double p50_rot_deg{0.0};
    double p95_rot_deg{0.0};
    double p50_add_mm{0.0};
    double p50_adds_mm{0.0};
    double mean_weak_rot{0.0};
    double p50_cond_rot{1.0};
    double mean_corr_uniq{0.0};
    double p50_ms{0.0};
};

} // namespace

int main(int argc, char** argv) {
    bool assert_gates = false;
    std::string out_json;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--assert-gates") assert_gates = true;
        else if (arg == "--output" && i + 1 < argc) out_json = argv[++i];
    }

    CameraIntrinsics intr;
    intr.width = 320;
    intr.height = 240;
    intr.fx = 320.0;
    intr.fy = 320.0;
    intr.cx = 160.0;
    intr.cy = 120.0;
    intr.ppx = 160.0;
    intr.ppy = 120.0;
    intr.depth_scale = 0.001;

    const std::vector<CadModelSpec> models = {
        buildAsymLBracket(),
        buildSymCuboid(),
        buildSo2Cylinder(),
    };
    const std::vector<Scenario> scenarios = {
        Scenario::CLEAN,
        Scenario::OCC_25,
        Scenario::OCC_45,
        Scenario::STRUCT_COLLAPSE,
    };

    const std::vector<cv::Vec3d> gt_eulers = {
        {18.0, -24.0,  22.0},
        {-20.0, 28.0, -35.0},
        {32.0,  15.0,  65.0},
        {-15.0, -32.0, 110.0},
        {24.0,  36.0, -95.0},
        {-28.0, 12.0, 145.0},
    };
    const std::vector<cv::Vec3d> gt_trans = {
        { 0.00,  0.00, 0.42},
        {-0.03,  0.02, 0.46},
        { 0.04, -0.02, 0.48},
        {-0.02, -0.03, 0.44},
        { 0.03,  0.03, 0.50},
        { 0.00, -0.01, 0.40},
    };

    std::vector<BenchSummaryRow> rows;
    std::cout << std::left << std::setw(15) << "CAD"
              << std::setw(16) << "Scenario"
              << std::setw(7) << "Valid"
              << std::setw(8) << "Accept"
              << std::setw(13) << "Trans(p50/95)"
              << std::setw(13) << "Rot(p50/95)"
              << std::setw(10) << "ADD/ADD-S"
              << std::setw(9) << "WeakRot"
              << std::setw(9) << "CondRot"
              << std::setw(9) << "CorrUniq"
              << "p50_ms\n";
    std::cout << std::string(118, '-') << "\n";

    std::mt19937 rng(2026);
    for (const auto& spec : models) {
        tmcad::UniversalPoseEstimator est;
        if (!est.configureSyntheticCad(spec.name, spec.pts, spec.normals,
                                       spec.centroids, spec.cad_desc, kDescDim,
                                       spec.symmetry_code, false)) {
            std::cerr << "Failed to configure synthetic CAD " << spec.name << "\n";
            return 2;
        }

        for (Scenario sc : scenarios) {
            BenchSummaryRow row;
            row.cad_name = spec.name;
            row.scenario = scenarioName(sc);
            row.trials = static_cast<int>(gt_eulers.size());

            std::vector<double> t_errs, r_errs, adds, addss, conds, lats;
            int valid_cnt = 0, accept_cnt = 0;
            double weak_sum = 0.0, uniq_sum = 0.0;
            int obs_cnt = 0;

            for (size_t k = 0; k < gt_eulers.size(); ++k) {
                const cv::Matx33d R_gt = eulerDegToR(gt_eulers[k][0], gt_eulers[k][1], gt_eulers[k][2]);
                const cv::Vec3d t_gt = gt_trans[k];

                std::vector<cv::Vec3f> obs_pts;
                std::vector<float> obs_desc;
                cv::Mat dep;
                renderSyntheticObservation(spec, R_gt, t_gt, intr, sc, rng, obs_pts, obs_desc, dep);

                const auto t0 = std::chrono::steady_clock::now();
                tmcad::ObjectPose p = est.estimateFromDescriptors(obs_pts, obs_desc, dep, intr, true);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                lats.push_back(ms);
                uniq_sum += static_cast<double>(p.corr_uniqueness_ratio);

                if (p.valid) {
                    ++valid_cnt;
                    if (tmcad::DetectionAcceptancePolicy::isAccepted(p, est.realBoundingDiagM(), false, false)) {
                        ++accept_cnt;
                    }
                    t_errs.push_back(cv::norm(p.t - t_gt) * 1000.0);
                    r_errs.push_back(symRotErrDeg(R_gt, p.R, spec.symmetry_code));
                    double a_mm = 0.0, as_mm = 0.0;
                    computeAddMetricsMm(spec.pts, R_gt, t_gt, p.R, p.t, a_mm, as_mm);
                    adds.push_back(a_mm);
                    addss.push_back(as_mm);
                    if (p.observability_valid) {
                        weak_sum += static_cast<double>(p.weak_rot_axis_count);
                        conds.push_back(p.rot_cond_ratio);
                        ++obs_cnt;
                    }
                }
            }

            row.valid_rate = static_cast<double>(valid_cnt) / std::max(1, row.trials);
            row.accept_rate = static_cast<double>(accept_cnt) / std::max(1, row.trials);
            row.p50_trans_mm = percentile(t_errs, 0.50);
            row.p95_trans_mm = percentile(t_errs, 0.95);
            row.p50_rot_deg = percentile(r_errs, 0.50);
            row.p95_rot_deg = percentile(r_errs, 0.95);
            row.p50_add_mm = percentile(adds, 0.50);
            row.p50_adds_mm = percentile(addss, 0.50);
            row.mean_weak_rot = (obs_cnt > 0) ? (weak_sum / obs_cnt) : 0.0;
            row.p50_cond_rot = percentile(conds, 0.50);
            row.mean_corr_uniq = uniq_sum / std::max(1, row.trials);
            row.p50_ms = percentile(lats, 0.50);
            rows.push_back(row);

            std::cout << std::left << std::setw(15) << row.cad_name
                      << std::setw(16) << row.scenario
                      << std::fixed << std::setprecision(2)
                      << std::setw(7) << row.valid_rate
                      << std::setw(8) << row.accept_rate
                      << std::setprecision(1)
                      << std::setw(13) << (std::to_string(static_cast<int>(std::round(row.p50_trans_mm * 10)) / 10) + "." +
                                           std::to_string(static_cast<int>(std::round(row.p50_trans_mm * 10)) % 10) + "/" +
                                           std::to_string(static_cast<int>(std::round(row.p95_trans_mm))))
                      << std::setw(13) << (std::to_string(static_cast<int>(std::round(row.p50_rot_deg * 10)) / 10) + "." +
                                           std::to_string(static_cast<int>(std::round(row.p50_rot_deg * 10)) % 10) + "/" +
                                           std::to_string(static_cast<int>(std::round(row.p95_rot_deg))))
                      << std::setw(10) << (std::to_string(static_cast<int>(std::round(row.p50_add_mm))) + "/" +
                                           std::to_string(static_cast<int>(std::round(row.p50_adds_mm))))
                      << std::setprecision(2) << std::setw(9) << row.mean_weak_rot
                      << std::setprecision(1) << std::setw(9) << row.p50_cond_rot
                      << std::setprecision(2) << std::setw(9) << row.mean_corr_uniq
                      << std::setprecision(1) << row.p50_ms << "\n";
        }
    }

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            ofs << "    {\"cad\": \"" << r.cad_name << "\", \"scenario\": \"" << r.scenario
                << "\", \"valid_rate\": " << r.valid_rate
                << ", \"accept_rate\": " << r.accept_rate
                << ", \"p50_trans_mm\": " << r.p50_trans_mm
                << ", \"p95_trans_mm\": " << r.p95_trans_mm
                << ", \"p50_rot_deg\": " << r.p50_rot_deg
                << ", \"p95_rot_deg\": " << r.p95_rot_deg
                << ", \"p50_add_mm\": " << r.p50_add_mm
                << ", \"p50_adds_mm\": " << r.p50_adds_mm
                << ", \"mean_weak_rot\": " << r.mean_weak_rot
                << ", \"p50_cond_rot\": " << r.p50_cond_rot
                << ", \"mean_corr_uniq\": " << r.mean_corr_uniq
                << ", \"p50_ms\": " << r.p50_ms << "}"
                << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }

    if (assert_gates) {
        auto findRow = [&](const std::string& cad, const std::string& sc) -> const BenchSummaryRow* {
            for (const auto& r : rows) {
                if (r.cad_name == cad && r.scenario == sc) return &r;
            }
            return nullptr;
        };
        const auto* asym_clean = findRow("asym_lbracket", "clean");
        const auto* asym_col = findRow("asym_lbracket", "struct_collapse");
        const auto* cyl_clean = findRow("so2_cylinder", "clean");
        if (!asym_clean || !asym_col || !cyl_clean) {
            std::cerr << "[FAIL] Missing required benchmark summary rows.\n";
            return 3;
        }
        if (asym_clean->valid_rate < 0.90 || asym_clean->p50_trans_mm >= 5.0 || asym_clean->p50_rot_deg >= 5.0) {
            std::cerr << "[FAIL] asym_lbracket clean gate missed: valid=" << asym_clean->valid_rate
                      << " trans_p50=" << asym_clean->p50_trans_mm
                      << " rot_p50=" << asym_clean->p50_rot_deg << "\n";
            return 4;
        }
        if (asym_col->mean_corr_uniq >= asym_clean->mean_corr_uniq * 0.80) {
            std::cerr << "[FAIL] struct_collapse failed to lower corr_uniqueness_ratio: clean="
                      << asym_clean->mean_corr_uniq << " col=" << asym_col->mean_corr_uniq << "\n";
            return 5;
        }
        if (cyl_clean->p50_cond_rot <= 8.0 && cyl_clean->mean_weak_rot < 1.0) {
            std::cerr << "[FAIL] so2_cylinder failed to report rotational weak axis observability: cond="
                      << cyl_clean->p50_cond_rot << " weak=" << cyl_clean->mean_weak_rot << "\n";
            return 6;
        }
        std::cout << "[PASS] CAD2Pose 6DoF benchmark gates passed.\n";
    }
    return 0;
}
