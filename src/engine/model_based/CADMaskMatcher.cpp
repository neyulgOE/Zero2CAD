#include "CADMaskMatcher.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>

namespace tmcad {

namespace {

cv::Mat letterboxSquare(const cv::Mat& src, int dst_size, const cv::Scalar& bg,
                        int interp, float* out_scale = nullptr,
                        int* out_pad_x = nullptr, int* out_pad_y = nullptr) {
    const int h = src.rows;
    const int w = src.cols;
    const float scale = static_cast<float>(dst_size) / static_cast<float>(std::max(1, std::max(h, w)));
    const int nh = std::max(1, static_cast<int>(std::round(h * scale)));
    const int nw = std::max(1, static_cast<int>(std::round(w * scale)));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh), 0.0, 0.0, interp);

    cv::Mat out(dst_size, dst_size, src.type(), bg);
    const int x0 = (dst_size - nw) / 2;
    const int y0 = (dst_size - nh) / 2;
    resized.copyTo(out(cv::Rect(x0, y0, nw, nh)));
    if (out_scale) *out_scale = scale;
    if (out_pad_x) *out_pad_x = x0;
    if (out_pad_y) *out_pad_y = y0;
    return out;
}

cv::Mat letterbox224(const cv::Mat& src, int bg_val, int interp) {
    const int h = src.rows;
    const int w = src.cols;
    const float scale = 200.0f / static_cast<float>(std::max(1, std::max(h, w)));
    const int nh = std::max(1, static_cast<int>(std::round(h * scale)));
    const int nw = std::max(1, static_cast<int>(std::round(w * scale)));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh), 0.0, 0.0, interp);

    const cv::Scalar bg = (src.channels() == 1)
        ? cv::Scalar(bg_val)
        : cv::Scalar(bg_val, bg_val, bg_val);
    cv::Mat out(224, 224, src.type(), bg);
    const int x0 = (224 - nw) / 2;
    const int y0 = (224 - nh) / 2;
    resized.copyTo(out(cv::Rect(x0, y0, nw, nh)));
    return out;
}

double computeMaskPCATheta(const cv::Mat& bin_mask, bool& is_elongated) {
    cv::Moments m = cv::moments(bin_mask, true);
    if (m.m00 < 1e-3) {
        is_elongated = false;
        return 0.0;
    }
    const double mu20 = m.mu20 / m.m00;
    const double mu02 = m.mu02 / m.m00;
    const double mu11 = m.mu11 / m.m00;
    const double diff = mu20 - mu02;
    const double delta = std::sqrt(4.0 * mu11 * mu11 + diff * diff);
    const double lambda1 = 0.5 * (mu20 + mu02 + delta);
    const double lambda2 = std::max(1e-6, 0.5 * (mu20 + mu02 - delta));
    is_elongated = (lambda1 / lambda2 >= 1.35);
    return 0.5 * std::atan2(2.0 * mu11, diff);
}

} // namespace

bool CADMaskMatcher::initBackbones(const std::string& fastsam_onnx_path,
                                   const std::string& dinov2_onnx_path) {
    if (_backbones_ready && _loaded_fastsam_path == fastsam_onnx_path &&
        _loaded_dinov2_path == dinov2_onnx_path) {
        return true;
    }

    try {
        if (!_ort_env) {
            _ort_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "CADMaskMatcher");
        }
        const unsigned hw_threads = std::max(2u, std::thread::hardware_concurrency() / 2);
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(static_cast<int>(hw_threads));
        opts.SetInterOpNumThreads(1);
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        const char* force_cpu = std::getenv("Z2C_FORCE_CPU");
        const bool want_cuda = !(force_cpu && std::string(force_cpu) == "1");
        bool cuda_ok = false;
        if (want_cuda) {
            try {
                OrtCUDAProviderOptions cuda_opts;
                cuda_opts.device_id = 0;
                cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
                cuda_opts.do_copy_in_default_stream = 1;
                opts.AppendExecutionProvider_CUDA(cuda_opts);
                cuda_ok = true;
            } catch (const std::exception& e) {
                std::cerr << "[CADMaskMatcher] CUDA EP unavailable (" << e.what() << "), falling back to CPU.\n";
            }
        }

        try {
            _fastsam_sess = std::make_unique<Ort::Session>(*_ort_env, fastsam_onnx_path.c_str(), opts);
            _dinov2_sess = std::make_unique<Ort::Session>(*_ort_env, dinov2_onnx_path.c_str(), opts);
        } catch (const std::exception& e) {
            if (!cuda_ok) throw;
            std::cerr << "[CADMaskMatcher] CUDA session creation failed (" << e.what() << "), retrying on CPU.\n";
            Ort::SessionOptions cpu_opts;
            cpu_opts.SetIntraOpNumThreads(static_cast<int>(hw_threads));
            cpu_opts.SetInterOpNumThreads(1);
            cpu_opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
            cpu_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            _fastsam_sess = std::make_unique<Ort::Session>(*_ort_env, fastsam_onnx_path.c_str(), cpu_opts);
            _dinov2_sess = std::make_unique<Ort::Session>(*_ort_env, dinov2_onnx_path.c_str(), cpu_opts);
        }

        Ort::AllocatorWithDefaultOptions alloc;
        _fastsam_in_name = _fastsam_sess->GetInputNameAllocated(0, alloc).get();
        _fastsam_out_names.clear();
        const size_t n_fs_out = _fastsam_sess->GetOutputCount();
        for (size_t i = 0; i < n_fs_out; ++i) {
            _fastsam_out_names.emplace_back(_fastsam_sess->GetOutputNameAllocated(i, alloc).get());
        }
        _dinov2_in_name = _dinov2_sess->GetInputNameAllocated(0, alloc).get();
        _dinov2_out_name = _dinov2_sess->GetOutputNameAllocated(0, alloc).get();

        _loaded_fastsam_path = fastsam_onnx_path;
        _loaded_dinov2_path = dinov2_onnx_path;
        _backbones_ready = (n_fs_out >= 2);
        if (_backbones_ready) {
            std::cout << "[CADMaskMatcher] Loaded shared backbones: FastSAM + DINOv2\n";
        }
        return _backbones_ready;
    } catch (const std::exception& e) {
        std::cerr << "[CADMaskMatcher] Failed to init backbones: " << e.what() << "\n";
        _backbones_ready = false;
        return false;
    }
}

bool CADMaskMatcher::loadTemplates(const std::string& templates_bin_path) {
    _templates_ready = false;
    _templates.clear();

    std::ifstream ifs(templates_bin_path, std::ios::binary);
    if (!ifs.is_open()) return false;

    char magic[8] = {0};
    ifs.read(magic, 8);
    if (!ifs || std::memcmp(magic, "CADMV01\0", 8) != 0) {
        std::cerr << "[CADMaskMatcher] Invalid template magic in " << templates_bin_path << "\n";
        return false;
    }

    uint32_t num_views = 0, feat_dim = 0, mask_size = 0;
    ifs.read(reinterpret_cast<char*>(&num_views), 4);
    ifs.read(reinterpret_cast<char*>(&feat_dim), 4);
    ifs.read(reinterpret_cast<char*>(&mask_size), 4);
    constexpr uint32_t kMaxViews = 2048;
    constexpr uint32_t kMaxFeatDim = 4096;
    constexpr uint32_t kMinMaskSize = 8;
    constexpr uint32_t kMaxMaskSize = 256;
    constexpr uint64_t kMaxTemplateFileBytes = 256ULL * 1024ULL * 1024ULL;
    if (!ifs || num_views == 0 || num_views > kMaxViews ||
        feat_dim == 0 || feat_dim > kMaxFeatDim ||
        mask_size < kMinMaskSize || mask_size > kMaxMaskSize) {
        std::cerr << "[CADMaskMatcher] Invalid template header dimensions in " << templates_bin_path << "\n";
        return false;
    }

    const uint64_t per_view_bytes =
        9ULL * sizeof(float) +
        static_cast<uint64_t>(feat_dim) * sizeof(float) +
        static_cast<uint64_t>(mask_size) * static_cast<uint64_t>(mask_size);
    const uint64_t expected_bytes = 8ULL + 12ULL + static_cast<uint64_t>(num_views) * per_view_bytes;
    std::error_code ec;
    const uint64_t actual_bytes = std::filesystem::file_size(templates_bin_path, ec);
    if (ec || expected_bytes > kMaxTemplateFileBytes || actual_bytes < expected_bytes) {
        std::cerr << "[CADMaskMatcher] Corrupt or truncated template binary: " << templates_bin_path << "\n";
        return false;
    }

    _feat_dim = feat_dim;
    _mask_size = mask_size;
    _templates.resize(num_views);
    const size_t m_bytes = static_cast<size_t>(mask_size) * mask_size;

    for (uint32_t i = 0; i < num_views; ++i) {
        float r_buf[9] = {0};
        ifs.read(reinterpret_cast<char*>(r_buf), 9 * sizeof(float));
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                _templates[i].R_cw(r, c) = static_cast<double>(r_buf[r * 3 + c]);
            }
        }
        _templates[i].feat.resize(feat_dim);
        ifs.read(reinterpret_cast<char*>(_templates[i].feat.data()), feat_dim * sizeof(float));
        _templates[i].mask_64.resize(m_bytes);
        ifs.read(reinterpret_cast<char*>(_templates[i].mask_64.data()), m_bytes);
        if (!ifs) {
            _templates.clear();
            return false;
        }
        const size_t n_words = (m_bytes + 63) / 64;
        _templates[i].mask_bits.assign(n_words, 0ULL);
        for (size_t p = 0; p < m_bytes; ++p) {
            if (_templates[i].mask_64[p]) {
                _templates[i].mask_bits[p >> 6] |= (1ULL << (p & 63));
            }
        }
    }

    _templates_ready = true;
    std::cout << "[CADMaskMatcher] Loaded " << num_views << " multi-view templates from "
              << templates_bin_path << "\n";
    return true;
}

void CADMaskMatcher::clearTemplates() {
    _templates.clear();
    _templates_ready = false;
}

std::vector<MatchedMaskCandidate> CADMaskMatcher::match(const cv::Mat& rgb_bgr,
                                                        const cv::Mat& depth_z16,
                                                        const CameraIntrinsics& intr,
                                                        double cad_diag_m,
                                                        int top_k) const {
    std::vector<MatchedMaskCandidate> results;
    if (!isReady() || rgb_bgr.empty() || rgb_bgr.channels() != 3) return results;

    const int img_h = rgb_bgr.rows;
    const int img_w = rgb_bgr.cols;
    const double img_area = static_cast<double>(img_h) * img_w;

    // 1. Run FastSAM-s (640x640 letterboxed RGB 0..1)
    float fs_scale = 1.0f;
    int fs_pad_x = 0, fs_pad_y = 0;
    cv::Mat fs_bgr = letterboxSquare(rgb_bgr, 640, cv::Scalar(114, 114, 114),
                                     cv::INTER_LINEAR, &fs_scale, &fs_pad_x, &fs_pad_y);
    cv::Mat fs_rgb;
    cv::cvtColor(fs_bgr, fs_rgb, cv::COLOR_BGR2RGB);

    std::vector<float> fs_input(3 * 640 * 640);
    const int plane = 640 * 640;
    for (int y = 0; y < 640; ++y) {
        const cv::Vec3b* row = fs_rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < 640; ++x) {
            const int idx = y * 640 + x;
            fs_input[idx] = static_cast<float>(row[x][0]) / 255.0f;
            fs_input[plane + idx] = static_cast<float>(row[x][1]) / 255.0f;
            fs_input[2 * plane + idx] = static_cast<float>(row[x][2]) / 255.0f;
        }
    }

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<int64_t, 4> fs_shape{1, 3, 640, 640};
    Ort::Value fs_tensor = Ort::Value::CreateTensor<float>(
        mem_info, fs_input.data(), fs_input.size(), fs_shape.data(), fs_shape.size());

    const char* fs_in_names[] = {_fastsam_in_name.c_str()};
    std::vector<const char*> fs_out_names;
    for (const auto& s : _fastsam_out_names) fs_out_names.push_back(s.c_str());

    auto fs_outs = _fastsam_sess->Run(
        Ort::RunOptions{nullptr}, fs_in_names, &fs_tensor, 1,
        fs_out_names.data(), fs_out_names.size());
    if (fs_outs.size() < 2) return results;

    const float* det_ptr = fs_outs[0].GetTensorData<float>();   // [1, 37, 8400]
    const float* proto_ptr = fs_outs[1].GetTensorData<float>(); // [1, 32, 160, 160]
    auto det_shape = fs_outs[0].GetTensorTypeAndShapeInfo().GetShape();
    auto proto_shape = fs_outs[1].GetTensorTypeAndShapeInfo().GetShape();
    if (det_shape.size() != 3 || proto_shape.size() != 4) return results;

    const int n_ch = static_cast<int>(det_shape[1]);   // 37 = 4 + 1 + 32
    const int n_anc = static_cast<int>(det_shape[2]);  // 8400
    const int n_proto = static_cast<int>(proto_shape[1]); // 32
    const int ph = static_cast<int>(proto_shape[2]);   // 160
    const int pw = static_cast<int>(proto_shape[3]);   // 160
    if (n_ch < 5 + n_proto) return results;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> anc_indices;
    for (int j = 0; j < n_anc; ++j) {
        const float conf = det_ptr[4 * n_anc + j];
        if (conf < 0.35f) continue;
        const float cx = det_ptr[0 * n_anc + j];
        const float cy = det_ptr[1 * n_anc + j];
        const float bw = det_ptr[2 * n_anc + j];
        const float bh = det_ptr[3 * n_anc + j];
        boxes.emplace_back(
            static_cast<int>(std::round(cx - 0.5f * bw)),
            static_cast<int>(std::round(cy - 0.5f * bh)),
            static_cast<int>(std::round(bw)),
            static_cast<int>(std::round(bh)));
        scores.push_back(conf);
        anc_indices.push_back(j);
    }

    std::vector<int> nms_idx;
    cv::dnn::NMSBoxes(boxes, scores, 0.35f, 0.70f, nms_idx);
    if (nms_idx.empty()) return results;
    std::sort(nms_idx.begin(), nms_idx.end(), [&](int a, int b) {
        return scores[a] > scores[b];
    });
    if (nms_idx.size() > 30) nms_idx.resize(30);

    struct RawMask {
        cv::Mat mask_u8;
        cv::Rect bbox;
        int area{0};
    };
    std::vector<RawMask> raw_masks;
    raw_masks.reserve(nms_idx.size());

    const float proto_scale = static_cast<float>(pw) / 640.0f;
    for (int k : nms_idx) {
        const int j = anc_indices[k];
        const cv::Rect& b640 = boxes[k];
        const int px0 = std::clamp(static_cast<int>(std::floor(b640.x * proto_scale)), 0, pw - 1);
        const int py0 = std::clamp(static_cast<int>(std::floor(b640.y * proto_scale)), 0, ph - 1);
        const int px1 = std::clamp(static_cast<int>(std::ceil((b640.x + b640.width) * proto_scale)), px0 + 1, pw);
        const int py1 = std::clamp(static_cast<int>(std::ceil((b640.y + b640.height) * proto_scale)), py0 + 1, ph);

        cv::Mat mask160 = cv::Mat::zeros(ph, pw, CV_8UC1);
        for (int py = py0; py < py1; ++py) {
            uint8_t* mrow = mask160.ptr<uint8_t>(py);
            for (int px = px0; px < px1; ++px) {
                float acc = 0.0f;
                const int p_off = py * pw + px;
                for (int c = 0; c < n_proto; ++c) {
                    acc += det_ptr[(5 + c) * n_anc + j] * proto_ptr[c * ph * pw + p_off];
                }
                if (acc > 0.0f) mrow[px] = 255;
            }
        }

        cv::Mat mask640;
        cv::resize(mask160, mask640, cv::Size(640, 640), 0.0, 0.0, cv::INTER_NEAREST);
        const int crop_w = std::max(1, static_cast<int>(std::round(img_w * fs_scale)));
        const int crop_h = std::max(1, static_cast<int>(std::round(img_h * fs_scale)));
        const cv::Rect valid_rect(
            std::clamp(fs_pad_x, 0, 639),
            std::clamp(fs_pad_y, 0, 639),
            std::min(crop_w, 640 - std::clamp(fs_pad_x, 0, 639)),
            std::min(crop_h, 640 - std::clamp(fs_pad_y, 0, 639)));
        cv::Mat mask_full;
        cv::resize(mask640(valid_rect), mask_full, cv::Size(img_w, img_h), 0.0, 0.0, cv::INTER_NEAREST);

        const int area = cv::countNonZero(mask_full);
        if (area < 0.004 * img_area || area > 0.55 * img_area) continue;
        std::vector<cv::Point> nz;
        cv::findNonZero(mask_full, nz);
        if (nz.empty()) continue;
        raw_masks.push_back({std::move(mask_full), cv::boundingRect(nz), area});
    }

    if (raw_masks.empty()) return results;

    // 2. Build single + pixel-adjacent merged candidates
    std::vector<cv::Mat> dilated(raw_masks.size());
    const cv::Mat kern = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9));
    for (size_t i = 0; i < raw_masks.size(); ++i) {
        cv::dilate(raw_masks[i].mask_u8, dilated[i], kern);
    }

    struct CandMask {
        cv::Mat mask_u8;
        cv::Rect bbox;
    };
    std::vector<CandMask> cands;
    cands.reserve(raw_masks.size() * 3);
    for (const auto& rm : raw_masks) {
        cands.push_back({rm.mask_u8, rm.bbox});
    }
    for (size_t i = 0; i < raw_masks.size(); ++i) {
        for (size_t j = i + 1; j < raw_masks.size(); ++j) {
            if (raw_masks[i].area + raw_masks[j].area > 0.45 * img_area) continue;
            // Quick bbox check before pixel touch test or vertical-band alignment (e.g. label splitting bottle)
            const auto& bi = raw_masks[i].bbox;
            const auto& bj = raw_masks[j].bbox;
            const int x_ov = std::min(bi.x + bi.width, bj.x + bj.width) - std::max(bi.x, bj.x);
            const int v_gap = std::max(bj.y - (bi.y + bi.height), bi.y - (bj.y + bj.height));
            const bool vert_aligned = (x_ov >= static_cast<int>(0.45 * std::min(bi.width, bj.width)) && v_gap <= 28);
            const cv::Rect expanded(bi.x - 10, bi.y - 10, bi.width + 20, bi.height + 20);
            if (!vert_aligned && (expanded & bj).area() <= 0) continue;

            bool should_merge = vert_aligned;
            if (!should_merge) {
                cv::Mat inter;
                cv::bitwise_and(dilated[i], raw_masks[j].mask_u8, inter);
                should_merge = (cv::countNonZero(inter) >= 10);
            }
            if (should_merge) {
                cv::Mat merged;
                cv::bitwise_or(raw_masks[i].mask_u8, raw_masks[j].mask_u8, merged);
                cands.push_back({std::move(merged), bi | bj});
            }
        }
    }

    // 2b. Physical 2D/3D scale consistency filter + fast 64x64 Silhouette pre-filter before DINOv2
    const bool has_depth_scale = (!depth_z16.empty() && depth_z16.type() == CV_16UC1 &&
                                  depth_z16.cols == img_w && depth_z16.rows == img_h &&
                                  cad_diag_m > 0.02);
    const double fx = (intr.fx > 100.0) ? intr.fx : 600.0;
    const double fy = (intr.fy > 100.0) ? intr.fy : fx;
    const double d_scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;

    const int m_sz = static_cast<int>(_mask_size);
    const int n_tpl = static_cast<int>(_templates.size());
    const int m_area = m_sz * m_sz;

    struct PreFilteredCand {
        size_t cand_idx;
        float max_sil_iou;
        std::vector<uint8_t> mask_64;
        std::vector<uint64_t> mask_bits;
    };
    const size_t n_words = (static_cast<size_t>(m_area) + 63) / 64;
    auto computeBitIoU = [n_words](const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) -> float {
        int inter_cnt = 0, union_cnt = 0;
        for (size_t w = 0; w < n_words; ++w) {
            inter_cnt += __builtin_popcountll(a[w] & b[w]);
            union_cnt += __builtin_popcountll(a[w] | b[w]);
        }
        return (union_cnt > 0) ? (static_cast<float>(inter_cnt) / static_cast<float>(union_cnt)) : 0.0f;
    };
    std::vector<PreFilteredCand> kept_cands;
    kept_cands.reserve(cands.size());

    for (size_t idx = 0; idx < cands.size(); ++idx) {
        const cv::Rect& b = cands[idx].bbox;
        if (has_depth_scale) {
            std::vector<double> zs;
            zs.reserve(64);
            const int sv = std::max(1, b.height / 10);
            const int su = std::max(1, b.width / 10);
            for (int v = b.y; v < b.y + b.height; v += sv) {
                const uint16_t* drow = depth_z16.ptr<uint16_t>(v);
                const uint8_t* mrow = cands[idx].mask_u8.ptr<uint8_t>(v);
                for (int u = b.x; u < b.x + b.width; u += su) {
                    if (mrow[u] > 127 && drow[u] > 150) {
                        zs.push_back(static_cast<double>(drow[u]) * d_scale);
                    }
                }
            }
            if (zs.size() >= 10) {
                std::sort(zs.begin(), zs.end());
                const double z_med = zs[zs.size() / 2];
                const double est_diag = z_med * std::hypot(static_cast<double>(b.width) / fx,
                                                           static_cast<double>(b.height) / fy);
                if (est_diag < 0.48 * cad_diag_m || est_diag > 1.45 * cad_diag_m) {
                    continue;
                }
            }
        }

        cv::Mat m224 = letterbox224(cands[idx].mask_u8(b), 0, cv::INTER_NEAREST);
        cv::Mat m64;
        cv::resize(m224, m64, cv::Size(m_sz, m_sz), 0.0, 0.0, cv::INTER_NEAREST);
        std::vector<uint8_t> cm64(m_area, 0);
        std::vector<uint64_t> cm_bits(n_words, 0ULL);
        for (int y = 0; y < m_sz; ++y) {
            const uint8_t* mrow = m64.ptr<uint8_t>(y);
            for (int x = 0; x < m_sz; ++x) {
                if (mrow[x] > 127) {
                    const size_t p = static_cast<size_t>(y * m_sz + x);
                    cm64[p] = 1;
                    cm_bits[p >> 6] |= (1ULL << (p & 63));
                }
            }
        }

        float max_iou = 0.0f;
        for (int t = 0; t < n_tpl; ++t) {
            const float iou = computeBitIoU(cm_bits, _templates[t].mask_bits);
            if (iou > max_iou) max_iou = iou;
        }
        if (max_iou >= 0.35f) {
            kept_cands.push_back({idx, max_iou, std::move(cm64), std::move(cm_bits)});
        }
    }

    if (kept_cands.empty()) return results;
    std::sort(kept_cands.begin(), kept_cands.end(), [](const PreFilteredCand& a, const PreFilteredCand& b) {
        return a.max_sil_iou > b.max_sil_iou;
    });
    // Pre-DINOv2 candidate deduplication (near-identical FastSAM masks)
    std::vector<PreFilteredCand> deduped;
    deduped.reserve(kept_cands.size());
    for (auto& cand : kept_cands) {
        const cv::Rect& cb = cands[cand.cand_idx].bbox;
        bool dup = false;
        for (const auto& kept : deduped) {
            const cv::Rect& kb = cands[kept.cand_idx].bbox;
            const float inter_area = static_cast<float>((cb & kb).area());
            const float union_area = static_cast<float>(cb.area() + kb.area()) - inter_area;
            const float box_iou = (union_area > 1e-6f) ? (inter_area / union_area) : 0.0f;
            const int min_area = std::min(cb.area(), kb.area());
            const int max_area = std::max(cb.area(), kb.area());
            const float area_ratio = (max_area > 0) ? (static_cast<float>(min_area) / static_cast<float>(max_area)) : 0.0f;
            if (box_iou > 0.82f && area_ratio > 0.80f) {
                dup = true;
                break;
            }
        }
        if (!dup) deduped.push_back(std::move(cand));
    }
    kept_cands.swap(deduped);

    constexpr size_t kMaxDinoCands = 6;
    if (kept_cands.size() > kMaxDinoCands) kept_cands.resize(kMaxDinoCands);

    // 3. Batch-encode only pre-filtered candidates with DINOv2-vits14 ONNX
    const int n_cand = static_cast<int>(kept_cands.size());
    std::vector<float> dino_in(static_cast<size_t>(n_cand) * 3 * 224 * 224);

    const float mean_rgb[3] = {0.485f, 0.456f, 0.406f};
    const float std_rgb[3] = {0.229f, 0.224f, 0.225f};
    const size_t plane224 = 224 * 224;

    for (int k = 0; k < n_cand; ++k) {
        const auto& cm = cands[kept_cands[k].cand_idx];
        const cv::Rect& b = cm.bbox;
        cv::Mat masked_crop(b.height, b.width, CV_8UC3, cv::Scalar(128, 128, 128));
        rgb_bgr(b).copyTo(masked_crop, cm.mask_u8(b));
        cv::Mat c224 = letterbox224(masked_crop, 128, cv::INTER_AREA);
        cv::Mat c224_rgb;
        cv::cvtColor(c224, c224_rgb, cv::COLOR_BGR2RGB);

        float* dst = dino_in.data() + static_cast<size_t>(k) * 3 * plane224;
        for (int y = 0; y < 224; ++y) {
            const cv::Vec3b* row = c224_rgb.ptr<cv::Vec3b>(y);
            for (int x = 0; x < 224; ++x) {
                const int p = y * 224 + x;
                dst[p] = (static_cast<float>(row[x][0]) / 255.0f - mean_rgb[0]) / std_rgb[0];
                dst[plane224 + p] = (static_cast<float>(row[x][1]) / 255.0f - mean_rgb[1]) / std_rgb[1];
                dst[2 * plane224 + p] = (static_cast<float>(row[x][2]) / 255.0f - mean_rgb[2]) / std_rgb[2];
            }
        }
    }

    const std::array<int64_t, 4> dn_shape{n_cand, 3, 224, 224};
    Ort::Value dn_tensor = Ort::Value::CreateTensor<float>(
        mem_info, dino_in.data(), dino_in.size(), dn_shape.data(), dn_shape.size());
    const char* dn_in_names[] = {_dinov2_in_name.c_str()};
    const char* dn_out_names[] = {_dinov2_out_name.c_str()};
    auto dn_outs = _dinov2_sess->Run(
        Ort::RunOptions{nullptr}, dn_in_names, &dn_tensor, 1, dn_out_names, 1);
    const float* emb_ptr = dn_outs[0].GetTensorData<float>();

    // 4. Score against templates: 0.72 * dino_cosine + 0.28 * mask_iou_64
    std::vector<MatchedMaskCandidate> scored;
    scored.reserve(n_cand);
    const int fdim = static_cast<int>(_feat_dim);

    for (int k = 0; k < n_cand; ++k) {
        const float* f = emb_ptr + static_cast<size_t>(k) * fdim;
        const auto& cm = kept_cands[k].mask_64;
        const auto& cm_bits = kept_cands[k].mask_bits;
        float best_total = -1.0f;
        float best_cos = -1.0f;
        float best_iou = 0.0f;
        int best_t = -1;
        for (int t = 0; t < n_tpl; ++t) {
            const float* tf = _templates[t].feat.data();
            float dot = 0.0f;
            for (int d = 0; d < fdim; ++d) dot += f[d] * tf[d];
            const float iou_t = computeBitIoU(cm_bits, _templates[t].mask_bits);
            const float tot_t = 0.65f * dot + 0.35f * iou_t;
            if (tot_t > best_total) {
                best_total = tot_t;
                best_cos = dot;
                best_iou = iou_t;
                best_t = t;
            }
        }
        if (best_t < 0) continue;
        const auto& tm = _templates[best_t].mask_64;
        const float iou = best_iou;
        const float total_score = best_total;

        const auto& orig_c = cands[kept_cands[k].cand_idx];
        cv::Mat cm_mat(m_sz, m_sz, CV_8UC1, const_cast<uint8_t*>(cm.data()));
        cv::Mat tm_mat(m_sz, m_sz, CV_8UC1, const_cast<uint8_t*>(tm.data()));
        bool obs_el = false, tpl_el = false;
        const double theta_obs = computeMaskPCATheta(cm_mat, obs_el);
        const double theta_tpl = computeMaskPCATheta(tm_mat, tpl_el);

        MatchedMaskCandidate mc;
        mc.mask_u8 = orig_c.mask_u8;
        mc.bbox = orig_c.bbox;
        mc.R_cw_prior = _templates[best_t].R_cw;
        mc.dtheta_pca_rad = (obs_el && tpl_el) ? (theta_obs - theta_tpl) : 0.0;
        mc.pca_elongated = (obs_el && tpl_el);
        mc.score = total_score;
        mc.dino_sim = best_cos;
        mc.sil_iou = iou;
        mc.matched_view_idx = best_t;
        mc.dino_feat.assign(f, f + fdim);
        double fn2 = 0.0;
        for (float v : mc.dino_feat) fn2 += static_cast<double>(v) * v;
        if (fn2 > 1e-12) {
            const float inv_fn = static_cast<float>(1.0 / std::sqrt(fn2));
            for (float& v : mc.dino_feat) v *= inv_fn;
        }
        scored.push_back(std::move(mc));
    }

    std::sort(scored.begin(), scored.end(), [](const MatchedMaskCandidate& a, const MatchedMaskCandidate& b) {
        return a.score > b.score;
    });

    // Deduplicate overlapping candidates
    for (auto& cand : scored) {
        bool dup = false;
        for (const auto& kept : results) {
            const cv::Rect inter_r = cand.bbox & kept.bbox;
            if (inter_r.area() > 0) {
                const float box_iou = static_cast<float>(inter_r.area()) /
                                      static_cast<float>(cand.bbox.area() + kept.bbox.area() - inter_r.area());
                if (box_iou > 0.75f) {
                    dup = true;
                    break;
                }
            }
        }
        if (!dup) {
            results.push_back(std::move(cand));
            if (static_cast<int>(results.size()) >= top_k) break;
        }
    }
    return results;
}

} // namespace tmcad

