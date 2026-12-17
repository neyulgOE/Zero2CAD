#include "z2c/primitives/KissCompatibilityGraph.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>

namespace z2c {

bool KissCompatibilityGraph::solveWeightedKabsch(const std::vector<Correspondence3D>& corrs,
                                                 const std::vector<int>& indices,
                                                 cv::Matx33d& out_R,
                                                 cv::Vec3d& out_t,
                                                 double* out_rmse) {
    if (indices.size() < 3) return false;

    cv::Vec3d c_obs(0.0, 0.0, 0.0);
    cv::Vec3d c_cad(0.0, 0.0, 0.0);
    double w_sum = 0.0;

    for (int idx : indices) {
        const double w = std::max(1e-4, static_cast<double>(corrs[idx].weight));
        c_obs += w * cv::Vec3d(corrs[idx].p_obs[0], corrs[idx].p_obs[1], corrs[idx].p_obs[2]);
        c_cad += w * cv::Vec3d(corrs[idx].q_cad[0], corrs[idx].q_cad[1], corrs[idx].q_cad[2]);
        w_sum += w;
    }
    if (w_sum <= 1e-8) return false;
    c_obs *= (1.0 / w_sum);
    c_cad *= (1.0 / w_sum);

    cv::Matx33d H = cv::Matx33d::zeros();
    cv::Matx33d Cov_p = cv::Matx33d::zeros();
    cv::Matx33d Cov_q = cv::Matx33d::zeros();
    for (int idx : indices) {
        const double w = std::max(1e-4, static_cast<double>(corrs[idx].weight));
        const cv::Vec3d dp = cv::Vec3d(corrs[idx].p_obs[0], corrs[idx].p_obs[1], corrs[idx].p_obs[2]) - c_obs;
        const cv::Vec3d dq = cv::Vec3d(corrs[idx].q_cad[0], corrs[idx].q_cad[1], corrs[idx].q_cad[2]) - c_cad;
        H += w * (dq * dp.t());
        Cov_p += (w / w_sum) * (dp * dp.t());
        Cov_q += (w / w_sum) * (dq * dq.t());
    }
    cv::Vec3d evals_p, evals_q;
    if (!cv::eigen(Cov_p, evals_p) || !cv::eigen(Cov_q, evals_q)) return false;
    // Reject 1D collinear configurations where rotation around the line is unobservable
    if (evals_p[0] <= 1e-10 || evals_q[0] <= 1e-10 ||
        evals_p[1] <= 1e-6 * evals_p[0] || evals_q[1] <= 1e-6 * evals_q[0]) {
        return false;
    }

    cv::Mat U, S, Vt;
    cv::SVDecomp(cv::Mat(H), S, U, Vt);
    cv::Mat R_mat = Vt.t() * U.t();
    if (cv::determinant(R_mat) < 0.0) {
        cv::Mat V = Vt.t();
        V.col(2) *= -1.0;
        R_mat = V * U.t();
    }

    out_R = cv::Matx33d(reinterpret_cast<const double*>(R_mat.ptr<double>(0)));
    out_t = c_obs - out_R * c_cad;

    if (out_rmse) {
        double sq_err = 0.0;
        for (int idx : indices) {
            const cv::Vec3d p(corrs[idx].p_obs[0], corrs[idx].p_obs[1], corrs[idx].p_obs[2]);
            const cv::Vec3d q(corrs[idx].q_cad[0], corrs[idx].q_cad[1], corrs[idx].q_cad[2]);
            const cv::Vec3d diff = p - (out_R * q + out_t);
            sq_err += diff.dot(diff);
        }
        *out_rmse = std::sqrt(sq_err / static_cast<double>(indices.size()));
    }
    return true;
}

std::vector<GraphPoseHypothesis> KissCompatibilityGraph::solveMultiHypotheses(
    const std::vector<Correspondence3D>& corrs,
    const Config& cfg) {
    std::vector<GraphPoseHypothesis> results;
    const int N_raw = static_cast<int>(corrs.size());
    if (N_raw < 3) return results;

    // Keep top-512 highest-weight correspondences so pairwise graph stays < 0.5 MB in L2 cache
    std::vector<int> order(N_raw);
    std::iota(order.begin(), order.end(), 0);
    const int M = std::min(N_raw, 512);
    if (N_raw > M) {
        std::partial_sort(order.begin(), order.begin() + M, order.end(),
                          [&](int a, int b) { return corrs[a].weight > corrs[b].weight; });
        order.resize(M);
    }

    // 1. Build pairwise rigidity compatibility graph
    std::vector<std::vector<int>> adj(M);
    for (int i = 0; i < M; ++i) {
        const auto& ci = corrs[order[i]];
        const bool has_ni = (ci.n_obs.dot(ci.n_obs) > 0.5f && ci.n_cad.dot(ci.n_cad) > 0.5f);
        for (int j = i + 1; j < M; ++j) {
            const auto& cj = corrs[order[j]];
            const cv::Vec3f dp = ci.p_obs - cj.p_obs;
            const cv::Vec3f dq = ci.q_cad - cj.q_cad;
            const double len_p = std::sqrt(dp.dot(dp));
            const double len_q = std::sqrt(dq.dot(dq));
            if (len_p < cfg.min_pair_sep_m || len_q < cfg.min_pair_sep_m) continue;
            if (std::abs(len_p - len_q) > cfg.distance_tol_m) continue;

            if (has_ni && cj.n_obs.dot(cj.n_obs) > 0.5f && cj.n_cad.dot(cj.n_cad) > 0.5f) {
                const double dot_obs = ci.n_obs.dot(cj.n_obs);
                const double dot_cad = ci.n_cad.dot(cj.n_cad);
                if (std::abs(dot_obs - dot_cad) > (1.0 - cfg.normal_cos_min)) continue;
            }
            adj[i].push_back(j);
            adj[j].push_back(i);
        }
    }

    // 2. Linear-time O(|V| + |E|) Matula-Beck k-core degeneracy pruning
    std::vector<int> deg(M);
    int max_deg = 0;
    for (int i = 0; i < M; ++i) {
        deg[i] = static_cast<int>(adj[i].size());
        max_deg = std::max(max_deg, deg[i]);
    }
    if (max_deg < cfg.min_clique_size - 1) return results;

    std::vector<std::vector<int>> bins(max_deg + 1);
    for (int i = 0; i < M; ++i) bins[deg[i]].push_back(i);

    std::vector<int> core(M, 0);
    std::vector<uint8_t> peeled(M, 0);
    std::vector<int> degeneracy_order;
    degeneracy_order.reserve(M);

    for (int d = 0; d <= max_deg; ++d) {
        while (!bins[d].empty()) {
            const int v = bins[d].back();
            bins[d].pop_back();
            if (peeled[v] || deg[v] != d) continue;
            peeled[v] = 1;
            core[v] = d;
            degeneracy_order.push_back(v);
            for (int nb : adj[v]) {
                if (!peeled[nb] && deg[nb] > d) {
                    --deg[nb];
                    bins[deg[nb]].push_back(nb);
                }
            }
        }
    }

    // 3. Extract greedy maximal cliques from highest k-core seeds, solve Kabsch + global consensus refit
    std::vector<uint8_t> claimed_obs(N_raw, 0);
    std::reverse(degeneracy_order.begin(), degeneracy_order.end());

    for (int seed : degeneracy_order) {
        if (static_cast<int>(results.size()) >= cfg.max_hypotheses) break;
        if (core[seed] < cfg.min_clique_size - 1) break;
        if (claimed_obs[order[seed]]) continue;

        // Build local clique greedily sorted by core number
        std::vector<int> cands;
        for (int nb : adj[seed]) {
            if (!claimed_obs[order[nb]] && core[nb] >= cfg.min_clique_size - 1) {
                cands.push_back(nb);
            }
        }
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            if (core[a] != core[b]) return core[a] > core[b];
            return corrs[order[a]].weight > corrs[order[b]].weight;
        });

        std::vector<int> clique = {seed};
        for (int u : cands) {
            bool compatible_all = true;
            for (int member : clique) {
                if (!std::binary_search(adj[member].begin(), adj[member].end(), u)) {
                    compatible_all = false;
                    break;
                }
            }
            if (compatible_all) clique.push_back(u);
        }

        if (static_cast<int>(clique.size()) < cfg.min_clique_size) continue;

        std::vector<int> global_clique_ids;
        global_clique_ids.reserve(clique.size());
        for (int loc : clique) global_clique_ids.push_back(order[loc]);

        cv::Matx33d R;
        cv::Vec3d t;
        if (!solveWeightedKabsch(corrs, global_clique_ids, R, t)) continue;

        // Consensus expansion over all N_raw correspondences + 1 IRLS refit
        std::vector<int> inliers;
        const double gate_sq = cfg.inlier_gate_m * cfg.inlier_gate_m;
        for (int k = 0; k < N_raw; ++k) {
            if (claimed_obs[k]) continue;
            const cv::Vec3d p(corrs[k].p_obs[0], corrs[k].p_obs[1], corrs[k].p_obs[2]);
            const cv::Vec3d q(corrs[k].q_cad[0], corrs[k].q_cad[1], corrs[k].q_cad[2]);
            const cv::Vec3d err = p - (R * q + t);
            if (err.dot(err) <= gate_sq) {
                inliers.push_back(k);
            }
        }
        if (static_cast<int>(inliers.size()) < cfg.min_clique_size) continue;

        double rmse = 0.0;
        if (!solveWeightedKabsch(corrs, inliers, R, t, &rmse)) continue;

        // Mark observed points within 1.5x gate as claimed so next hypothesis finds distinct instance!
        double score = 0.0;
        for (int idx : inliers) {
            claimed_obs[idx] = 1;
            score += corrs[idx].weight;
        }

        GraphPoseHypothesis hyp;
        hyp.valid = true;
        hyp.R = R;
        hyp.t = t;
        hyp.inlier_indices = std::move(inliers);
        hyp.rmse_m = rmse;
        hyp.score = score;
        results.push_back(std::move(hyp));
    }

    std::sort(results.begin(), results.end(),
              [](const GraphPoseHypothesis& a, const GraphPoseHypothesis& b) { return a.score > b.score; });
    return results;
}

GraphPoseHypothesis KissCompatibilityGraph::solveSingleBest(
    const std::vector<Correspondence3D>& corrs,
    const Config& cfg) {
    Config single_cfg = cfg;
    single_cfg.max_hypotheses = 3;
    auto hyps = solveMultiHypotheses(corrs, single_cfg);
    return hyps.empty() ? GraphPoseHypothesis{} : hyps.front();
}

} // namespace z2c
