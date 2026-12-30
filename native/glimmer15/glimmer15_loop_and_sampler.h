// SPDX-License-Identifier: MIT
// Muse-Glimmer-1.5-30B Exact Softcapped Stochastic/Penalty Sampler & Automatic N-Gram / ATEM to=self Loop Breaker.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glimmer15 {

struct GlimmerSamplingParams {
    float         temperature       = 0.0f;
    bool          temperature_set   = false;
    float         top_p             = 1.0f;
    bool          top_p_set         = false;
    std::int32_t  top_k             = 0;
    bool          top_k_set         = false;
    float         min_p             = 0.0f;
    float         repeat_penalty    = 1.0f;
    std::int32_t  repeat_last_n     = 256;
    float         frequency_penalty = 0.0f;
    float         presence_penalty  = 0.0f;
    std::uint32_t seed              = 0xFFFFFFFFu;
    bool          loop_breaker      = true;
    std::uint32_t thought_token_budget = 0u; // Stage 3B (Plan 12B): s1 soft budget-forcing (0 = unlimited)

    bool is_pure_greedy() const noexcept {
        return temperature <= 0.0f &&
               repeat_penalty == 1.0f &&
               frequency_penalty == 0.0f &&
               presence_penalty == 0.0f;
    }
};

enum class GlimmerLoopAction : std::uint8_t {
    None              = 0,
    EscapeBatch       = 1,
    ForceCloseThought = 2,
    HardStopEos       = 3,
};

struct GlimmerCandidate {
    std::int32_t id    = 0;
    float        logit = -std::numeric_limits<float>::infinity();
};

struct GlimmerTreeRejectResult {
    std::int32_t token_id           = 0;
    int          accepted_slot      = -1; // -1 = all proposals rejected (residual sampled), 0..2 = accepted prop_ids[slot]
    float        margin             = 0.0f;
    bool         all_grammar_masked = false;
};

class GlimmerSamplerAndLoopController {
public:
    static constexpr std::int32_t kGlimmerEomTokenId = 200007; // "<|eom|>"
    static constexpr std::int32_t kGlimmerEotTokenId = 200008; // "<|eot|>"

    // Exact Muse-Glimmer-1.5-30B post-lm_head scaling:
    // logit_scale = 1 / sqrt(26) = 0.1961161351f, final_logit_softcapping = 20.0f
    // f(x) = 20.0f * tanh((0.1961161351f / 20.0f) * x) = 20.0f * tanh(0.009805806757f * x)
    static inline float scale_and_softcap_logit(float raw_v) noexcept {
        return 20.0f * std::tanh(0.009805806757f * raw_v);
    }

    static inline float apply_penalties(
        float logit,
        std::uint32_t count,
        float repeat_penalty,
        float frequency_penalty,
        float presence_penalty) noexcept
    {
        if (count == 0u) return logit;
        if (repeat_penalty != 1.0f && repeat_penalty > 0.0f) {
            logit = (logit <= 0.0f) ? (logit * repeat_penalty) : (logit / repeat_penalty);
        }
        logit -= static_cast<float>(count) * frequency_penalty + ((count > 0u) ? presence_penalty : 0.0f);
        return logit;
    }

    void reset(const GlimmerSamplingParams & params, int n_vocab, std::uint64_t request_seq = 1u) {
        cfg_ = params;
        n_vocab_ = (n_vocab > 0) ? n_vocab : 0;
        const std::uint32_t eff_seed = (cfg_.seed != 0xFFFFFFFFu)
            ? cfg_.seed
            : static_cast<std::uint32_t>(0x9E3779B97F4A7C15ull ^ (request_seq * 0xBF58476D1CE4E5B9ull));
        rng_.seed(eff_seed);

        const std::int32_t win_req = (cfg_.repeat_last_n < 0) ? 4096 : cfg_.repeat_last_n;
        penalty_window_cap_ = static_cast<std::size_t>(
            std::clamp<std::int32_t>(cfg_.loop_breaker ? std::max<std::int32_t>(win_req, 256) : win_req, 0, 4096));

        tok_counts_.assign(static_cast<std::size_t>(n_vocab_), 0u);
        penalty_ring_.clear();
        active_ids_.clear();
        active_ids_.reserve(std::min<std::size_t>(penalty_window_cap_, 512u));

        gen_ids_.clear();
        gen_ids_.reserve(1024u);
        user_msg_ids_.clear();
        user_msg_ids_.reserve(512u);
        ngram10_locs_.clear();
        ngram10_locs_.reserve(1024u);
        prior_replies_.clear();
        prior_ngram8_locs_.clear();

        banned_next_ids_.clear();
        forced_tokens_.clear();
        channel_tail_.clear();

        in_self_thought_ = false;
        in_user_visible_msg_ = false;
        escape_steps_left_ = 0u;
        steps_since_trigger_ = 1000u;
        thought_tokens_emitted_ = 0u;
        thought_budget_triggered_ = false;
        thought_loop_triggers_ = 0u;
        content_loop_triggers_ = 0u;
        total_escapes_ = 0u;
        total_thought_closures_ = 0u;
        total_cross_turn_escapes_ = 0u;
    }

    // Seed up to 4 recent prose assistant replies (excluding code/tool blocks) and optional user-prompt tokens
    // so cross-turn verbatim parroting is caught in both `to=self` drafting and `to=user` opening/body tokens.
    void seed_prior_assistant_replies(
        const std::vector<std::vector<std::int32_t>> & replies,
        bool prior_rut_detected = false,
        const std::vector<std::int32_t> & latest_user_tokens = {},
        bool starts_in_user_msg = false)
    {
        if (starts_in_user_msg) {
            in_user_visible_msg_ = true;
        }
        prior_replies_.clear();
        prior_ngram8_locs_.clear();
        if (!cfg_.loop_breaker || replies.empty()) return;

        std::unordered_map<std::uint64_t, bool> user_quoted_h8;
        if (latest_user_tokens.size() >= 8u) {
            user_quoted_h8.reserve(latest_user_tokens.size());
            for (std::size_t i = 0u; i + 8u <= latest_user_tokens.size(); ++i) {
                user_quoted_h8[hash_span8(latest_user_tokens.data() + i)] = true;
            }
        }

        const std::size_t max_r = std::min<std::size_t>(replies.size(), 4u);
        prior_replies_.reserve(max_r);
        for (std::size_t r = 0u; r < max_r; ++r) {
            const auto & src = replies[r];
            if (src.size() < 4u) continue;
            const std::size_t keep = std::min<std::size_t>(src.size(), 384u);
            const std::uint16_t ridx = static_cast<std::uint16_t>(prior_replies_.size());
            prior_replies_.emplace_back(src.begin(), src.begin() + static_cast<std::ptrdiff_t>(keep));
            const auto & dst = prior_replies_.back();
            if (dst.size() >= 8u) {
                for (std::size_t off = 0u; off + 8u <= dst.size(); ++off) {
                    const std::uint64_t h8 = hash_span8(dst.data() + off);
                    if (!user_quoted_h8.empty() && user_quoted_h8.find(h8) != user_quoted_h8.end()) {
                        continue;
                    }
                    auto & vec = prior_ngram8_locs_[h8];
                    if (vec.size() < 16u) {
                        vec.emplace_back(ridx, static_cast<std::uint16_t>(off));
                    }
                }
            }
        }

        if (prior_rut_detected && !prior_replies_.empty()) {
            for (std::size_t r = 0u; r < std::min<std::size_t>(prior_replies_.size(), 2u); ++r) {
                seed_reply_into_penalty_window(prior_replies_[r], 2u);
            }
            escape_steps_left_ = std::max<std::uint32_t>(escape_steps_left_, 56u);
            ++total_escapes_;
            ++total_cross_turn_escapes_;
        }
    }

    bool is_sampling_or_escape_active() const noexcept {
        return !cfg_.is_pure_greedy() || escape_steps_left_ > 0u || !forced_tokens_.empty() || !banned_next_ids_.empty();
    }

    bool allow_speculative_drafting() const noexcept {
        return cfg_.is_pure_greedy() && escape_steps_left_ == 0u && forced_tokens_.empty() && banned_next_ids_.empty();
    }

    bool allow_stochastic_speculative_drafting() const noexcept {
        return escape_steps_left_ == 0u && forced_tokens_.empty() && banned_next_ids_.empty();
    }

    bool has_active_penalties() const noexcept {
        return (cfg_.repeat_penalty != 1.0f || cfg_.frequency_penalty != 0.0f ||
                cfg_.presence_penalty != 0.0f || escape_steps_left_ > 0u) &&
               !active_ids_.empty();
    }

    const std::vector<std::int32_t> & active_penalty_ids() const noexcept {
        return active_ids_;
    }

    bool in_self_thought() const noexcept { return in_self_thought_; }
    bool in_user_visible_msg() const noexcept { return in_user_visible_msg_; }
    std::uint32_t escape_steps_left() const noexcept { return escape_steps_left_; }
    std::uint32_t total_escapes() const noexcept { return total_escapes_; }
    std::uint32_t total_thought_closures() const noexcept { return total_thought_closures_; }
    std::uint32_t total_cross_turn_escapes() const noexcept { return total_cross_turn_escapes_; }

    bool has_forced_token() const noexcept { return !forced_tokens_.empty(); }

    std::int32_t peek_forced_token() const noexcept {
        return forced_tokens_.empty() ? -1 : forced_tokens_.front();
    }

    void pop_forced_token() noexcept {
        if (!forced_tokens_.empty()) forced_tokens_.pop_front();
    }

    void clear_forced_tokens() noexcept {
        forced_tokens_.clear();
    }

    const std::deque<std::int32_t> & forced_tokens() const noexcept {
        return forced_tokens_;
    }

    std::uint32_t thought_tokens_emitted() const noexcept {
        return thought_tokens_emitted_;
    }

    // GrammarFilterFn (optional): takes (GlimmerCandidate * data, std::size_t count) and sets invalid logits to -INFINITY.
    // Multi-round lossless speculative tree rejection (Leviathan et al. 2023 / EAGLE-2 / SpecHub):
    // Evaluates deterministic proposals `prop_ids[0..n_props-1]` sequentially against exact residual distributions p^(r),
    // guaranteeing Pr(output == x) == p(x) for every token x in {0 .. n_vocab - 1} with zero distribution distortion.
    GlimmerTreeRejectResult sample_tree_node_lossless(
        const float * lg,
        int n_vocab,
        const std::int32_t * prop_ids,
        std::size_t n_props,
        const std::function<void(GlimmerCandidate *, std::size_t)> & grammar_filter = nullptr)
    {
        GlimmerTreeRejectResult res{};
        if (!lg || n_vocab <= 0) return res;

        float eff_temp = cfg_.temperature;
        std::int32_t eff_top_k = cfg_.top_k;
        float eff_top_p = cfg_.top_p;
        float eff_min_p = cfg_.min_p;
        float eff_rep   = cfg_.repeat_penalty;
        float eff_freq  = cfg_.frequency_penalty;
        float eff_pres  = cfg_.presence_penalty;

        if (escape_steps_left_ > 0u) {
            eff_temp  = std::max(eff_temp, 0.85f);
            eff_top_k = (eff_top_k > 0) ? eff_top_k : 64;
            eff_top_p = (eff_top_p > 0.0f && eff_top_p < 1.0f) ? eff_top_p : 0.95f;
            eff_min_p = std::max(eff_min_p, 0.02f);
            eff_rep   = std::max(eff_rep, 1.22f);
            eff_freq  = std::max(eff_freq, 0.40f);
            eff_pres  = std::max(eff_pres, 0.35f);
        }

        auto is_banned = [&](std::int32_t id) noexcept -> bool {
            for (std::int32_t b : banned_next_ids_) {
                if (b == id) return true;
            }
            return false;
        };

        std::vector<GlimmerCandidate> cands;

        std::uint32_t hdr[4]{};
        if (n_vocab >= 1028) {
            std::memcpy(hdr, lg, sizeof(hdr));
        }
        const bool is_q4am = (n_vocab >= 1028 &&
                              hdr[0] == 0x5134414Du &&
                              hdr[1] == 0x34514D41u &&
                              hdr[2] == static_cast<std::uint32_t>(n_vocab) &&
                              hdr[3] == 0xA55AA55Au);
        const bool is_q4sk = (n_vocab >= 1572 &&
                              hdr[0] == 0x5134534Bu &&
                              hdr[1] == 0x4B533451u &&
                              hdr[2] == static_cast<std::uint32_t>(n_vocab) &&
                              hdr[3] >= 1u && hdr[3] <= 784u);
        if (is_q4sk) {
            const std::uint32_t count_k = hdr[3];
            cands.reserve(count_k);
            for (std::uint32_t i = 0u; i < count_k; ++i) {
                float rv = 0.0f;
                std::uint32_t id_u = 0xFFFFFFFFu;
                std::memcpy(&rv, lg + 4u + 2u * i, sizeof(float));
                std::memcpy(&id_u, lg + 4u + 2u * i + 1u, sizeof(std::uint32_t));
                const std::int32_t cid = static_cast<std::int32_t>(id_u);
                if (cid < 0 || cid >= n_vocab || is_banned(cid) || !std::isfinite(rv)) continue;
                const std::uint32_t cnt = (static_cast<std::size_t>(cid) < tok_counts_.size())
                    ? tok_counts_[static_cast<std::size_t>(cid)]
                    : 0u;
                const float sc = apply_penalties(scale_and_softcap_logit(rv), cnt, eff_rep, eff_freq, eff_pres);
                cands.push_back(GlimmerCandidate{ cid, sc });
            }
            if (grammar_filter && !cands.empty()) {
                std::sort(cands.begin(), cands.end(), [](const GlimmerCandidate & a, const GlimmerCandidate & b) {
                    return a.id < b.id;
                });
                grammar_filter(cands.data(), cands.size());
                cands.erase(
                    std::remove_if(cands.begin(), cands.end(), [](const GlimmerCandidate & c) {
                        return !std::isfinite(c.logit);
                    }),
                    cands.end());
                if (cands.empty()) {
                    // Signal caller to fetch full 202K logits row for GBNF fallback (preserve banned_next_ids_ for retry!)
                    res.all_grammar_masked = true;
                    return res;
                }
            }
        } else if (is_q4am) {
            cands.reserve(256u);
            for (unsigned wg = 0; wg < 256u; ++wg) {
                std::uint32_t pkt[4]{};
                std::memcpy(pkt, lg + 4u + wg * 4u, sizeof(pkt));
                const std::int32_t j1 = static_cast<std::int32_t>(pkt[2]);
                if (j1 < 0 || j1 >= n_vocab || is_banned(j1)) continue;
                float v1 = 0.0f;
                std::memcpy(&v1, &pkt[0], sizeof(float));
                if (!std::isfinite(v1)) continue;
                const std::uint32_t cnt = (static_cast<std::size_t>(j1) < tok_counts_.size())
                    ? tok_counts_[static_cast<std::size_t>(j1)]
                    : 0u;
                const float sc = apply_penalties(scale_and_softcap_logit(v1), cnt, eff_rep, eff_freq, eff_pres);
                cands.push_back(GlimmerCandidate{ j1, sc });
            }
        } else {
            const std::size_t cap_m = static_cast<std::size_t>(
                (eff_top_k > 0 && eff_top_k <= 512) ? std::max<std::int32_t>(eff_top_k, 128) : 512);
            const std::size_t k_unpen = std::min<std::size_t>(cap_m, static_cast<std::size_t>(n_vocab));

            // Step A: Fast O(V) unpenalized raw scan with 0 tanh calls in the inner loop
            std::vector<GlimmerCandidate> raw_top;
            raw_top.reserve(k_unpen);
            std::size_t min_idx = 0u;
            float min_raw = std::numeric_limits<float>::infinity();

            for (int vi = 0; vi < n_vocab; ++vi) {
                if (static_cast<std::size_t>(vi) < tok_counts_.size() &&
                    tok_counts_[static_cast<std::size_t>(vi)] > 0u) {
                    continue;
                }
                if (!banned_next_ids_.empty() && is_banned(vi)) {
                    continue;
                }
                const float rv = lg[vi];
                if (!std::isfinite(rv)) continue;
                if (raw_top.size() < k_unpen) {
                    raw_top.push_back(GlimmerCandidate{ vi, rv });
                    if (raw_top.size() == k_unpen) {
                        min_idx = 0u;
                        min_raw = raw_top[0].logit;
                        for (std::size_t j = 1u; j < k_unpen; ++j) {
                            if (raw_top[j].logit < min_raw) {
                                min_raw = raw_top[j].logit;
                                min_idx = j;
                            }
                        }
                    }
                } else if (rv > min_raw) {
                    raw_top[min_idx] = GlimmerCandidate{ vi, rv };
                    min_idx = 0u;
                    min_raw = raw_top[0].logit;
                    for (std::size_t j = 1u; j < k_unpen; ++j) {
                        if (raw_top[j].logit < min_raw) {
                            min_raw = raw_top[j].logit;
                            min_idx = j;
                        }
                    }
                }
            }

            // Step B: Softcap the M unpenalized winners + merge the <= 256 active penalized tokens
            cands.reserve(raw_top.size() + active_ids_.size());
            for (const auto & item : raw_top) {
                cands.push_back(GlimmerCandidate{ item.id, scale_and_softcap_logit(item.logit) });
            }
            for (std::int32_t pid : active_ids_) {
                if (pid < 0 || pid >= n_vocab || is_banned(pid)) continue;
                const float rv = lg[pid];
                if (!std::isfinite(rv)) continue;
                const std::uint32_t cnt = tok_counts_[static_cast<std::size_t>(pid)];
                const float sc = apply_penalties(scale_and_softcap_logit(rv), cnt, eff_rep, eff_freq, eff_pres);
                cands.push_back(GlimmerCandidate{ pid, sc });
            }

            if (grammar_filter && !cands.empty()) {
                std::sort(cands.begin(), cands.end(), [](const GlimmerCandidate & a, const GlimmerCandidate & b) {
                    return a.id < b.id;
                });
                grammar_filter(cands.data(), cands.size());
                cands.erase(
                    std::remove_if(cands.begin(), cands.end(), [](const GlimmerCandidate & c) {
                        return !std::isfinite(c.logit);
                    }),
                    cands.end());

                // Full-vocab grammar fallback if all top-M shortlist tokens were masked by GBNF
                if (cands.empty()) {
                    cands.reserve(static_cast<std::size_t>(n_vocab));
                    for (int vi = 0; vi < n_vocab; ++vi) {
                        if (!banned_next_ids_.empty() && is_banned(vi)) {
                            cands.push_back(GlimmerCandidate{ vi, -std::numeric_limits<float>::infinity() });
                            continue;
                        }
                        const std::uint32_t cnt = (static_cast<std::size_t>(vi) < tok_counts_.size())
                            ? tok_counts_[static_cast<std::size_t>(vi)]
                            : 0u;
                        const float sc = apply_penalties(
                            scale_and_softcap_logit(lg[vi]), cnt, eff_rep, eff_freq, eff_pres);
                        cands.push_back(GlimmerCandidate{ vi, sc });
                    }
                    grammar_filter(cands.data(), cands.size());
                    cands.erase(
                        std::remove_if(cands.begin(), cands.end(), [](const GlimmerCandidate & c) {
                            return !std::isfinite(c.logit);
                        }),
                        cands.end());
                    // Last-resort unban if banning left 0 grammar-valid continuations
                    if (cands.empty() && !banned_next_ids_.empty()) {
                        for (int vi = 0; vi < n_vocab; ++vi) {
                            cands.push_back(GlimmerCandidate{ vi, scale_and_softcap_logit(lg[vi]) });
                        }
                        grammar_filter(cands.data(), cands.size());
                        cands.erase(
                            std::remove_if(cands.begin(), cands.end(), [](const GlimmerCandidate & c) {
                                return !std::isfinite(c.logit);
                            }),
                            cands.end());
                    }
                }
            }
        }

        banned_next_ids_.clear();

        if (cands.empty()) {
            return res;
        }

        std::sort(cands.begin(), cands.end(), [](const GlimmerCandidate & a, const GlimmerCandidate & b) {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.id < b.id;
        });

        res.margin = (cands.size() >= 2u) ? (cands[0].logit - cands[1].logit) : 0.0f;

        if (eff_temp <= 0.0f || cands.size() == 1u) {
            res.token_id = cands[0].id;
            if (prop_ids) {
                for (std::size_t s = 0u; s < n_props; ++s) {
                    if (prop_ids[s] == res.token_id) {
                        res.accepted_slot = static_cast<int>(s);
                        break;
                    }
                }
            }
            return res;
        }

        if (eff_top_k > 0 && static_cast<std::size_t>(eff_top_k) < cands.size()) {
            cands.resize(static_cast<std::size_t>(eff_top_k));
        }

        const float max_l = cands[0].logit;
        const float inv_t = 1.0f / std::max(eff_temp, 1e-5f);
        std::vector<double> weights(cands.size(), 0.0);
        std::size_t kept = 0u;
        for (std::size_t i = 0u; i < cands.size(); ++i) {
            const double w = std::exp(static_cast<double>((cands[i].logit - max_l) * inv_t));
            if (i > 0u && eff_min_p > 0.0f && w < static_cast<double>(eff_min_p)) {
                break;
            }
            weights[kept] = w;
            cands[kept] = cands[i];
            ++kept;
        }
        cands.resize(kept);
        weights.resize(kept);

        double total_w = 0.0;
        for (double w : weights) total_w += w;

        if (eff_top_p > 0.0f && eff_top_p < 1.0f && cands.size() > 1u && total_w > 0.0) {
            const double target_w = total_w * static_cast<double>(eff_top_p);
            double acc = 0.0;
            std::size_t p_keep = 0u;
            for (std::size_t i = 0u; i < weights.size(); ++i) {
                acc += weights[i];
                ++p_keep;
                if (acc >= target_w) break;
            }
            cands.resize(p_keep);
            weights.resize(p_keep);
            total_w = acc;
        }

        if (cands.size() == 1u || !(total_w > 0.0)) {
            res.token_id = cands[0].id;
            if (prop_ids) {
                for (std::size_t s = 0u; s < n_props; ++s) {
                    if (prop_ids[s] == res.token_id) {
                        res.accepted_slot = static_cast<int>(s);
                        break;
                    }
                }
            }
            return res;
        }

        double rem_w = total_w;
        if (prop_ids && n_props > 0u) {
            for (std::size_t s = 0u; s < n_props; ++s) {
                const std::int32_t did = prop_ids[s];
                if (did < 0) continue;
                std::size_t hit_i = cands.size();
                for (std::size_t i = 0u; i < cands.size(); ++i) {
                    if (cands[i].id == did) {
                        hit_i = i;
                        break;
                    }
                }
                if (hit_i < cands.size() && weights[hit_i] > 0.0 && rem_w > 1e-18) {
                    const double alpha = std::min(1.0, weights[hit_i] / rem_w);
                    if (alpha >= 1.0 - 1e-12) {
                        res.token_id = did;
                        res.accepted_slot = static_cast<int>(s);
                        return res;
                    }
                    std::uniform_real_distribution<double> udist(0.0, 1.0);
                    if (udist(rng_) < alpha) {
                        res.token_id = did;
                        res.accepted_slot = static_cast<int>(s);
                        return res;
                    }
                    rem_w -= weights[hit_i];
                    weights[hit_i] = 0.0;
                }
            }
        }

        if (!(rem_w > 1e-18)) {
            for (std::size_t i = 0u; i < cands.size(); ++i) {
                if (weights[i] > 0.0) {
                    res.token_id = cands[i].id;
                    return res;
                }
            }
            res.token_id = cands[0].id;
            return res;
        }

        std::uniform_real_distribution<double> dist(0.0, rem_w);
        const double r = dist(rng_);
        double cum = 0.0;
        std::int32_t last_nz = cands[0].id;
        for (std::size_t i = 0u; i < weights.size(); ++i) {
            if (weights[i] <= 0.0) continue;
            last_nz = cands[i].id;
            cum += weights[i];
            if (r <= cum) {
                res.token_id = cands[i].id;
                return res;
            }
        }
        res.token_id = last_nz;
        return res;
    }

    std::int32_t sample_from_full_or_q4am(
        const float * lg,
        int n_vocab,
        const std::function<void(GlimmerCandidate *, std::size_t)> & grammar_filter = nullptr,
        float * out_margin = nullptr,
        bool * out_all_grammar_masked = nullptr)
    {
        const GlimmerTreeRejectResult r = sample_tree_node_lossless(lg, n_vocab, nullptr, 0u, grammar_filter);
        if (out_margin) *out_margin = r.margin;
        if (out_all_grammar_masked) *out_all_grammar_masked = r.all_grammar_masked;
        return r.token_id;
    }

    // Observe every emitted token, update ATEM to=self state & penalty ring, and detect repetition loops.
    GlimmerLoopAction on_token_emitted(
        std::int32_t tid,
        const std::string & piece,
        bool is_eog_token,
        bool has_gbnf_grammar,
        const std::function<std::vector<std::int32_t>(const std::string &)> & tokenize_special = nullptr)
    {
        gen_ids_.push_back(tid);
        record_penalty_token(tid);

        if (escape_steps_left_ > 0u) --escape_steps_left_;
        ++steps_since_trigger_;

        // Track ATEM `to=self` private reasoning and `to=user` / `to=commentary` visible body boundaries
        const bool was_in_self_thought = in_self_thought_;
        const bool was_in_user_msg = in_user_visible_msg_;
        if (tid == kGlimmerEomTokenId || tid == kGlimmerEotTokenId ||
            piece.find("<|eom|>") != std::string::npos ||
            piece.find("<|eot|>") != std::string::npos) {
            in_self_thought_ = false;
            in_user_visible_msg_ = false;
            channel_tail_.clear();
        } else {
            if (was_in_self_thought) {
                ++thought_tokens_emitted_;
            }
            if (was_in_user_msg) {
                user_msg_ids_.push_back(tid);
            }
            channel_tail_ += piece;
            if (channel_tail_.size() > 96u) {
                channel_tail_.erase(0u, channel_tail_.size() - 96u);
            }
            if (!in_self_thought_ && channel_tail_.find("to=self<|message|>") != std::string::npos) {
                in_self_thought_ = true;
                in_user_visible_msg_ = false;
                channel_tail_.clear();
            } else if (!in_self_thought_ && !in_user_visible_msg_ &&
                       (channel_tail_.find("to=user<|message|>") != std::string::npos ||
                        channel_tail_.find("to=commentary<|message|>") != std::string::npos)) {
                in_user_visible_msg_ = true;
                user_msg_ids_.clear();
                channel_tail_.clear();
            }
        }

        // Stage 3B (Plan 12B - s1 Soft Budget-Forcing):
        // When `thought_token_budget` is reached inside `to=self`, cleanly transition into
        // `<|eom|><|start|>assistant to=user<|message|>` WITHOUT setting `escape_steps_left_` perturbation,
        // preserving 100% lossless target distribution and 40+ tok/s speculative decoding on the user reply!
        if (!is_eog_token && in_self_thought_ && forced_tokens_.empty() &&
            !thought_budget_triggered_ && cfg_.thought_token_budget > 0u &&
            thought_tokens_emitted_ >= cfg_.thought_token_budget) {
            thought_budget_triggered_ = true;
            ++total_thought_closures_;
            forced_tokens_.push_back(kGlimmerEomTokenId);
            if (!has_gbnf_grammar && tokenize_special) {
                const auto hdr_toks = tokenize_special("<|start|>assistant to=user<|message|>");
                for (std::int32_t ht : hdr_toks) {
                    if (ht >= 0 && ht < n_vocab_) forced_tokens_.push_back(ht);
                }
            }
            return GlimmerLoopAction::ForceCloseThought;
        }

        if (!cfg_.loop_breaker || is_eog_token || !forced_tokens_.empty()) {
            return GlimmerLoopAction::None;
        }

        const std::size_t n = gen_ids_.size();

        // Cross-turn anti-parrot checks against recent prose assistant replies (can fire as early as token 4..8)
        if (!prior_replies_.empty() && steps_since_trigger_ >= 8u) {
            bool cross_parrot = false;
            std::size_t matched_reply_idx = 0u;
            std::vector<std::int32_t> cross_bans;

            // C1: Opening prefix clone at the start of `to=user` / `to=commentary`
            const std::size_t ulen = user_msg_ids_.size();
            if (in_user_visible_msg_ && ulen >= 4u && ulen <= 10u) {
                for (std::size_t r = 0u; r < prior_replies_.size(); ++r) {
                    const auto & pr = prior_replies_[r];
                    const std::size_t req_k = (r == 0u)
                        ? ((pr.size() >= 6u) ? 6u : std::max<std::size_t>(4u, pr.size()))
                        : ((pr.size() >= 8u) ? 8u : std::max<std::size_t>(5u, pr.size()));
                    if (ulen == req_k && pr.size() >= req_k &&
                        std::equal(user_msg_ids_.begin(), user_msg_ids_.end(), pr.begin())) {
                        cross_parrot = true;
                        matched_reply_idx = r;
                        if (req_k < pr.size()) {
                            cross_bans.push_back(pr[req_k]);
                        }
                        break;
                    }
                }
            }

            // C2: Verbatim 8-gram (`to=self` draft) or 10-gram (`to=user` prose) match against prior prose reply
            if (!cross_parrot && n >= 8u && !prior_ngram8_locs_.empty()) {
                const std::uint64_t h8 = hash_span8(gen_ids_.data() + (n - 8u));
                const auto it = prior_ngram8_locs_.find(h8);
                if (it != prior_ngram8_locs_.end()) {
                    for (const auto & loc : it->second) {
                        const auto & pr = prior_replies_[loc.first];
                        const std::size_t off = static_cast<std::size_t>(loc.second);
                        if (off + 8u > pr.size()) continue;
                        bool eq8 = true;
                        for (std::size_t j = 0u; j < 8u; ++j) {
                            if (pr[off + j] != gen_ids_[n - 8u + j]) { eq8 = false; break; }
                        }
                        if (!eq8) continue;
                        if (pr.size() > 64u) {
                            // Long multi-paragraph prior explanation: allow short <=15-token heading/topic
                            // references on follow-up turns so Suffix Automaton stays active, only escaping
                            // if >= 16 consecutive tokens are copied verbatim.
                            if (n < 16u || off < 8u) continue;
                            bool eq_pre8 = true;
                            for (std::size_t j = 1u; j <= 8u; ++j) {
                                if (pr[off - j] != gen_ids_[n - 8u - j]) { eq_pre8 = false; break; }
                            }
                            if (!eq_pre8) continue;
                        } else if (!in_self_thought_) {
                            if (n < 10u || off < 2u ||
                                pr[off - 1u] != gen_ids_[n - 9u] ||
                                pr[off - 2u] != gen_ids_[n - 10u]) {
                                continue;
                            }
                        }
                        cross_parrot = true;
                        matched_reply_idx = loc.first;
                        if (off + 8u < pr.size()) {
                            cross_bans.push_back(pr[off + 8u]);
                        }
                        break;
                    }
                }
            }

            if (cross_parrot) {
                if (n >= 10u) {
                    auto & l10 = ngram10_locs_[hash_span10(gen_ids_.data() + (n - 10u))];
                    if (l10.size() < 16u) l10.push_back(static_cast<std::uint32_t>(n - 10u));
                }
                seed_reply_into_penalty_window(prior_replies_[matched_reply_idx], 2u);
                steps_since_trigger_ = 0u;
                ++total_escapes_;
                ++total_cross_turn_escapes_;
                banned_next_ids_.clear();
                for (std::int32_t b : cross_bans) {
                    if (b >= 0 && b < n_vocab_ && b != kGlimmerEomTokenId && b != kGlimmerEotTokenId) {
                        if (std::find(banned_next_ids_.begin(), banned_next_ids_.end(), b) == banned_next_ids_.end()) {
                            banned_next_ids_.push_back(b);
                        }
                    }
                }
                escape_steps_left_ = std::max<std::uint32_t>(escape_steps_left_, 48u);
                return GlimmerLoopAction::EscapeBatch;
            }
        }
        if (n < 10u) return GlimmerLoopAction::None;

        const std::uint64_t h10 = hash_span10(gen_ids_.data() + (n - 10u));
        auto & locs = ngram10_locs_[h10];

        bool loop_detected = false;
        std::vector<std::int32_t> cand_bans;

        if (steps_since_trigger_ >= 10u) {
            // 1. Check immediate periodic tail cycles (L = 1 .. 64)
            const std::size_t max_period = std::min<std::size_t>(64u, n / 3u);
            if (n >= 14u) {
                bool same14 = true;
                for (std::size_t k = 1u; k < 14u; ++k) {
                    if (gen_ids_[n - 1u - k] != tid) { same14 = false; break; }
                }
                if (same14) {
                    loop_detected = true;
                    cand_bans.push_back(tid);
                }
            }
            for (std::size_t period = 2u; !loop_detected && period <= max_period; ++period) {
                const std::size_t reps_needed = (period <= 8u) ? 4u : 3u;
                if (n < period * reps_needed) continue;
                bool all_match = true;
                for (std::size_t r = 1u; r < reps_needed && all_match; ++r) {
                    for (std::size_t j = 0u; j < period; ++j) {
                        if (gen_ids_[n - period + j] != gen_ids_[n - (r + 1u) * period + j]) {
                            all_match = false;
                            break;
                        }
                    }
                }
                if (all_match) {
                    loop_detected = true;
                    cand_bans.push_back(gen_ids_[n - period]);
                }
            }

            // 2. Check non-adjacent phrase / draft-rewrite loops via exact 10-gram anchor + backward extension
            std::uint32_t exact10_priors = 0u;
            std::size_t max_match_len = 0u;
            for (std::uint32_t p_u32 : locs) {
                const std::size_t p = static_cast<std::size_t>(p_u32);
                if (p + 12u > n) continue; // non-overlapping
                bool eq10 = true;
                for (std::size_t j = 0u; j < 10u; ++j) {
                    if (gen_ids_[p + j] != gen_ids_[n - 10u + j]) { eq10 = false; break; }
                }
                if (!eq10) continue;
                ++exact10_priors;
                const std::size_t end_p = p + 10u;
                const std::size_t lim = std::min<std::size_t>({ 64u, end_p, n });
                std::size_t mlen = 10u;
                while (mlen < lim && gen_ids_[end_p - 1u - mlen] == gen_ids_[n - 1u - mlen]) {
                    ++mlen;
                }
                if (mlen > max_match_len) max_match_len = mlen;
                if (end_p < n) {
                    cand_bans.push_back(gen_ids_[end_p]);
                }
            }

            if (!loop_detected) {
                if (in_self_thought_) {
                    // Inside `to=self` private reasoning: repeating a 16+ token draft sentence a 2nd time
                    // or repeating any 10-token thought phrase 3 times signals a self-revision loop!
                    if (max_match_len >= 16u || exact10_priors >= 2u) {
                        loop_detected = true;
                    }
                } else {
                    // In user-visible prose / code / JSON: allow 2x boilerplate, trigger on 3rd 24-tok block or 4th 14-tok block
                    if ((max_match_len >= 24u && exact10_priors >= 2u) ||
                        (max_match_len >= 14u && exact10_priors >= 3u)) {
                        loop_detected = true;
                    }
                }
            }
        }

        if (locs.size() < 16u) {
            locs.push_back(static_cast<std::uint32_t>(n - 10u));
        }

        if (!loop_detected) {
            return GlimmerLoopAction::None;
        }

        steps_since_trigger_ = 0u;
        ++total_escapes_;
        banned_next_ids_.clear();
        for (std::int32_t b : cand_bans) {
            if (b >= 0 && b < n_vocab_ && b != kGlimmerEomTokenId && b != kGlimmerEotTokenId) {
                if (std::find(banned_next_ids_.begin(), banned_next_ids_.end(), b) == banned_next_ids_.end()) {
                    banned_next_ids_.push_back(b);
                }
            }
        }
        escape_steps_left_ = 36u;

        if (in_self_thought_) {
            ++thought_loop_triggers_;
            // If `to=self` loops a 2nd time (or loops past 768 tokens of thought), close `to=self` cleanly
            // with `<|eom|>` and transition straight into the final user-visible response!
            if (thought_loop_triggers_ >= 2u || n >= 768u) {
                ++total_thought_closures_;
                forced_tokens_.clear();
                forced_tokens_.push_back(kGlimmerEomTokenId);
                if (!has_gbnf_grammar && tokenize_special) {
                    const auto hdr_toks = tokenize_special("<|start|>assistant to=user<|message|>");
                    for (std::int32_t ht : hdr_toks) {
                        if (ht >= 0 && ht < n_vocab_) forced_tokens_.push_back(ht);
                    }
                }
                escape_steps_left_ = 48u;
                return GlimmerLoopAction::ForceCloseThought;
            }
            return GlimmerLoopAction::EscapeBatch;
        }

        ++content_loop_triggers_;
        if (content_loop_triggers_ >= 4u) {
            return GlimmerLoopAction::HardStopEos;
        }
        return GlimmerLoopAction::EscapeBatch;
    }

private:
    static std::uint64_t hash_span8(const std::int32_t * p) noexcept {
        std::uint64_t h = 0xCBF29CE484222325ull;
        for (std::size_t i = 0u; i < 8u; ++i) {
            std::uint64_t x = static_cast<std::uint32_t>(p[i]);
            x = (x ^ (x >> 16)) * 0x45D9F3Bull;
            h ^= x;
            h *= 0x100000001B3ull;
        }
        return h;
    }

    static std::uint64_t hash_span10(const std::int32_t * p) noexcept {
        std::uint64_t h = 0xCBF29CE484222325ull;
        for (std::size_t i = 0u; i < 10u; ++i) {
            std::uint64_t x = static_cast<std::uint32_t>(p[i]);
            x = (x ^ (x >> 16)) * 0x45D9F3Bull;
            h ^= x;
            h *= 0x100000001B3ull;
        }
        return h;
    }

    void seed_reply_into_penalty_window(const std::vector<std::int32_t> & toks, std::uint32_t weight) {
        for (std::uint32_t w = 0u; w < weight; ++w) {
            for (std::int32_t t : toks) {
                if (t >= 0 && t < n_vocab_ && t != kGlimmerEomTokenId && t != kGlimmerEotTokenId) {
                    record_penalty_token(t);
                }
            }
        }
    }

    void record_penalty_token(std::int32_t tid) {
        if (penalty_window_cap_ == 0u || tid < 0 || tid >= n_vocab_) return;
        if (penalty_ring_.size() >= penalty_window_cap_) {
            const std::int32_t old_id = penalty_ring_.front();
            penalty_ring_.pop_front();
            if (old_id >= 0 && static_cast<std::size_t>(old_id) < tok_counts_.size()) {
                auto & c = tok_counts_[static_cast<std::size_t>(old_id)];
                if (c > 0u) {
                    --c;
                    if (c == 0u) {
                        auto it = std::find(active_ids_.begin(), active_ids_.end(), old_id);
                        if (it != active_ids_.end()) {
                            *it = active_ids_.back();
                            active_ids_.pop_back();
                        }
                    }
                }
            }
        }
        penalty_ring_.push_back(tid);
        auto & cn = tok_counts_[static_cast<std::size_t>(tid)];
        if (cn == 0u) {
            active_ids_.push_back(tid);
        }
        if (cn < 65535u) ++cn;
    }

    GlimmerSamplingParams cfg_{};
    int                   n_vocab_ = 0;
    std::mt19937          rng_{};
    std::size_t           penalty_window_cap_ = 256u;

    std::vector<std::uint16_t> tok_counts_;
    std::deque<std::int32_t>   penalty_ring_;
    std::vector<std::int32_t>  active_ids_;

    std::vector<std::int32_t> gen_ids_;
    std::vector<std::int32_t> user_msg_ids_;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> ngram10_locs_;
    std::vector<std::vector<std::int32_t>> prior_replies_;
    std::unordered_map<std::uint64_t, std::vector<std::pair<std::uint16_t, std::uint16_t>>> prior_ngram8_locs_;

    std::vector<std::int32_t> banned_next_ids_;
    std::deque<std::int32_t>  forced_tokens_;
    std::string               channel_tail_;

    bool          in_self_thought_          = false;
    bool          in_user_visible_msg_      = false;
    std::uint32_t escape_steps_left_        = 0u;
    std::uint32_t steps_since_trigger_      = 1000u;
    std::uint32_t thought_tokens_emitted_   = 0u;
    bool          thought_budget_triggered_ = false;
    std::uint32_t thought_loop_triggers_    = 0u;
    std::uint32_t content_loop_triggers_    = 0u;
    std::uint32_t total_escapes_            = 0u;
    std::uint32_t total_thought_closures_   = 0u;
    std::uint32_t total_cross_turn_escapes_ = 0u;
};

} // namespace glimmer15
