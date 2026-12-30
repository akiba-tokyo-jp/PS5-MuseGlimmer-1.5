// SPDX-License-Identifier: MIT
#pragma once

#if !defined(GLIMMER15_NATIVE_TITLE)
#include "chat_prompt.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#endif
#include "httplib.h"
#include "nlohmann/json.hpp"
#include "session.h"
#if __has_include("../glimmer15/glimmer15_atem_protocol.h")
#include "../glimmer15/glimmer15_atem_protocol.h"
#define QWEN_HAS_GLIMMER15_ATEM 1
#elif __has_include("glimmer15_atem_protocol.h")
#include "glimmer15_atem_protocol.h"
#define QWEN_HAS_GLIMMER15_ATEM 1
#else
#define QWEN_HAS_GLIMMER15_ATEM 0
#endif

#if __has_include("../glimmer15/glimmer15_loop_and_sampler.h")
#include "../glimmer15/glimmer15_loop_and_sampler.h"
#elif __has_include("glimmer15_loop_and_sampler.h")
#include "glimmer15_loop_and_sampler.h"
#elif __has_include("glimmer15/glimmer15_loop_and_sampler.h")
#include "glimmer15/glimmer15_loop_and_sampler.h"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

extern "C" bool qwen_native_faulted();

namespace qwen_api {

using Json = nlohmann::json;

inline int current_process_id() noexcept {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

inline std::string safe_json_dump(const Json & value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

// Return the longest prefix ending on a complete UTF-8 codepoint boundary so
// streamed SSE deltas never split a multi-byte sequence across JSON chunks.
inline std::size_t valid_utf8_prefix_len(const std::string & text) noexcept {
    const std::size_t n = text.size();
    if (n == 0) return 0;
    const std::size_t scan_from = n > 3 ? (n - 3) : 0;
    for (std::size_t idx = n; idx > scan_from; --idx) {
        const unsigned char b = static_cast<unsigned char>(text[idx - 1]);
        if ((b & 0xC0u) == 0x80u) continue;
        const std::size_t k = idx - 1;
        const std::size_t rem = n - k;
        std::size_t expected = 1;
        if ((b & 0x80u) == 0x00u) expected = 1;
        else if ((b & 0xE0u) == 0xC0u) expected = 2;
        else if ((b & 0xF0u) == 0xE0u) expected = 3;
        else if ((b & 0xF8u) == 0xF0u) expected = 4;
        else return n;
        return rem < expected ? k : n;
    }
    return n;
}

struct ApiRequest {
    std::string id;
    bool is_chat = true;
    std::string model;
    std::string rendered_prompt;
    std::string rendered_prefix;
    std::string rendered_system_prefix;
    std::string gbnf_grammar;
    std::string lazy_tool_gbnf_grammar;
    Json tools = Json::array();
    bool uses_atem_protocol = false;
    bool atem_direct_user_prefill = false;
    std::uint64_t seq_num = 0;
    std::uint32_t max_tokens = 128;
    bool stream = false;
    bool include_usage = false;
    std::vector<std::string> stop;
    std::int64_t created = 0;
    std::uint8_t ps5_spec_mode = 2; // 0 = off (Mode A), 1 = suffix_only (Mode B), 2 = suffix_plus_eagle/dflash2 (Mode C)
    std::uint32_t ps5_dflash2_block_tokens = 0u; // 0 = server default, 2..16 = per-request DFlash-2 block width override
    std::uint32_t ps5_dflash2_max_verify = 0u;   // 0 = B-1, 1..15 = cap LM-head & 52L verify drafts while keeping B_draft wide
    float ps5_dflash2_p_min = -1.0f; // < 0 = server default, [0.0, 0.95] = per-request DFlash-2 confidence cutoff override
    bool ps5_reset_session = false;
    bool ps5_return_token_trace = false;
    bool ps5_strict_determinism = false;
    std::uint32_t ps5_test_pos_base = 0u;
    glimmer15::GlimmerSamplingParams sampling{};
    std::vector<std::string> prior_assistant_replies;
    std::string latest_user_content;
    bool prior_rut_detected = false;
    std::uint32_t stripped_reasoning_turns = 0u;
    std::uint32_t collapsed_duplicate_turns = 0u;
};

struct Ps5TokenTraceEntry {
    std::int32_t id = 0;
    float margin = 0.0f;
    std::uint8_t batch_cols = 0;
    std::uint8_t src = 0;
};

struct ApiJob {
    ApiRequest req;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> disconnected{false};
    bool done = false;
    bool ok = false;
    int http_status = 200;
    std::string error_message;
    std::string error_type = "server_error";
    std::string error_code;
    std::string output_text;
    std::string finish_reason = "stop";
    qwen_app::Metrics metrics;
    std::deque<std::string> sse_chunks;
    std::vector<Ps5TokenTraceEntry> ps5_token_trace;
};

using ExecuteFn = std::function<void(
    const std::shared_ptr<ApiJob> & job,
    const std::function<void(const std::string &)> & on_piece)>;

using PopNextJobFn = std::function<std::shared_ptr<ApiJob>()>;
using FinishJobFn  = std::function<void(const std::shared_ptr<ApiJob> &)>;
using BeginCtrlFn  = std::function<std::function<void(const std::string &)>(const std::shared_ptr<ApiJob> &)>;
struct ContinuousJoinContext {
    std::atomic<bool> * pending_ready = nullptr;
    PopNextJobFn        pop_next_job;
    BeginCtrlFn         begin_job_ctrl;
    FinishJobFn         finish_job_ctrl;
};
inline ContinuousJoinContext *& active_join_context_slot() noexcept {
    static thread_local ContinuousJoinContext * s_ctx = nullptr;
    return s_ctx;
}
inline ContinuousJoinContext * active_join_context() noexcept {
    return active_join_context_slot();
}
using ExecutePairFn = std::function<bool(
    const std::shared_ptr<ApiJob> & job0,
    const std::function<void(const std::string &)> & on_piece0,
    const std::shared_ptr<ApiJob> & job1,
    const std::function<void(const std::string &)> & on_piece1)>;
using ExecutePairContinuousFn = std::function<bool(
    const std::shared_ptr<ApiJob> & job0,
    const std::function<void(const std::string &)> & on_piece0,
    const std::shared_ptr<ApiJob> & job1,
    const std::function<void(const std::string &)> & on_piece1,
    const PopNextJobFn & pop_next_job,
    const BeginCtrlFn & begin_job_ctrl,
    const FinishJobFn & finish_job_ctrl)>;

inline void add_cors(httplib::Response & res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    res.set_header("Cache-Control", "no-store");
}

inline void send_openai_error(httplib::Response & res, int status, const std::string & message,
                              const std::string & type = "invalid_request_error",
                              const std::string & code = "") {
    add_cors(res);
    res.status = status;
    Json err = {{"message", message}, {"type", type}, {"param", nullptr},
                {"code", code.empty() ? Json(nullptr) : Json(code)}};
    res.set_content(safe_json_dump(Json({{"error", err}})), "application/json; charset=utf-8");
}

inline void serve_static_web_asset(httplib::Response & res, const char * asset_name, const char * content_type) {
    static constexpr const char * kWebRoots[] = {
        "/app0/glimmer15-runtime/web/",
        "/app0/qwen4-runtime/web/",
        "/app0/qwen-runtime/web/"
    };
    constexpr std::size_t kMaxAssetBytes = 256u << 10;
    for (const char * root : kWebRoots) {
        std::ifstream f(std::string(root) + asset_name, std::ios::binary);
        if (!f) continue;
        std::string body(kMaxAssetBytes + 1u, '\0');
        f.read(&body[0], static_cast<std::streamsize>(body.size()));
        const auto got = static_cast<std::size_t>(f.gcount());
        if (got > kMaxAssetBytes) {
            send_openai_error(res, 500, "Web UI asset exceeds bounded limit", "server_error", "asset_too_large");
            return;
        }
        body.resize(got);
        add_cors(res);
        res.status = 200;
        res.set_content(body, content_type);
        return;
    }
    send_openai_error(res, 404, std::string("Web UI asset not found: ") + asset_name, "not_found_error", "not_found");
}

inline Json normalize_messages(const Json & raw) {
    if (!raw.is_array() || raw.empty()) {
        throw std::invalid_argument("messages must be a non-empty array");
    }
    Json out = Json::array();
    for (const auto & item : raw) {
        if (!item.is_object() || !item.contains("role") || !item["role"].is_string()) {
            throw std::invalid_argument("Each message must have a string role");
        }
        std::string role = item["role"].get<std::string>();
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("Unsupported message role: " + role);
        }
        std::string content;
        std::string reasoning_from_parts;
        if (item.contains("content")) {
            const auto & c = item["content"];
            if (c.is_string()) {
                content = c.get<std::string>();
            } else if (c.is_null()) {
                content = "";
            } else if (c.is_array()) {
                for (const auto & part : c) {
                    if (!part.is_object()) continue;
                    const std::string ptype = part.value("type", "");
                    if ((ptype == "text" || ptype == "input_text" || ptype == "output_text") &&
                        part.contains("text") && part["text"].is_string()) {
                        if (!content.empty()) content += "\n";
                        content += part["text"].get<std::string>();
                    } else if (ptype == "reasoning" && part.contains("text") && part["text"].is_string()) {
                        if (!reasoning_from_parts.empty()) reasoning_from_parts += "\n";
                        reasoning_from_parts += part["text"].get<std::string>();
                    }
                }
            } else {
                throw std::invalid_argument("Message content must be a string, null, or array of parts");
            }
        }
        Json msg_obj = {{"role", role}, {"content", content}};
        if (role == "tool") {
            if (item.contains("tool_call_id") && item["tool_call_id"].is_string()) {
                msg_obj["tool_call_id"] = item["tool_call_id"];
            }
            if (item.contains("name") && item["name"].is_string()) {
                msg_obj["name"] = item["name"];
            }
        } else if (role == "assistant") {
            if (item.contains("reasoning_content") && item["reasoning_content"].is_string()) {
                msg_obj["reasoning_content"] = item["reasoning_content"];
            } else if (item.contains("reasoning") && item["reasoning"].is_string()) {
                msg_obj["reasoning_content"] = item["reasoning"];
            } else if (!reasoning_from_parts.empty()) {
                msg_obj["reasoning_content"] = reasoning_from_parts;
            }
            if (item.contains("recipient") && item["recipient"].is_string()) {
                msg_obj["recipient"] = item["recipient"];
            }
            if (item.contains("tool_calls") && item["tool_calls"].is_array()) {
                Json norm_tcs = Json::array();
                for (auto tc : item["tool_calls"]) {
                    if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
                        auto & fn = tc["function"];
                        if (fn.contains("arguments") && fn["arguments"].is_string()) {
                            try {
                                auto parsed_args = Json::parse(fn["arguments"].get<std::string>());
                                if (parsed_args.is_object()) fn["arguments"] = std::move(parsed_args);
                            } catch (...) {}
                        }
                    }
                    norm_tcs.push_back(std::move(tc));
                }
                msg_obj["tool_calls"] = std::move(norm_tcs);
            }
        }
        out.push_back(std::move(msg_obj));
    }
    return out;
}

struct PreparedAtemHistory {
    Json messages = Json::array();
    std::vector<std::string> prior_assistant_replies;
    std::string latest_user_content;
    bool prior_rut_detected = false;
    std::uint32_t stripped_reasoning_turns = 0u;
    std::uint32_t collapsed_duplicate_turns = 0u;
};

inline std::string trim_ascii_ws(std::string_view sv) {
    std::size_t a = 0u;
    std::size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1u]))) --b;
    return std::string(sv.substr(a, b - a));
}

inline bool is_prose_anti_parrot_candidate(std::string_view trimmed_body, std::size_t min_bytes = 12u) noexcept {
    if (trimmed_body.size() < min_bytes) return false;
    if (trimmed_body.find("```") != std::string_view::npos) return false;
    if (trimmed_body.find("<atem:function_calls>") != std::string_view::npos) return false;
    return true;
}

// Prunes stale `reasoning_content` and interrupted thought-only stubs prior to the latest user turn
// (preserving active multi-step tool-calling chains after `last_user_idx` and compact `<= 512 B` tool-dispatch
// thoughts before large tool outputs), collapses verbatim multi-turn assistant parrot ruts strictly
// left-to-right (prefix-monotonic across future turns so Live GPU KV Continuation stays 100% intact),
// and extracts recent prose assistant replies for cross-turn anti-parrot loop breaking.
inline PreparedAtemHistory prepare_atem_conversation_history(
    const Json & norm_msgs,
    bool strip_prior_reasoning = true,
    bool collapse_duplicate_ruts = true)
{
    PreparedAtemHistory out;
    if (!norm_msgs.is_array() || norm_msgs.empty()) {
        out.messages = norm_msgs;
        return out;
    }

    std::size_t last_user_idx = 0u;
    bool found_user = false;
    for (std::size_t i = 0u; i < norm_msgs.size(); ++i) {
        if (norm_msgs[i].is_object() && norm_msgs[i].value("role", "") == "user") {
            last_user_idx = i;
            found_user = true;
            out.latest_user_content = norm_msgs[i].value("content", "");
        }
    }
    if (!found_user) {
        out.messages = norm_msgs;
        return out;
    }

    std::unordered_map<std::string, std::size_t> last_seen_prose_idx;
    std::size_t last_collapsed_idx = 0u;
    bool any_collapsed = false;

    for (std::size_t i = 0u; i < norm_msgs.size(); ++i) {
        Json m = norm_msgs[i];
        const std::string role = m.is_object() ? m.value("role", "") : "";
        if (i < last_user_idx && role == "assistant") {
            const bool has_tcs = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
            const std::string tr_body = trim_ascii_ws(m.value("content", ""));

            if (strip_prior_reasoning) {
                const std::string rc = m.value("reasoning_content", "");
                // Strip 100% of completed non-tool `to=self` thoughts and any bloated (>512B) tool thought,
                // while keeping compact tool-dispatch thoughts so 8K-20K tool outputs stay Live-KV contiguous.
                if (!has_tcs || rc.size() > 512u) {
                    if (!rc.empty()) ++out.stripped_reasoning_turns;
                    m.erase("reasoning_content");
                    m.erase("reasoning");
                }
                // Drop interrupted thought-only turns that produced neither answer text nor tool calls
                if (!has_tcs && tr_body.empty() && !m.contains("reasoning_content")) {
                    continue;
                }
            }

            if (collapse_duplicate_ruts && !has_tcs && is_prose_anti_parrot_candidate(tr_body, 20u)) {
                auto sit = last_seen_prose_idx.find(tr_body);
                if (sit != last_seen_prose_idx.end() && (i - sit->second) <= 16u) {
                    sit->second = i;
                    ++out.collapsed_duplicate_turns;
                    last_collapsed_idx = i;
                    any_collapsed = true;
                    if (!out.messages.empty() && out.messages.back().is_object() &&
                        out.messages.back().value("role", "") == "user") {
                        out.messages.erase(out.messages.end() - 1);
                    }
                    continue;
                }
                last_seen_prose_idx[tr_body] = i;
            }
        }

        // Deduplicate consecutive identical user prompts left behind by an interrupted mid-thought Stop
        if (role == "user" && !out.messages.empty() && out.messages.back().is_object() &&
            out.messages.back().value("role", "") == "user" &&
            out.messages.back().value("content", "") == m.value("content", "")) {
            out.messages.erase(out.messages.end() - 1);
        }
        out.messages.push_back(std::move(m));
    }

    if (any_collapsed && (last_user_idx - last_collapsed_idx) <= 12u) {
        out.prior_rut_detected = true;
    }

    // Collect up to 4 unique recent prose assistant replies (most recent first) for token-level anti-parrot
    for (std::size_t idx = norm_msgs.size(); idx > 0u && out.prior_assistant_replies.size() < 4u; --idx) {
        const auto & m = norm_msgs[idx - 1u];
        if (!m.is_object() || m.value("role", "") != "assistant") continue;
        const bool has_tcs = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
        if (has_tcs) continue;
        const std::string tr = trim_ascii_ws(m.value("content", ""));
        if (!is_prose_anti_parrot_candidate(tr, 12u)) continue;
        if (std::find(out.prior_assistant_replies.begin(), out.prior_assistant_replies.end(), tr) ==
            out.prior_assistant_replies.end()) {
            out.prior_assistant_replies.push_back(tr);
        }
    }

    return out;
}

inline std::vector<std::string> parse_stop(const Json & body) {
    std::vector<std::string> stops;
    if (!body.contains("stop") || body["stop"].is_null()) return stops;
    const auto & s = body["stop"];
    if (s.is_string()) {
        const auto v = s.get<std::string>();
        if (!v.empty()) stops.push_back(v);
    } else if (s.is_array()) {
        for (const auto & it : s) {
            if (!it.is_string()) {
                throw std::invalid_argument("stop array elements must be strings");
            }
            const auto v = it.get<std::string>();
            if (!v.empty()) stops.push_back(v);
            if (stops.size() >= 8) break;
        }
    } else {
        throw std::invalid_argument("stop must be a string, array of strings, or null");
    }
    return stops;
}

inline std::uint32_t parse_max_tokens_field(const Json & body, const char * key, std::uint32_t cap) {
    const auto & val = body.at(key);
    if (val.is_boolean() || !val.is_number_integer()) {
        throw std::invalid_argument(std::string(key) + " must be an integer");
    }
    if (val.is_number_unsigned()) {
        const auto u = val.get<std::uint64_t>();
        if (u < 1u) return 1u;
        return u > cap ? cap : static_cast<std::uint32_t>(u);
    }
    const auto s = val.get<std::int64_t>();
    if (s < 1) return 1u;
    return s > static_cast<std::int64_t>(cap) ? cap : static_cast<std::uint32_t>(s);
}

inline std::string make_sse_chunk(const ApiRequest & req, const Json & delta, const Json & finish_reason,
                                  const Json * usage = nullptr) {
    Json chunk = {
        {"id", req.id},
        {"object", req.is_chat ? "chat.completion.chunk" : "text_completion"},
        {"created", req.created},
        {"model", req.model},
    };
    if (delta.is_null() && finish_reason.is_null() && usage != nullptr) {
        chunk["choices"] = Json::array();
    } else if (req.is_chat) {
        chunk["choices"] = Json::array({{
            {"index", 0},
            {"delta", delta},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason}
        }});
    } else {
        std::string text = delta.is_object() ? delta.value("content", "") : "";
        chunk["choices"] = Json::array({{
            {"index", 0},
            {"text", text},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason}
        }});
    }
    if (usage != nullptr) chunk["usage"] = *usage;
    return "data: " + safe_json_dump(chunk) + "\n\n";
}

inline Json make_usage(const qwen_app::Metrics & m) {
    return {
        {"prompt_tokens", m.prompt_tokens},
        {"completion_tokens", m.generated_tokens},
        {"total_tokens", m.prompt_tokens + m.generated_tokens}
    };
}

inline Json make_timings(const qwen_app::Metrics & m) {
    return {
        {"tokenize_ms", m.tokenize_ms},
        {"prefill_ms", m.prefill_ms},
        {"ttft_ms", m.ttft_ms ? Json(*m.ttft_ms) : Json(nullptr)},
        {"decode_ms", m.decode_ms},
        {"decode_tokens_per_second", m.decode_tokens_per_second ? Json(*m.decode_tokens_per_second) : Json(nullptr)},
        {"total_ms", m.total_ms}
    };
}

inline void serve_openai_api(
    const std::string & bind_address,
    int port,
    const std::string & model_id,
    const std::string & chat_template,
    std::uint32_t n_ctx,
    const ExecuteFn & execute,
    const std::function<void(const Json &)> & on_ready,
    const std::function<void(const char *)> & on_stage,
    const std::function<Json()> & status_extra,
    const std::function<bool()> & is_faulted = {},
    std::atomic<bool> * stop_requested = nullptr,
    const std::function<void()> & on_idle = {},
    const std::string & default_reasoning_effort = "",
    const ExecutePairFn & execute_pair = {},
    const ExecutePairContinuousFn & execute_pair_continuous = {}) {

    const auto check_faulted = [&]() -> bool {
        return is_faulted ? is_faulted() : false;
    };

#if !defined(GLIMMER15_NATIVE_TITLE)
    jinja::lexer lexer;
    const auto chat_program = jinja::parse_from_tokens(lexer.tokenize(chat_template));
#else
    (void)chat_template;
#endif

    httplib::Server server;
    server.new_task_queue = [] { return new httplib::ThreadPool(4, 4, 16); };
    server.set_payload_max_length(8u << 20);
    server.set_read_timeout(120);
    server.set_write_timeout(900);

    std::mutex q_mutex;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<ApiJob>> queue;
    std::atomic<bool> pending_join_ready{false};
    auto is_pair_eligible_req = [](const ApiRequest & r) noexcept -> bool {
        return !r.ps5_reset_session &&
               !r.ps5_strict_determinism &&
               !r.ps5_return_token_trace &&
               (r.ps5_test_pos_base == 0u) &&
               r.gbnf_grammar.empty() &&
               r.lazy_tool_gbnf_grammar.empty() &&
               !r.prior_rut_detected;
    };
    std::shared_ptr<ApiJob> active_job;
    std::chrono::steady_clock::time_point active_started_steady{};
    Json last_request_snapshot = Json::object();
    bool shutting_down = false;
    std::atomic<std::uint64_t> req_seq{0};
    std::atomic<std::uint64_t> completed_requests{0};
    std::atomic<std::uint64_t> failed_requests{0};
    const auto started_steady = std::chrono::steady_clock::now();
    const std::int64_t model_created = static_cast<std::int64_t>(std::time(nullptr));

    auto make_model_obj = [&]() -> Json {
        return {
            {"id", model_id},
            {"object", "model"},
            {"created", model_created},
            {"owned_by", "ps5-qwen"},
            {"max_model_len", n_ctx}
        };
    };

    server.Options(".*", [](const auto &, httplib::Response & res) {
        add_cors(res);
        res.status = 204;
    });

    server.Get("/", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "index.html", "text/html; charset=utf-8");
    });
    server.Get("/index.html", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "index.html", "text/html; charset=utf-8");
    });
    server.Get("/app.js", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "app.js", "application/javascript; charset=utf-8");
    });
    server.Get("/style.css", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "style.css", "text/css; charset=utf-8");
    });

    server.Get("/health", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        bool busy = false;
        std::size_t queued = 0;
        {
            std::lock_guard<std::mutex> lk(q_mutex);
            busy = bool(active_job);
            queued = queue.size();
        }
        const bool faulted = check_faulted();
        const auto uptime_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started_steady).count();
        Json payload = {
            {"status", faulted ? "error" : "ok"},
            {"ready", !faulted},
            {"model", model_id},
            {"n_ctx", n_ctx},
            {"busy", busy},
            {"queued", queued},
            {"requests_completed", completed_requests.load()},
            {"requests_failed", failed_requests.load()},
            {"uptime_s", uptime_s},
            {"pid", current_process_id()}
        };
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    });

    server.Get("/api/status", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        bool busy = false;
        std::size_t queued = 0;
        Json req_snap = Json::object();
        {
            std::lock_guard<std::mutex> lk(q_mutex);
            busy = bool(active_job);
            queued = queue.size();
            req_snap = last_request_snapshot;
            if (busy) {
                req_snap["elapsed_ms"] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - active_started_steady).count();
            }
        }
        const bool faulted = check_faulted();
        const auto epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        Json payload = {
            {"status", faulted ? "failed" : (busy ? "generating" : "idle")},
            {"ready", !faulted},
            {"busy", busy},
            {"queued", queued},
            {"model", model_id},
            {"n_ctx", n_ctx},
            {"server_epoch_ms", epoch_ms},
            {"requests_completed", completed_requests.load()},
            {"requests_failed", failed_requests.load()},
            {"pid", current_process_id()},
            {"request", std::move(req_snap)}
        };
        if (status_extra) {
            try { payload["runtime"] = status_extra(); } catch (...) {}
        }
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    });

    server.Get("/v1/models", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        Json payload = {{"object", "list"}, {"data", Json::array({make_model_obj()})}};
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    });

    server.Get(R"(/v1/models/(.+))", [&](const httplib::Request & req, httplib::Response & res) {
        if (req.matches.size() <= 1 || req.matches[1].str() != model_id) {
            send_openai_error(res, 404, "The model does not exist", "not_found_error", "model_not_found");
            return;
        }
        add_cors(res);
        res.set_content(safe_json_dump(make_model_obj()), "application/json; charset=utf-8");
    });

    server.Post("/api/cancel", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        bool hit = false;
        {
            std::lock_guard<std::mutex> lk(q_mutex);
            if (active_job) { active_job->cancelled.store(true); hit = true; }
        }
        res.set_content(safe_json_dump(Json({{"cancelled", hit}})), "application/json; charset=utf-8");
    });

    auto handle_generation = [&](const httplib::Request & http_req, httplib::Response & res, bool is_chat) {
        if (check_faulted()) {
            send_openai_error(res, 503, "Inference engine is faulted", "server_error", "engine_faulted");
            return;
        }
        Json body;
        try {
            body = Json::parse(http_req.body);
        } catch (const std::exception & e) {
            send_openai_error(res, 400, std::string("Invalid JSON body: ") + e.what());
            return;
        }
        if (!body.is_object()) {
            send_openai_error(res, 400, "Request body must be a JSON object");
            return;
        }

        auto job = std::make_shared<ApiJob>();
        const auto seq = ++req_seq;
        job->req.seq_num = seq;
        job->req.is_chat = is_chat;
        job->req.id = (is_chat ? "chatcmpl-ps5-" : "cmpl-ps5-") + std::to_string(seq);
        job->req.created = static_cast<std::int64_t>(std::time(nullptr));

        try {
            if (body.contains("model") && !body["model"].is_null()) {
                if (!body["model"].is_string()) {
                    throw std::invalid_argument("model must be a string");
                }
                job->req.model = body["model"].get<std::string>();
            }
            if (job->req.model.empty()) job->req.model = model_id;

            if (body.contains("stream") && !body["stream"].is_null()) {
                if (!body["stream"].is_boolean()) {
                    throw std::invalid_argument("stream must be a boolean");
                }
                job->req.stream = body["stream"].get<bool>();
            }
            if (body.contains("stream_options") && !body["stream_options"].is_null()) {
                if (!body["stream_options"].is_object()) {
                    throw std::invalid_argument("stream_options must be an object");
                }
                const auto & so = body["stream_options"];
                if (so.contains("include_usage") && !so["include_usage"].is_null()) {
                    if (!so["include_usage"].is_boolean()) {
                        throw std::invalid_argument("stream_options.include_usage must be a boolean");
                    }
                    job->req.include_usage = so["include_usage"].get<bool>();
                }
            }
            if (body.contains("max_completion_tokens") && !body["max_completion_tokens"].is_null()) {
                job->req.max_tokens = parse_max_tokens_field(body, "max_completion_tokens", n_ctx);
            } else if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
                job->req.max_tokens = parse_max_tokens_field(body, "max_tokens", n_ctx);
            } else {
                job->req.max_tokens = std::min<std::uint32_t>(is_chat ? 16384u : 512u, n_ctx);
            }
            job->req.stop = parse_stop(body);
            auto parse_opt_float = [&](const char * k, float lo, float hi, float & dst, bool * was_set = nullptr) {
                if (body.contains(k) && !body[k].is_null()) {
                    if (body[k].is_boolean() || !body[k].is_number()) {
                        throw std::invalid_argument(std::string(k) + " must be a number");
                    }
                    const float v = body[k].get<float>();
                    if (!std::isfinite(v) || v < lo || v > hi) {
                        throw std::invalid_argument(std::string(k) + " is out of allowed range");
                    }
                    dst = v;
                    if (was_set) *was_set = true;
                }
            };
            parse_opt_float("temperature", 0.0f, 5.0f, job->req.sampling.temperature, &job->req.sampling.temperature_set);
            parse_opt_float("top_p", 0.0f, 1.0f, job->req.sampling.top_p, &job->req.sampling.top_p_set);
            parse_opt_float("min_p", 0.0f, 1.0f, job->req.sampling.min_p);
            if (body.contains("repeat_penalty") && !body["repeat_penalty"].is_null()) {
                parse_opt_float("repeat_penalty", 0.1f, 5.0f, job->req.sampling.repeat_penalty);
            } else if (body.contains("repetition_penalty") && !body["repetition_penalty"].is_null()) {
                parse_opt_float("repetition_penalty", 0.1f, 5.0f, job->req.sampling.repeat_penalty);
            }
            parse_opt_float("frequency_penalty", -2.0f, 2.0f, job->req.sampling.frequency_penalty);
            parse_opt_float("presence_penalty", -2.0f, 2.0f, job->req.sampling.presence_penalty);
            if (body.contains("top_k") && !body["top_k"].is_null()) {
                if (body["top_k"].is_boolean() || !body["top_k"].is_number_integer()) {
                    throw std::invalid_argument("top_k must be an integer");
                }
                const auto tk = body["top_k"].get<std::int64_t>();
                if (tk < 0 || tk > 262144) throw std::invalid_argument("top_k out of range");
                job->req.sampling.top_k = static_cast<std::int32_t>(tk);
                job->req.sampling.top_k_set = true;
            }
            if (body.contains("repeat_last_n") && !body["repeat_last_n"].is_null()) {
                if (body["repeat_last_n"].is_boolean() || !body["repeat_last_n"].is_number_integer()) {
                    throw std::invalid_argument("repeat_last_n must be an integer");
                }
                const auto rln = body["repeat_last_n"].get<std::int64_t>();
                job->req.sampling.repeat_last_n = static_cast<std::int32_t>(std::clamp<std::int64_t>(rln, -1, 65536));
            }
            if (body.contains("seed") && !body["seed"].is_null()) {
                if (body["seed"].is_boolean() || !body["seed"].is_number_integer()) {
                    throw std::invalid_argument("seed must be an integer");
                }
                job->req.sampling.seed = static_cast<std::uint32_t>(body["seed"].get<std::int64_t>());
            }
            if (body.contains("ps5_loop_breaker") && !body["ps5_loop_breaker"].is_null()) {
                if (!body["ps5_loop_breaker"].is_boolean()) {
                    throw std::invalid_argument("ps5_loop_breaker must be a boolean");
                }
                job->req.sampling.loop_breaker = body["ps5_loop_breaker"].get<bool>();
            }
            // Apply official Muse-Glimmer-1.5 generation_config defaults (top_p=0.95, top_k=64) when temperature > 0
            if (job->req.sampling.temperature > 0.0f) {
                if (!job->req.sampling.top_p_set) job->req.sampling.top_p = 0.95f;
                if (!job->req.sampling.top_k_set) job->req.sampling.top_k = 64;
            }
            if (body.contains("ps5_spec_mode") && !body["ps5_spec_mode"].is_null()) {
                if (!body["ps5_spec_mode"].is_string()) {
                    throw std::invalid_argument("ps5_spec_mode must be a string (off | suffix | eagle)");
                }
                const auto sm = body["ps5_spec_mode"].get<std::string>();
                if (sm == "off" || sm == "none" || sm == "A") {
                    job->req.ps5_spec_mode = 0u;
                } else if (sm == "suffix" || sm == "B") {
                    job->req.ps5_spec_mode = 1u;
                } else if (sm == "eagle" || sm == "hybrid" || sm == "C") {
                    job->req.ps5_spec_mode = 2u;
                } else {
                    throw std::invalid_argument("Unsupported ps5_spec_mode: " + sm);
                }
            }
            if (body.contains("ps5_dflash2_block_tokens") && !body["ps5_dflash2_block_tokens"].is_null()) {
                if (body["ps5_dflash2_block_tokens"].is_boolean() || !body["ps5_dflash2_block_tokens"].is_number_integer()) {
                    throw std::invalid_argument("ps5_dflash2_block_tokens must be an integer in [2, 16]");
                }
                const auto bt = body["ps5_dflash2_block_tokens"].get<std::int64_t>();
                if (bt < 2 || bt > 16) {
                    throw std::invalid_argument("ps5_dflash2_block_tokens must lie in [2, 16]");
                }
                job->req.ps5_dflash2_block_tokens = static_cast<std::uint32_t>(bt);
            }
            if (body.contains("ps5_dflash2_max_verify") && !body["ps5_dflash2_max_verify"].is_null()) {
                if (body["ps5_dflash2_max_verify"].is_boolean() || !body["ps5_dflash2_max_verify"].is_number_integer()) {
                    throw std::invalid_argument("ps5_dflash2_max_verify must be an integer in [0, 255]");
                }
                const auto mv = body["ps5_dflash2_max_verify"].get<std::int64_t>();
                if (mv < 0 || mv > 255 || ((mv & 0x0F) > 15)) {
                    throw std::invalid_argument("ps5_dflash2_max_verify must lie in [0, 255] with low 4 bits in [0, 15]");
                }
                job->req.ps5_dflash2_max_verify = static_cast<std::uint32_t>(mv);
            }
            if (body.contains("ps5_dflash2_p_min") && !body["ps5_dflash2_p_min"].is_null()) {
                if (body["ps5_dflash2_p_min"].is_boolean() || !body["ps5_dflash2_p_min"].is_number()) {
                    throw std::invalid_argument("ps5_dflash2_p_min must be a number in [0.0, 0.95]");
                }
                const float pm = body["ps5_dflash2_p_min"].get<float>();
                if (!std::isfinite(pm) || pm < 0.0f || pm > 0.95f) {
                    throw std::invalid_argument("ps5_dflash2_p_min must lie in [0.0, 0.95]");
                }
                job->req.ps5_dflash2_p_min = pm;
            }
            if (body.contains("ps5_reset_session") && !body["ps5_reset_session"].is_null()) {
                if (!body["ps5_reset_session"].is_boolean()) {
                    throw std::invalid_argument("ps5_reset_session must be a boolean");
                }
                job->req.ps5_reset_session = body["ps5_reset_session"].get<bool>();
            }
            if (body.contains("ps5_return_token_trace") && !body["ps5_return_token_trace"].is_null()) {
                if (!body["ps5_return_token_trace"].is_boolean()) {
                    throw std::invalid_argument("ps5_return_token_trace must be a boolean");
                }
                job->req.ps5_return_token_trace = body["ps5_return_token_trace"].get<bool>();
            }
            if (body.contains("ps5_strict_determinism") && !body["ps5_strict_determinism"].is_null()) {
                if (!body["ps5_strict_determinism"].is_boolean()) {
                    throw std::invalid_argument("ps5_strict_determinism must be a boolean");
                }
                job->req.ps5_strict_determinism = body["ps5_strict_determinism"].get<bool>();
            }
            if (body.contains("ps5_test_pos_base") && !body["ps5_test_pos_base"].is_null()) {
                if (body["ps5_test_pos_base"].is_boolean() || !body["ps5_test_pos_base"].is_number_integer()) {
                    throw std::invalid_argument("ps5_test_pos_base must be an integer in [0, 1046528]");
                }
                const auto pb = body["ps5_test_pos_base"].get<std::int64_t>();
                if (pb < 0 || pb > 1046528 || (pb % 64) != 0) {
                    throw std::invalid_argument("ps5_test_pos_base must be a 64-aligned integer in [0, 1046528]");
                }
                job->req.ps5_test_pos_base = static_cast<std::uint32_t>(pb);
            }
            bool explicit_thought_budget = false;
            if (body.contains("ps5_thought_token_budget") && !body["ps5_thought_token_budget"].is_null()) {
                if (body["ps5_thought_token_budget"].is_boolean() || !body["ps5_thought_token_budget"].is_number_integer()) {
                    throw std::invalid_argument("ps5_thought_token_budget must be an integer in [0, 32768]");
                }
                const auto tb = body["ps5_thought_token_budget"].get<std::int64_t>();
                if (tb < 0 || tb > 32768) {
                    throw std::invalid_argument("ps5_thought_token_budget must lie in [0, 32768]");
                }
                job->req.sampling.thought_token_budget = static_cast<std::uint32_t>(tb);
                explicit_thought_budget = true;
            }

            if (is_chat) {
                if (!body.contains("messages")) {
                    send_openai_error(res, 400, "Missing required field: messages");
                    return;
                }
                bool enable_thinking = false;
                bool explicit_enable_thinking = false;
                if (body.contains("enable_thinking") && !body["enable_thinking"].is_null()) {
                    if (!body["enable_thinking"].is_boolean()) {
                        throw std::invalid_argument("enable_thinking must be a boolean");
                    }
                    enable_thinking = body["enable_thinking"].get<bool>();
                    explicit_enable_thinking = true;
                }
                if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
                    if (!body["chat_template_kwargs"].is_object()) {
                        throw std::invalid_argument("chat_template_kwargs must be an object");
                    }
                    const auto & kw = body["chat_template_kwargs"];
                    if (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null()) {
                        if (!kw["enable_thinking"].is_boolean()) {
                            throw std::invalid_argument("chat_template_kwargs.enable_thinking must be a boolean");
                        }
                        enable_thinking = kw["enable_thinking"].get<bool>();
                        explicit_enable_thinking = true;
                    }
                }
                const auto raw_norm_msgs = normalize_messages(body.at("messages"));
                const bool is_atem =
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_ATEM
                    true;
#elif QWEN_HAS_GLIMMER15_ATEM
                    glimmer15::is_glimmer_atem_template(chat_template);
#else
                    false;
#endif
                bool preserve_prior_reasoning = false;
                if (body.contains("ps5_preserve_prior_reasoning") && !body["ps5_preserve_prior_reasoning"].is_null()) {
                    if (!body["ps5_preserve_prior_reasoning"].is_boolean()) {
                        throw std::invalid_argument("ps5_preserve_prior_reasoning must be a boolean");
                    }
                    preserve_prior_reasoning = body["ps5_preserve_prior_reasoning"].get<bool>();
                }
                Json msgs = raw_norm_msgs;
                if (is_atem) {
                    auto prep = prepare_atem_conversation_history(
                        raw_norm_msgs,
                        /*strip_prior_reasoning=*/!preserve_prior_reasoning,
                        /*collapse_duplicate_ruts=*/job->req.sampling.loop_breaker);
                    msgs = std::move(prep.messages);
                    job->req.prior_assistant_replies = std::move(prep.prior_assistant_replies);
                    job->req.latest_user_content = std::move(prep.latest_user_content);
                    job->req.prior_rut_detected = prep.prior_rut_detected;
                    job->req.stripped_reasoning_turns = prep.stripped_reasoning_turns;
                    job->req.collapsed_duplicate_turns = prep.collapsed_duplicate_turns;
                }
                std::string reasoning_strength = enable_thinking
                    ? (job->req.max_tokens <= 512u ? "medium" : "high")
                    : ((explicit_enable_thinking && !enable_thinking)
                        ? "none"
                        : (!default_reasoning_effort.empty() ? default_reasoning_effort : "low"));
                if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
                    reasoning_strength = body["reasoning_effort"].get<std::string>();
                } else if (body.contains("reasoning_strength") && body["reasoning_strength"].is_string()) {
                    reasoning_strength = body["reasoning_strength"].get<std::string>();
                } else if (body.contains("reasoning") && body["reasoning"].is_object() &&
                           body["reasoning"].contains("effort") && body["reasoning"]["effort"].is_string()) {
                    reasoning_strength = body["reasoning"]["effort"].get<std::string>();
                }
                if (reasoning_strength == "auto") {
                    // Wave 2 Plan 6: Adaptive "auto" reasoning router — instant `to=user` Visible TTFT (~0.85s)
                    // on concise everyday chat, while keeping `to=self` private reasoning for code/math/debug prompts!
                    const std::string & uq = job->req.latest_user_content;
                    auto has_kw = [&](const char * needle) noexcept {
                        return uq.find(needle) != std::string::npos;
                    };
                    const bool needs_deep_thought =
                        (uq.size() > 220u) ||
                        has_kw("```") || has_kw("int ") || has_kw("def ") || has_kw("class ") ||
                        has_kw("function") || has_kw("C++") || has_kw("Python") || has_kw("Rust") ||
                        has_kw("shader") || has_kw("Vulkan") || has_kw("SQL") || has_kw("JSON") ||
                        has_kw("証明") || has_kw("計算") || has_kw("実装") || has_kw("コード") ||
                        has_kw("バグ") || has_kw("デバッグ") || has_kw("設計") || has_kw("比較");
                    reasoning_strength = needs_deep_thought ? "low" : "none";
                }
                Json req_tools = Json::array();
                std::string forced_tool_name;
                bool tool_choice_none = false;
                bool tool_choice_required = false;
                if (body.contains("tools") && body["tools"].is_array()) {
                    req_tools = body["tools"];
                }
                if (body.contains("tool_choice")) {
                    if (body["tool_choice"].is_string()) {
                        const auto tcs = body["tool_choice"].get<std::string>();
                        if (tcs == "none") tool_choice_none = true;
                        else if (tcs == "required") tool_choice_required = true;
                    } else if (body["tool_choice"].is_object()) {
                        tool_choice_required = true;
                        const auto & tco = body["tool_choice"];
                        if (tco.contains("function") && tco["function"].is_object() &&
                            tco["function"].contains("name") && tco["function"]["name"].is_string()) {
                            forced_tool_name = tco["function"]["name"].get<std::string>();
                        }
                    }
                }
                const bool has_explicit_direct_prefill =
                    body.contains("direct_user_prefill") && body["direct_user_prefill"].is_boolean();
                const bool effort_is_none =
                    (reasoning_strength == "none" || reasoning_strength == "minimal" || reasoning_strength == "off");
                const bool direct_user_prefill =
                    is_atem &&
                    (has_explicit_direct_prefill
                        ? body["direct_user_prefill"].get<bool>()
                        : (effort_is_none && (req_tools.empty() || tool_choice_none)));

                // Stage 3B (Plan 12B): s1 soft budget-forcing prevents `to=self` private reasoning from
                // starving user-visible `content` on bounded `max_tokens` requests when effort is low/medium.
                if (is_atem && !direct_user_prefill && !explicit_thought_budget && !tool_choice_required) {
                    const std::uint32_t mt = job->req.max_tokens;
                    if ((effort_is_none || reasoning_strength == "low") && mt >= 48u && mt <= 2048u) {
                        const std::uint32_t cap = std::clamp<std::uint32_t>(mt / 2u, 32u, 192u);
                        job->req.sampling.thought_token_budget = std::min<std::uint32_t>(cap, mt - 16u);
                    } else if (reasoning_strength == "medium" && mt >= 64u && mt <= 1024u) {
                        const std::uint32_t cap = std::clamp<std::uint32_t>((mt * 3u) / 5u, 48u, 384u);
                        job->req.sampling.thought_token_budget = std::min<std::uint32_t>(cap, mt - 24u);
                    }
                }

                auto render_for_msgs = [&](const Json & mlist) -> std::string {
#if QWEN_HAS_GLIMMER15_ATEM
                    if (is_atem) {
                        return glimmer15::render_atem_chat_prompt(
                            mlist, req_tools, reasoning_strength, "", "2026-12-20", direct_user_prefill);
                    }
#endif
#if !defined(GLIMMER15_NATIVE_TITLE)
                    return qwen_app::render_chat_prompt(chat_template, chat_program, mlist, enable_thinking);
#else
                    throw std::runtime_error("ATEM protocol header is required for GLIMMER15_NATIVE_TITLE");
#endif
                };

                job->req.uses_atem_protocol = is_atem;
                job->req.atem_direct_user_prefill = direct_user_prefill;
                job->req.tools = req_tools;
#if QWEN_HAS_GLIMMER15_ATEM
                if (is_atem && !req_tools.empty() && !tool_choice_none) {
                    const bool use_grammar = !body.contains("grammar_constrained_tools") ||
                                             !body["grammar_constrained_tools"].is_boolean() ||
                                             body["grammar_constrained_tools"].get<bool>();
                    if (use_grammar) {
                        Json gbnf_tools = req_tools;
                        if (!forced_tool_name.empty()) {
                            Json filtered = Json::array();
                            for (const auto & t : req_tools) {
                                const auto & fn = glimmer15::unwrap_tool_fn(t);
                                if (fn.is_object() && fn.value("name", "") == forced_tool_name) {
                                    filtered.push_back(t);
                                }
                            }
                            if (!filtered.empty()) gbnf_tools = std::move(filtered);
                        }
                        const bool use_lazy_grammar =
                            !tool_choice_required &&
                            (!body.contains("lazy_tool_grammar") ||
                             !body["lazy_tool_grammar"].is_boolean() ||
                             body["lazy_tool_grammar"].get<bool>());
                        if (use_lazy_grammar) {
                            job->req.lazy_tool_gbnf_grammar = glimmer15::build_atem_tool_gbnf_grammar(
                                gbnf_tools,
                                /*require_tool_call=*/true,
                                /*allow_analysis=*/false,
                                /*allow_generic_tool_recipient=*/true);
                        } else {
                            const bool allow_analysis = enable_thinking || !tool_choice_required;
                            job->req.gbnf_grammar = glimmer15::build_atem_tool_gbnf_grammar(
                                gbnf_tools, tool_choice_required, allow_analysis);
                        }
                    }
                } else if (is_atem && body.contains("response_format") && body["response_format"].is_object()) {
                    const bool allow_rf_analysis = !direct_user_prefill && enable_thinking;
                    job->req.gbnf_grammar = glimmer15::build_atem_response_format_gbnf_grammar(
                        body["response_format"], direct_user_prefill, allow_rf_analysis);
                }
#endif
                job->req.rendered_prompt = render_for_msgs(msgs);
                if (!msgs.empty()) {
                    const std::string marker = is_atem ? "<|eot|>" : "<|im_end|>\n";
                    try {
                        Json probe_msgs = msgs;
                        auto & last_m = probe_msgs.back();
                        const std::string last_role = last_m.is_object() ? last_m.value("role", "") : "";
                        if (last_m.is_object() && (last_role == "user" || last_role == "tool")) {
                            std::string orig_c;
                            if (last_m.contains("content") && last_m["content"].is_string()) {
                                orig_c = last_m["content"].get<std::string>();
                            }
                            last_m["content"] = (!orig_c.empty() && orig_c[0] == 'A') ? "B" : "A";
                            const std::string cand = render_for_msgs(probe_msgs);
                            std::size_t lcp = 0;
                            const std::size_t max_lcp = std::min(cand.size(), job->req.rendered_prompt.size());
                            while (lcp < max_lcp && cand[lcp] == job->req.rendered_prompt[lcp]) ++lcp;
                            if (lcp >= marker.size()) {
                                const auto last_end = job->req.rendered_prompt.rfind(marker, lcp - marker.size());
                                if (last_end != std::string::npos && last_end + marker.size() <= lcp) {
                                    job->req.rendered_prefix = job->req.rendered_prompt.substr(0, last_end + marker.size());
                                }
                            }
                        }
                    } catch (...) {
                        job->req.rendered_prefix.clear();
                    }
                    try {
                        Json sys_probe_a = Json::array();
                        for (const auto & m_it : msgs) {
                            if (m_it.is_object() && m_it.value("role", "") == "system") {
                                sys_probe_a.push_back(m_it);
                            } else {
                                break;
                            }
                        }
                        Json sys_probe_b = sys_probe_a;
                        sys_probe_a.push_back({{"role", "user"}, {"content", "A"}});
                        sys_probe_b.push_back({{"role", "user"}, {"content", "B"}});
                        const std::string sys_a = render_for_msgs(sys_probe_a);
                        const std::string sys_b = render_for_msgs(sys_probe_b);
                        std::size_t sys_lcp = 0;
                        const std::size_t max_sys = std::min({sys_a.size(), sys_b.size(), job->req.rendered_prompt.size()});
                        while (sys_lcp < max_sys && sys_a[sys_lcp] == sys_b[sys_lcp] &&
                               sys_a[sys_lcp] == job->req.rendered_prompt[sys_lcp]) {
                            ++sys_lcp;
                        }
                        if (sys_lcp >= marker.size()) {
                            const auto sys_end = job->req.rendered_prompt.rfind(marker, sys_lcp - marker.size());
                            if (sys_end != std::string::npos && sys_end + marker.size() <= sys_lcp) {
                                job->req.rendered_system_prefix =
                                    job->req.rendered_prompt.substr(0, sys_end + marker.size());
                                if (job->req.rendered_prefix.empty()) {
                                    job->req.rendered_prefix = job->req.rendered_system_prefix;
                                }
                            }
                        }
                    } catch (...) {
                        job->req.rendered_system_prefix.clear();
                    }
                }
            } else {
                if (!body.contains("prompt")) {
                    send_openai_error(res, 400, "Missing required field: prompt");
                    return;
                }
                const auto & p = body.at("prompt");
                if (p.is_string()) {
                    job->req.rendered_prompt = p.get<std::string>();
                } else if (p.is_array() && !p.empty() && p[0].is_string()) {
                    job->req.rendered_prompt = p[0].get<std::string>();
                } else {
                    send_openai_error(res, 400, "prompt must be a string or non-empty array of strings");
                    return;
                }
            }
        } catch (const std::exception & e) {
            send_openai_error(res, 400, e.what());
            return;
        }

        if (job->req.rendered_prompt.empty()) {
            send_openai_error(res, 400, "Rendered prompt is empty");
            return;
        }

        {
            std::lock_guard<std::mutex> lk(q_mutex);
            if (shutting_down || (stop_requested && stop_requested->load(std::memory_order_relaxed))) {
                send_openai_error(res, 503, "Server is shutting down", "server_error", "server_shutting_down");
                return;
            }
            if (queue.size() >= 8) {
                send_openai_error(res, 429, "Server queue is full; retry shortly", "rate_limit_error", "queue_full");
                return;
            }
            queue.push_back(job);
            pending_join_ready.store(!queue.empty() && is_pair_eligible_req(queue.front()->req), std::memory_order_release);
        }
        q_cv.notify_one();

        if (job->req.stream) {
            add_cors(res);
            res.set_header("Connection", "close");
            res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                [job](std::size_t, httplib::DataSink & sink) {
                    std::unique_lock<std::mutex> lk(job->mutex);
                    job->cv.wait_for(lk, std::chrono::seconds(2), [&] {
                        return job->done || !job->sse_chunks.empty();
                    });
                    if (job->sse_chunks.empty()) {
                        if (job->done) {
                            sink.done();
                            return true;
                        }
                        lk.unlock();
                        if (!sink.write(": keepalive\n\n", 13)) {
                            job->disconnected.store(true);
                            job->cancelled.store(true);
                            return false;
                        }
                        return true;
                    }
                    std::string chunk = std::move(job->sse_chunks.front());
                    job->sse_chunks.pop_front();
                    const bool finish_now = job->done && job->sse_chunks.empty();
                    lk.unlock();
                    if (!sink.write(chunk.data(), chunk.size())) {
                        job->disconnected.store(true);
                        job->cancelled.store(true);
                        return false;
                    }
                    if (finish_now) sink.done();
                    return true;
                },
                [job](bool) {
                    job->disconnected.store(true);
                    job->cancelled.store(true);
                });
            return;
        }

        {
            std::unique_lock<std::mutex> lk(job->mutex);
            job->cv.wait(lk, [&] { return job->done; });
        }

        if (!job->ok) {
            send_openai_error(res, job->http_status, job->error_message, job->error_type, job->error_code);
            return;
        }

        add_cors(res);
        Json payload;
        if (is_chat) {
            Json assistant_msg = {{"role", "assistant"}, {"content", job->output_text}};
            std::string final_reason = job->finish_reason;
#if QWEN_HAS_GLIMMER15_ATEM
            if (job->req.uses_atem_protocol) {
                const auto parsed = glimmer15::parse_atem_assistant_output(
                    job->output_text, job->req.tools, job->req.seq_num);
                if (!parsed.reasoning_content.empty()) {
                    assistant_msg["reasoning_content"] = parsed.reasoning_content;
                }
                if (parsed.has_tool_calls) {
                    assistant_msg["content"] = parsed.content.empty() ? Json(nullptr) : Json(parsed.content);
                    assistant_msg["tool_calls"] = parsed.tool_calls;
                    if (final_reason == "stop") final_reason = "tool_calls";
                } else {
                    assistant_msg["content"] = parsed.content;
                }
            }
#endif
            payload = {
                {"id", job->req.id},
                {"object", "chat.completion"},
                {"created", job->req.created},
                {"model", job->req.model},
                {"choices", Json::array({{
                    {"index", 0},
                    {"message", std::move(assistant_msg)},
                    {"logprobs", nullptr},
                    {"finish_reason", final_reason}
                }})},
                {"usage", make_usage(job->metrics)},
                {"timings", make_timings(job->metrics)}
            };
        } else {
            payload = {
                {"id", job->req.id},
                {"object", "text_completion"},
                {"created", job->req.created},
                {"model", job->req.model},
                {"choices", Json::array({{
                    {"index", 0},
                    {"text", job->output_text},
                    {"logprobs", nullptr},
                    {"finish_reason", job->finish_reason}
                }})},
                {"usage", make_usage(job->metrics)},
                {"timings", make_timings(job->metrics)}
            };
        }
        if (job->req.ps5_return_token_trace) {
            payload["ps5_spec_mode"] =
                (job->req.ps5_spec_mode == 0u) ? "off" : ((job->req.ps5_spec_mode == 1u) ? "suffix" : "eagle");
            Json tr = Json::array();
            for (const auto & e : job->ps5_token_trace) {
                tr.push_back({
                    {"id", e.id},
                    {"margin", e.margin},
                    {"cols", e.batch_cols},
                    {"src", e.src}
                });
            }
            payload["ps5_token_trace"] = std::move(tr);
        }
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    };

    server.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        handle_generation(req, res, true);
    });
    server.Post("/v1/completions", [&](const httplib::Request & req, httplib::Response & res) {
        handle_generation(req, res, false);
    });

    if (!server.bind_to_port(bind_address, port)) {
        throw std::runtime_error("Failed to bind OpenAI HTTP server to " + bind_address + ":" + std::to_string(port));
    }

    struct HttpThreadGuard {
        httplib::Server & srv;
        std::thread thr;
        explicit HttpThreadGuard(httplib::Server & s) : srv(s), thr([&s] { s.listen_after_bind(); }) {}
        ~HttpThreadGuard() {
            srv.stop();
            if (thr.joinable()) thr.join();
        }
    } http_guard(server);

    if (on_ready) {
        on_ready({
            {"schema", "ps5-qwen-openai-api-ready-v1"},
            {"pid", current_process_id()},
            {"bind_address", bind_address},
            {"port", port},
            {"model", model_id},
            {"n_ctx", n_ctx},
            {"endpoints", {"/", "/health", "/api/status", "/v1/models", "/v1/chat/completions", "/v1/completions", "/api/cancel"}}
        });
    }
    if (on_stage) on_stage("openai_api_http_listening");

    // Single-owner producer loop: all Vulkan/model work stays strictly on this thread.
    for (;;) {
        std::shared_ptr<ApiJob> job;
        std::shared_ptr<ApiJob> job2;
        bool run_idle = false;
        {
            std::unique_lock<std::mutex> lk(q_mutex);
            q_cv.wait_for(lk, std::chrono::milliseconds(100), [&] {
                return !queue.empty() || (stop_requested && stop_requested->load(std::memory_order_relaxed));
            });
            if (queue.empty()) {
                if (stop_requested && stop_requested->load(std::memory_order_relaxed)) {
                    shutting_down = true;
                    break;
                }
                run_idle = true;
            } else {
                job = std::move(queue.front());
                queue.pop_front();
                // True 0ms first-request start: pair immediately if a 2nd eligible job is already queued;
                // late arrivals (even +1ms later!) dynamically join mid-flight via pending_join_ready.
                if ((execute_pair || execute_pair_continuous) && is_pair_eligible_req(job->req) &&
                    !queue.empty() && is_pair_eligible_req(queue.front()->req)) {
                    job2 = std::move(queue.front());
                    queue.pop_front();
                }
                pending_join_ready.store(!queue.empty() && is_pair_eligible_req(queue.front()->req), std::memory_order_release);
                active_job = job;
                active_started_steady = std::chrono::steady_clock::now();
                last_request_snapshot = {{"id", job->req.id}, {"state", job2 ? "Generating (2-Req Continuous)" : "Generating"}};
            }
        }
        if (run_idle) {
            if (on_idle) {
                try { on_idle(); } catch (...) {}
            }
            continue;
        }

        struct JobOutputController {
            std::shared_ptr<ApiJob> job;
            std::size_t max_stop_len = 0;
            std::string pending;
            std::string utf8_carry;
            bool stop_hit = false;
            std::size_t atem_emitted_reasoning = 0;
            std::size_t atem_emitted_content = 0;

            explicit JobOutputController(const std::shared_ptr<ApiJob> & j) : job(j) {
                for (const auto & st : job->req.stop) max_stop_len = std::max(max_stop_len, st.size());
                if (job->req.stream && job->req.is_chat) {
                    push_sse(make_sse_chunk(job->req, Json({{"role", "assistant"}, {"content", ""}}), nullptr));
                }
            }

            void push_sse(const std::string & s) {
                std::lock_guard<std::mutex> lk(job->mutex);
                job->sse_chunks.push_back(s);
                job->cv.notify_all();
            }

            void emit_atem_stream_deltas(bool final_flush) {
#if QWEN_HAS_GLIMMER15_ATEM
                std::string_view view(job->output_text);
                if (!final_flush && !view.empty()) {
                    const std::size_t lt = view.rfind('<');
                    if (lt != std::string_view::npos && (view.size() - lt) < 48u &&
                        view.find('>', lt) == std::string_view::npos) {
                        view = view.substr(0, lt);
                    }
                    if (!view.empty()) {
                        const std::size_t last_eom = view.rfind("<|eom|>");
                        const std::size_t seg_start = (last_eom == std::string_view::npos) ? 0u : (last_eom + 7u);
                        const std::string_view tail_seg = view.substr(seg_start);
                        const bool expects_header = (seg_start > 0u) || !job->req.atem_direct_user_prefill;
                        if (expects_header && tail_seg.find("<|message|>") == std::string_view::npos) {
                            view = view.substr(0, seg_start);
                        }
                    }
                }
                if (view.empty()) return;
                const auto parsed = glimmer15::parse_atem_assistant_output(
                    view, job->req.tools, job->req.seq_num * 16ull + 1ull);
                if (parsed.reasoning_content.size() > atem_emitted_reasoning) {
                    const std::size_t safe_end = final_flush
                        ? parsed.reasoning_content.size()
                        : atem_emitted_reasoning + valid_utf8_prefix_len(
                              parsed.reasoning_content.substr(atem_emitted_reasoning));
                    if (safe_end > atem_emitted_reasoning) {
                        push_sse(make_sse_chunk(
                            job->req,
                            Json({{"reasoning_content",
                                   parsed.reasoning_content.substr(atem_emitted_reasoning, safe_end - atem_emitted_reasoning)}}),
                            nullptr));
                        atem_emitted_reasoning = safe_end;
                    }
                }
                if (parsed.content.size() > atem_emitted_content) {
                    const std::size_t safe_end = final_flush
                        ? parsed.content.size()
                        : atem_emitted_content + valid_utf8_prefix_len(
                              parsed.content.substr(atem_emitted_content));
                    if (safe_end > atem_emitted_content) {
                        push_sse(make_sse_chunk(
                            job->req,
                            Json({{"content",
                                   parsed.content.substr(atem_emitted_content, safe_end - atem_emitted_content)}}),
                            nullptr));
                        atem_emitted_content = safe_end;
                    }
                }
                if (final_flush && parsed.has_tool_calls) {
                    Json tc_deltas = Json::array();
                    for (std::size_t idx = 0; idx < parsed.tool_calls.size(); ++idx) {
                        Json item = parsed.tool_calls[idx];
                        item["index"] = idx;
                        tc_deltas.push_back(std::move(item));
                    }
                    push_sse(make_sse_chunk(job->req, Json({{"tool_calls", std::move(tc_deltas)}}), nullptr));
                    job->finish_reason = "tool_calls";
                }
#else
                (void)final_flush;
#endif
            }

            void flush_utf8(const std::string & raw_bytes, bool final_flush) {
                utf8_carry += raw_bytes;
                if (utf8_carry.empty()) {
                    if (final_flush && job->req.stream && job->req.is_chat && job->req.uses_atem_protocol) {
                        emit_atem_stream_deltas(true);
                    }
                    return;
                }
                const std::size_t ready_len = final_flush ? utf8_carry.size() : valid_utf8_prefix_len(utf8_carry);
                if (ready_len == 0) return;
                const std::string ready = utf8_carry.substr(0, ready_len);
                utf8_carry.erase(0, ready_len);
                job->output_text += ready;
                if (job->req.stream) {
                    if (job->req.is_chat && job->req.uses_atem_protocol) {
                        emit_atem_stream_deltas(final_flush);
                    } else {
                        push_sse(make_sse_chunk(job->req, Json({{"content", ready}}), nullptr));
                    }
                }
            }

            void emit_piece(const std::string & piece) {
                if (piece.empty() || stop_hit) return;
                if (max_stop_len == 0) {
                    flush_utf8(piece, false);
                    return;
                }
                pending += piece;
                std::size_t earliest = std::string::npos;
                for (const auto & st : job->req.stop) {
                    const auto pos = pending.find(st);
                    if (pos != std::string::npos && pos < earliest) earliest = pos;
                }
                if (earliest != std::string::npos) {
                    const std::string emit = pending.substr(0, earliest);
                    pending.clear();
                    stop_hit = true;
                    job->cancelled.store(true);
                    flush_utf8(emit, true);
                    return;
                }
                // Step 5 (TTFT): Hold back ONLY the longest suffix of `pending` that matches a proper
                // prefix of a configured stop string (`0` byte holdback on normal prose/reasoning tokens!).
                std::size_t keep = 0;
                for (const auto & st : job->req.stop) {
                    if (st.size() <= 1u) continue;
                    const std::size_t lim = std::min(pending.size(), st.size() - 1u);
                    for (std::size_t k = lim; k > keep; --k) {
                        if (pending.compare(pending.size() - k, k, st, 0, k) == 0) {
                            keep = k;
                            break;
                        }
                    }
                }
                if (pending.size() > keep) {
                    const std::string emit = pending.substr(0, pending.size() - keep);
                    pending.erase(0, emit.size());
                    flush_utf8(emit, false);
                }
            }

            void finalize_success_or_error(std::atomic<std::uint64_t> & completed_cnt,
                                           std::atomic<std::uint64_t> & failed_cnt) {
                if (!stop_hit && !pending.empty()) {
                    flush_utf8(pending, true);
                    pending.clear();
                } else if (!utf8_carry.empty()) {
                    flush_utf8("", true);
                } else if (job->req.stream && job->req.is_chat && job->req.uses_atem_protocol) {
                    emit_atem_stream_deltas(true);
                }
                if (stop_hit && job->finish_reason != "tool_calls") job->finish_reason = "stop";
                if (job->ok) {
                    ++completed_cnt;
                    if (job->req.stream) {
                        push_sse(make_sse_chunk(job->req, Json::object(), job->finish_reason));
                        if (job->req.include_usage) {
                            const auto usage = make_usage(job->metrics);
                            push_sse(make_sse_chunk(job->req, nullptr, nullptr, &usage));
                        }
                        push_sse("data: [DONE]\n\n");
                    }
                } else {
                    ++failed_cnt;
                    if (job->req.stream) {
                        Json err = {{"error", {{"message", job->error_message}, {"type", job->error_type}}}};
                        push_sse("data: " + safe_json_dump(err) + "\n\n");
                        push_sse("data: [DONE]\n\n");
                    }
                }
            }

            void fail_exception(const char * what_msg, std::atomic<std::uint64_t> & failed_cnt) {
                ++failed_cnt;
                job->ok = false;
                job->http_status = 500;
                job->error_message = what_msg ? what_msg : "server_error";
                job->error_type = "server_error";
                if (job->req.stream) {
                    Json err = {{"error", {{"message", job->error_message}, {"type", "server_error"}}}};
                    push_sse("data: " + safe_json_dump(err) + "\n\n");
                    push_sse("data: [DONE]\n\n");
                }
            }

            void notify_done() {
                std::lock_guard<std::mutex> lk(job->mutex);
                job->done = true;
                job->cv.notify_all();
            }
        };

        auto run_single_job = [&](JobOutputController & ctrl) {
            try {
                execute(ctrl.job, [&](const std::string & p) { ctrl.emit_piece(p); });
                ctrl.finalize_success_or_error(completed_requests, failed_requests);
            } catch (const std::exception & e) {
                ctrl.fail_exception(e.what(), failed_requests);
            }
            ctrl.notify_done();
        };

        JobOutputController ctrl0(job);
        std::mutex extra_ctrls_mtx;
        std::unordered_map<std::uint64_t, std::shared_ptr<JobOutputController>> extra_ctrls;
        std::shared_ptr<ApiJob> last_completed_job;

        auto pop_next_eligible_cb = [&]() -> std::shared_ptr<ApiJob> {
            std::lock_guard<std::mutex> lk(q_mutex);
            std::shared_ptr<ApiJob> nj;
            if (!queue.empty() && is_pair_eligible_req(queue.front()->req)) {
                nj = std::move(queue.front());
                queue.pop_front();
            }
            pending_join_ready.store(!queue.empty() && is_pair_eligible_req(queue.front()->req), std::memory_order_release);
            return nj;
        };
        auto begin_ctrl_cb = [&](const std::shared_ptr<ApiJob> & nj) -> std::function<void(const std::string &)> {
            auto nc = std::make_shared<JobOutputController>(nj);
            {
                std::lock_guard<std::mutex> lk(extra_ctrls_mtx);
                extra_ctrls[nj->req.seq_num] = nc;
            }
            return [nc](const std::string & p) { nc->emit_piece(p); };
        };
        auto finish_ctrl_cb = [&](const std::shared_ptr<ApiJob> & fj) {
            std::shared_ptr<JobOutputController> nc;
            {
                std::lock_guard<std::mutex> lk(extra_ctrls_mtx);
                auto it = extra_ctrls.find(fj->req.seq_num);
                if (it != extra_ctrls.end()) {
                    nc = std::move(it->second);
                    extra_ctrls.erase(it);
                }
            }
            if (nc) {
                nc->finalize_success_or_error(completed_requests, failed_requests);
                nc->notify_done();
            } else if (fj == job && !job->done) {
                ctrl0.finalize_success_or_error(completed_requests, failed_requests);
                ctrl0.notify_done();
            } else if (job2 && fj == job2 && !job2->done) {
                // caller finalizes job2 when present
            }
            if (fj && fj->ok) last_completed_job = fj;
        };
        auto finalize_remaining_extra_ctrls = [&]() {
            std::lock_guard<std::mutex> lk(extra_ctrls_mtx);
            for (auto & kv : extra_ctrls) {
                if (!kv.second->job->done) {
                    kv.second->finalize_success_or_error(completed_requests, failed_requests);
                    kv.second->notify_done();
                }
            }
            extra_ctrls.clear();
        };

        if (job2 && (execute_pair_continuous || execute_pair)) {
            JobOutputController ctrl1(job2);
            auto finish_ctrl_pair_cb = [&](const std::shared_ptr<ApiJob> & fj) {
                if (fj == job2 && !job2->done) {
                    ctrl1.finalize_success_or_error(completed_requests, failed_requests);
                    ctrl1.notify_done();
                    if (fj->ok) last_completed_job = fj;
                    return;
                }
                finish_ctrl_cb(fj);
            };
            bool pair_handled = false;
            try {
                if (execute_pair_continuous) {
                    pair_handled = execute_pair_continuous(
                        job,
                        [&](const std::string & p) { ctrl0.emit_piece(p); },
                        job2,
                        [&](const std::string & p) { ctrl1.emit_piece(p); },
                        pop_next_eligible_cb,
                        begin_ctrl_cb,
                        finish_ctrl_pair_cb);
                } else {
                    pair_handled = execute_pair(
                        job,
                        [&](const std::string & p) { ctrl0.emit_piece(p); },
                        job2,
                        [&](const std::string & p) { ctrl1.emit_piece(p); });
                }
                if (pair_handled) {
                    if (!job->done) {
                        ctrl0.finalize_success_or_error(completed_requests, failed_requests);
                        ctrl0.notify_done();
                    }
                    if (!job2->done) {
                        ctrl1.finalize_success_or_error(completed_requests, failed_requests);
                        ctrl1.notify_done();
                    }
                    finalize_remaining_extra_ctrls();
                    if (last_completed_job) job2 = last_completed_job;
                }
            } catch (const std::exception & e) {
                pair_handled = true;
                if (!job->done) { ctrl0.fail_exception(e.what(), failed_requests); ctrl0.notify_done(); }
                if (!job2->done) { ctrl1.fail_exception(e.what(), failed_requests); ctrl1.notify_done(); }
                std::lock_guard<std::mutex> lk(extra_ctrls_mtx);
                for (auto & kv : extra_ctrls) {
                    if (!kv.second->job->done) {
                        kv.second->fail_exception(e.what(), failed_requests);
                        kv.second->notify_done();
                    }
                }
                extra_ctrls.clear();
            }
            if (!pair_handled) {
                run_single_job(ctrl0);
                {
                    std::lock_guard<std::mutex> lk(q_mutex);
                    active_job = job2;
                    active_started_steady = std::chrono::steady_clock::now();
                    last_request_snapshot = {{"id", job2->req.id}, {"state", "Generating"}};
                }
                run_single_job(ctrl1);
                job = job2;
            }
        } else {
            ContinuousJoinContext join_ctx{
                &pending_join_ready,
                pop_next_eligible_cb,
                begin_ctrl_cb,
                finish_ctrl_cb
            };
            const bool allow_mid_join = execute_pair_continuous && is_pair_eligible_req(job->req);
            if (allow_mid_join) active_join_context_slot() = &join_ctx;
            struct JoinScopeReset {
                bool on;
                ~JoinScopeReset() { if (on) active_join_context_slot() = nullptr; }
            } join_reset{allow_mid_join};
            run_single_job(ctrl0);
            finalize_remaining_extra_ctrls();
            if (last_completed_job) job2 = last_completed_job;
        }

        {
            std::lock_guard<std::mutex> lk(q_mutex);
            const auto & snap_job = (job2 && job2->ok) ? job2 : job;
            if (snap_job && snap_job->ok) {
                Json m_snap = make_timings(snap_job->metrics);
                m_snap["prompt_tokens"] = snap_job->metrics.prompt_tokens;
                m_snap["generated_tokens"] = snap_job->metrics.generated_tokens;
                last_request_snapshot = {
                    {"id", snap_job->req.id},
                    {"state", "Idle"},
                    {"elapsed_ms", snap_job->metrics.total_ms},
                    {"metrics", std::move(m_snap)}
                };
            }
            active_job.reset();
        }
    }
}

} // namespace qwen_api
