#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline verification suite for Dual-PS5 (4L ALL-IQ4_XS Head + 48L Upgraded Tail) 128K + 5-Layer DFlash-2 runtime."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestDualPs5Pipeline(unittest.TestCase):
    def test_dual_profiles_and_loopback_rpc_and_codecs(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        self.assertIsNotNone(cxx, "C++17 compiler required for offline Dual-PS5 pipeline verification")

        harness_src = r"""
#define GLIMMER15_NATIVE_TITLE 1
#include "glimmer15_dual_pipeline.h"
#include "memory_admission.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <thread>

using namespace glimmer15_dual;

static std::atomic<uint64_t> g_mock_la_calls{0};
static std::atomic<bool>     g_mock_df5_enabled{false};
static std::atomic<uint64_t> g_mock_df5_inject_toks{0};
static std::atomic<uint64_t> g_mock_df5_calls{0};

extern "C" bool qwen_glim_vault_dflash2_is_ready() noexcept {
    return g_mock_df5_enabled.load(std::memory_order_acquire);
}

extern "C" bool qwen_glim_vault_dflash2_inject(
    uint32_t flags,
    int32_t  pos_base,
    uint32_t n_tok,
    const float * taps_5x6656) noexcept
{
    (void)flags;
    if (!qwen_glim_vault_dflash2_is_ready() || pos_base < 0) return false;
    if (n_tok > 0u) assert(taps_5x6656 != nullptr);
    g_mock_df5_inject_toks.fetch_add(n_tok, std::memory_order_relaxed);
    return true;
}

extern "C" uint32_t qwen_glim_vault_dflash2_lookahead(
    uint32_t flags,
    int32_t  commit_pos_base,
    uint32_t n_commit,
    const float * commit_taps_5x6656,
    int32_t  step_base_pos,
    uint32_t block_len_and_cap,
    float    p_min,
    uint32_t n_cands,
    const int32_t * cands3x3,
    int32_t * out_entries3x30) noexcept
{
    (void)flags; (void)block_len_and_cap; (void)p_min;
    assert(step_base_pos >= 0);
    if (n_commit > 0u) {
        assert(commit_pos_base >= 0 && commit_taps_5x6656 != nullptr);
        g_mock_df5_inject_toks.fetch_add(n_commit, std::memory_order_relaxed);
    }
    g_mock_df5_calls.fetch_add(1u, std::memory_order_relaxed);
    std::memset(out_entries3x30, 0, 90u * sizeof(int32_t));
    if ((flags & 2u) != 0u) {
        // Exact-KV 4-Outcome Lattice mode: 4 entries x 21 int32s (stride 21)
        const int32_t lq_na = cands3x3[1];
        for (uint32_t e = 0u; e < 4u; ++e) {
            int32_t * dst = out_entries3x30 + e * 21u;
            dst[0] = (e == 2u) ? 1 : 0;
            dst[1] = (e < 2u) ? lq_na : ((e == 2u) ? 1 : 0);
            dst[2] = 7000 + int32_t(e);
            dst[3] = 3; // n_a = 3
            dst[4] = 20000 + dst[2];
            dst[5] = 20001 + dst[2];
            dst[6] = 20002 + dst[2];
        }
        return 4u;
    }
    uint32_t emitted = 0u;
    for (uint32_t c = 0u; c < std::min<uint32_t>(n_cands, 2u); ++c) {
        int32_t * dst = out_entries3x30 + emitted * 30u;
        dst[0] = cands3x3[c * 3u + 0u];
        dst[1] = cands3x3[c * 3u + 1u];
        dst[2] = cands3x3[c * 3u + 2u];
        dst[3] = 3; // n_a = 3
        dst[4] = 10000 + dst[2];
        dst[5] = 10001 + dst[2];
        dst[6] = 10002 + dst[2];
        dst[21] = 0;
        dst[22] = 3;
        dst[23] = 5555; // chained next_cands[0]
        ++emitted;
    }
    return emitted;
}
extern "C" uint32_t qwen_glim_vault_drafter_lookahead(
    uint32_t flags,
    int32_t  commit_pos_base,
    uint32_t n_commit,
    const int32_t * commit_toks,
    const float *   commit_taps_3x6656,
    int32_t  cur_pos,
    int32_t  pending_tok,
    uint32_t cur_na,
    const int32_t * cur_a,
    uint32_t cur_split_b,
    uint32_t cur_nb,
    const int32_t * cur_b,
    int32_t * out_entries4x12) noexcept
{
    (void)flags; (void)cur_split_b; (void)cur_nb; (void)cur_b;
    assert(commit_pos_base >= 1 && n_commit >= 1u && n_commit <= 8u);
    assert(commit_toks != nullptr && commit_taps_3x6656 != nullptr);
    assert(cur_pos == commit_pos_base + int32_t(n_commit) - 1);
    assert(pending_tok == commit_toks[n_commit - 1u]);
    g_mock_la_calls.fetch_add(1u, std::memory_order_relaxed);
    std::memset(out_entries4x12, 0, 48u * sizeof(int32_t));
    // Entry 0: full Branch A acceptance (path=0, acc=cur_na, next_pending=4242) -> Tree-8 [a0=9001, a1=9002] + fork b0=9003 at split_b=0
    out_entries4x12[0]  = 0;
    out_entries4x12[1]  = int32_t(cur_na);
    out_entries4x12[2]  = 4242;
    out_entries4x12[3]  = 2;
    out_entries4x12[4]  = 9001;
    out_entries4x12[5]  = 9002;
    out_entries4x12[8]  = 0;
    out_entries4x12[9]  = 1;
    out_entries4x12[10] = 9003;
    // Entry 1: root-rejection fallback (path=0, acc=0, next_pending=7777) -> linear [a0=8100]
    int32_t * e1 = out_entries4x12 + 12u;
    e1[0] = 0;
    e1[1] = 0;
    e1[2] = 7777;
    e1[3] = 1;
    e1[4] = (cur_na > 0 && cur_a) ? (cur_a[0] + 100) : 8100;
    return 2u;
}

extern "C" void qwen_glim_vault_drafter_stats(uint64_t * out4) noexcept {
    if (g_mock_df5_enabled.load(std::memory_order_acquire)) {
        out4[0] = 2ull;
        out4[1] = g_mock_df5_calls.load(std::memory_order_relaxed);
        out4[2] = g_mock_df5_calls.load(std::memory_order_relaxed) * 2ull;
        out4[3] = 28500ull;
        return;
    }
    out4[0] = 1ull;
    out4[1] = g_mock_la_calls.load(std::memory_order_relaxed);
    out4[2] = g_mock_la_calls.load(std::memory_order_relaxed) * 2ull;
    out4[3] = 1234ull;
}

int main() {
    // 1. Test AVX2/F16C Q8_0 3x6656 tap codec round-trip SNR (> 45 dB)
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.35f);
    const uint32_t cols = 8u;
    std::vector<float> s0(cols * kDualEmbdDim), s1(cols * kDualEmbdDim), s2(cols * kDualEmbdDim);
    for (size_t i = 0; i < s0.size(); ++i) {
        s0[i] = dist(rng);
        s1[i] = dist(rng) * 0.7f;
        s2[i] = dist(rng) * 1.9f;
    }
    std::vector<uint8_t> q8(5u * kDualTapQ8Bytes);
    std::vector<float> rec(5u * kDualTapFloats);
    quantize_taps_3x6656_q8_0(s0.data(), s1.data(), s2.data(), 3u, 5u, q8.data());
    dequantize_taps_3x6656_q8_0(q8.data(), 5u, rec.data());

    double sig_pow = 0.0, err_pow = 0.0;
    for (uint32_t c = 0; c < 5u; ++c) {
        const float * base = rec.data() + size_t(c) * kDualTapFloats;
        for (uint32_t d = 0; d < kDualEmbdDim; ++d) {
            const float ref0 = s0[size_t(3u + c) * kDualEmbdDim + d];
            const float ref1 = s1[size_t(3u + c) * kDualEmbdDim + d];
            const float ref2 = s2[size_t(3u + c) * kDualEmbdDim + d];
            const double e0 = double(base[d]) - double(ref0);
            const double e1 = double(base[kDualEmbdDim + d]) - double(ref1);
            const double e2 = double(base[2u * kDualEmbdDim + d]) - double(ref2);
            sig_pow += double(ref0) * ref0 + double(ref1) * ref1 + double(ref2) * ref2;
            err_pow += e0 * e0 + e1 * e1 + e2 * e2;
        }
    }
    const double snr_db = 10.0 * std::log10(sig_pow / std::max(err_pow, 1e-20));
    assert(snr_db > 45.0);

    // 2. Test 202,048-vocab Q4AM Top-2 packet round-trip
    std::vector<float> logits(kDualVocabSize);
    for (uint32_t i = 0; i < kDualVocabSize; ++i) logits[i] = -5.0f + 0.00001f * float(i % 997u);
    logits[143210] = 27.5f;
    logits[88112]  = 24.25f;

    std::vector<float> pkt(kDualQ4amFloats);
    int32_t best_id = -1;
    float margin = 0.0f;
    assert(encode_q4am_packet_from_logits(logits.data(), kDualVocabSize, pkt.data(), &best_id, &margin));
    assert(best_id == 143210);
    assert(std::fabs(margin - 3.25f) < 1e-5f);

    int32_t dec_id = -1;
    float dec_mg = 0.0f;
    assert(decode_q4am_greedy_id(pkt.data(), kDualVocabSize, &dec_id, &dec_mg));
    assert(dec_id == 143210 && std::fabs(dec_mg - 3.25f) < 1e-5f);

    // 3. Test loopback persistent TCP_NODELAY async prefill + 1-RTT DFlash-2 decode verify
    const int lfd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    assert(lfd >= 0);
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(::bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
    assert(::listen(lfd, 4) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr *>(&addr), &alen) == 0);
    const int port = ntohs(addr.sin_port);

    std::thread mock_tail([&]() {
        const int cfd = ::accept(lfd, nullptr, nullptr);
        assert(cfd >= 0);
        configure_pipeline_socket(cfd);
        std::vector<uint8_t> rx_buf(32u << 20);
        for (;;) {
            DualRpcReqHeader req{};
            if (!recv_all_exact(cfd, &req, sizeof(req))) break;
            assert(req.magic == kDualReqMagic);
            if (req.payload_bytes > 0u) {
                assert(recv_all_exact(cfd, rx_buf.data(), req.payload_bytes));
            }
            if (req.cmd == kDualCmdPingStatus) {
                DualTailStatusPayload st{};
                st.n_ctx = 131072u;
                st.trunk_layers = 24u;
                st.dflash2_stats[0] = 1ull;
                DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, sizeof(st), 0, 0, 0, 0 };
                iovec iov[2] = { { &resp, sizeof(resp) }, { &st, sizeof(st) } };
                assert(send_iov_exact(cfd, iov, 2));
            } else if (req.cmd == kDualCmdKvOp) {
                DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, 0u, 0, 0, 0, 0 };
                assert(send_all_exact(cfd, &resp, sizeof(resp)));
            } else if (req.cmd == kDualCmdPrefillChunk) {
                const bool is_final = (req.flags & kDualPrefillFlagFinalChunk) != 0u;
                if (!is_final) {
                    DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, 0u, 0, 0, 0, 0 };
                    assert(send_all_exact(cfd, &resp, sizeof(resp)));
                } else {
                    DualDraftBlockTail dt{};
                    dt.anchor_tok = 143210;
                    dt.n_draft = 3u;
                    dt.draft_ids[0] = 101;
                    dt.draft_ids[1] = 102;
                    dt.draft_ids[2] = 103;
                    DualRpcRespHeader resp{
                        kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no,
                        uint32_t(kDualQ4amBytes + sizeof(dt)), 0, 0, 0, 0
                    };
                    iovec iov[3] = { { &resp, sizeof(resp) }, { pkt.data(), kDualQ4amBytes }, { &dt, sizeof(dt) } };
                    assert(send_iov_exact(cfd, iov, 3));
                }
            } else if (req.cmd == kDualCmdDecodeVerify) {
                const uint32_t n_cols = uint32_t(req.arg1);
                const bool compact_t2 = (req.flags & kDualDecodeFlagCompactTop2) != 0u;
                const uint32_t row_fl = compact_t2 ? kDualQ4t2Floats : kDualQ4amFloats;
                std::vector<float> multi_pkt(size_t(n_cols) * row_fl);
                const int32_t forced_winners[4] = { 101, 102, 777, 888 };
                for (uint32_t c = 0; c < n_cols; ++c) {
                    std::vector<float> tmp_lg = logits;
                    tmp_lg[143210] = 1.0f;
                    tmp_lg[forced_winners[c]] = 33.0f;
                    if (compact_t2) {
                        assert(encode_q4t2_packet_from_logits(
                            tmp_lg.data(), kDualVocabSize, multi_pkt.data() + size_t(c) * row_fl));
                    } else {
                        assert(encode_q4am_packet_from_logits(
                            tmp_lg.data(), kDualVocabSize, multi_pkt.data() + size_t(c) * row_fl));
                    }
                }
                DualDraftBlockTail dt{};
                dt.anchor_tok = 777;
                dt.n_draft = 2u;
                dt.draft_ids[0] = 501;
                dt.draft_ids[1] = 502;
                const size_t lg_b = size_t(n_cols) * row_fl * sizeof(float);
                DualRpcRespHeader resp{
                    kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no,
                    uint32_t(lg_b + sizeof(dt)), /*n_acc=*/2, 0, 0, 0
                };
                iovec iov[3] = { { &resp, sizeof(resp) }, { multi_pkt.data(), lg_b }, { &dt, sizeof(dt) } };
                assert(send_iov_exact(cfd, iov, 3));
            }
        }
        ::close(cfd);
        ::close(lfd);
    });

    DualPipelineConfig cfg{};
    cfg.role = PipelineRole::Head;
    cfg.peer_host = "127.0.0.1";
    cfg.peer_port = port;
    cfg.dflash2_enabled = true;
    cfg.dflash2_block_tokens = 12u;

    DualPipelineClient client;
    assert(client.init(cfg));
    assert(client.kv_clear(true));

    // Async chunk 0 (8 tokens, no taps) + Final chunk 1 (8 tokens, 5 taps)
    std::vector<float> x27(8u * kDualEmbdDim, 0.25f);
    std::vector<float> final_out(kDualVocabSize, 0.0f);
    client.submit_prefill_chunk(0, 8u, x27.data(), nullptr, nullptr, nullptr, 0u, 0u, false, false, false, false, nullptr, kDualVocabSize);
    client.submit_prefill_chunk(8, 8u, x27.data(), s0.data(), s1.data(), s2.data(), 3u, 5u, true, false, true, true, final_out.data(), kDualVocabSize);

    int32_t pf_id = -1;
    assert(decode_q4am_greedy_id(final_out.data(), kDualVocabSize, &pf_id) && pf_id == 143210);

    int32_t d1[16]{};
    const uint32_t nd1 = client.take_staged_draft(143210, 16, 15u, d1);
    assert(nd1 == 3u && d1[0] == 101 && d1[1] == 102 && d1[2] == 103);

    uint32_t stride = 0u;
    const float * rx_dec = client.decode_verify_step(
        16, 4u, d1, x27.data(), s0.data(), s1.data(), s2.data(), false, true, kDualVocabSize, &stride);
    assert(rx_dec != nullptr && stride == kDualQ4t2Floats);
    int32_t w0 = -1, w1 = -1, w2 = -1;
    assert(decode_q4am_greedy_id(rx_dec + 0u * stride, kDualVocabSize, &w0) && w0 == 101);
    assert(decode_q4am_greedy_id(rx_dec + 1u * stride, kDualVocabSize, &w1) && w1 == 102);
    assert(decode_q4am_greedy_id(rx_dec + 2u * stride, kDualVocabSize, &w2) && w2 == 777);

    int32_t d2[16]{};
    const uint32_t nd2 = client.take_staged_draft(777, 19, 15u, d2);
    assert(nd2 == 2u && d2[0] == 501 && d2[1] == 502);
    assert(client.kv_finish_request(19, true));

    client.shutdown();
    mock_tail.join();

    // 4. Verify standalone 52L MemoryBudget remains unchanged while Dual-PS5 [4..48]L sub-models scale Direct reserves
    qwen_app::MemoryBudget mb{};
    qwen_app::ModelFootprint fp52{};
    fp52.trunk_layers = 52u;
    fp52.device_weights = 8540197120ull;
    assert(mb.device_requirement(fp52) == 8540197120ull + (2048ull << 20));

    qwen_app::ModelFootprint fp4{};
    fp4.trunk_layers = 4u;
    fp4.device_weights = 1028759552ull;
    assert(mb.device_requirement(fp4) == 1028759552ull + (320ull << 20));
    assert(mb.device_requirement(fp4) < (1472ull << 20));

    qwen_app::ModelFootprint fp48{};
    fp48.trunk_layers = 48u;
    fp48.device_weights = 8810663936ull;
    assert(mb.device_requirement(fp48) == 8810663936ull + (1280ull << 20));

    // 5. Verify Gigabit Remote 128K Prefix KV Cache Vault daemon (PUT / GET / prefix-probe / LRU eviction / HTTP status)
    assert(parse_pipeline_role("kv_vault") == PipelineRole::KvVault);
    assert(std::string(pipeline_role_name(PipelineRole::KvVault)) == "kv_vault");

    std::atomic<bool> vault_stop{false};
    std::atomic<bool> vault_ready{false};
    int vault_http_port = 0;
    int vault_rpc_port  = 0;
    static std::atomic<uint64_t> mock_flex_avail{(4096ull << 20)};
    auto mock_flex_fn = +[]() noexcept -> uint64_t {
        return mock_flex_avail.load(std::memory_order_relaxed);
    };

    // 6 MiB vault budget (2 MiB granularity -> holds at most 3 slots of <= 2 MiB each before LRU eviction)
    std::thread vault_thr([&]() {
        (void)run_remote_kv_vault_daemon(
            0, 0,
            (6ull << 20),
            (1024ull << 20),
            mock_flex_fn,
            &vault_stop,
            &vault_http_port,
            &vault_rpc_port,
            &vault_ready);
    });
    while (!vault_ready.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    assert(vault_http_port > 0 && vault_rpc_port > 0);

    RemoteKvVaultClient vclient;
    assert(vclient.init("127.0.0.1", vault_rpc_port));
    DualKvVaultStatusPayload vst{};
    assert(vclient.ping_status(&vst));
    assert(vst.max_bytes == (6ull << 20) && vst.active_slots == 0u);

    auto make_blob = [](uint8_t tag, size_t len) {
        std::vector<uint8_t> b(len);
        for (size_t i = 0; i < len; ++i) b[i] = uint8_t((tag + i * 17u) & 0xFFu);
        return b;
    };
    const auto b0 = make_blob(0x10, 300000);
    const auto b1 = make_blob(0x20, 450000);
    const auto b2 = make_blob(0x30, 500000);
    const auto b3 = make_blob(0x40, 350000);

    auto put_vec = [&](uint32_t slot_id, const std::vector<uint8_t> & v) {
        const void * ptrs[2] = { v.data(), v.data() + 128 };
        const size_t lens[2] = { 128u, v.size() - 128u };
        return vclient.put_slot_segments(slot_id, ptrs, lens, 2u);
    };
    assert(put_vec(0u, b0));
    assert(put_vec(1u, b1));
    assert(put_vec(2u, b2));

    // Touch slot 0 via zero-copy get_slot_segments so slot 1 becomes the oldest LRU entry
    std::vector<uint8_t> rx0_a(128), rx0_b(b0.size() - 128);
    void * dptrs[2] = { rx0_a.data(), rx0_b.data() };
    const size_t dlens[2] = { rx0_a.size(), rx0_b.size() };
    assert(vclient.get_slot_segments(0u, dptrs, dlens, 2u));
    assert(std::memcmp(rx0_a.data(), b0.data(), 128) == 0);
    assert(std::memcmp(rx0_b.data(), b0.data() + 128, b0.size() - 128) == 0);

    // Putting slot 3 (4th 2 MiB-aligned slot into 6 MiB vault) must LRU-evict slot 1 while preserving slot 0 and slot 2!
    assert(put_vec(3u, b3));
    assert(vclient.ping_status(&vst));
    assert(vst.active_slots == 3u && vst.evictions == 1ull);

    std::vector<uint8_t> probe;
    size_t full_sz = 0u;
    assert(!vclient.get_slot_prefix(1u, 64u, probe, &full_sz)); // slot 1 evicted
    assert(vclient.get_slot_prefix(3u, 64u, probe, &full_sz));
    assert(probe.size() == 64u && full_sz == b3.size());
    assert(std::memcmp(probe.data(), b3.data(), 64u) == 0);

    // Verify HTTP /api/status responder on vault_http_port
    const int hcfd = connect_tcp_nodelay("127.0.0.1", vault_http_port);
    assert(hcfd >= 0);
    const char hreq[] = "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    assert(send_all_exact(hcfd, hreq, sizeof(hreq) - 1u));
    std::string hresp;
    char hbuf[1024];
    for (;;) {
        const ssize_t r = ::recv(hcfd, hbuf, sizeof(hbuf), 0);
        if (r <= 0) break;
        hresp.append(hbuf, static_cast<size_t>(r));
    }
    ::close(hcfd);
    assert(hresp.find("\"pipeline_role\":\"kv_vault\"") != std::string::npos);
    assert(hresp.find("\"active_slots\":3") != std::string::npos);

    vclient.shutdown();
    vault_stop.store(true, std::memory_order_release);
    vault_thr.join();

    // 7. Large (> 4 MiB SO_SNDBUF) 10 MiB Multi-Segment Blob Streaming over Single-Thread Event Loop
    std::atomic<bool> big_stop{false};
    std::atomic<bool> big_ready{false};
    int big_http_port = 0;
    int big_rpc_port  = 0;
    std::thread big_thr([&]() {
        (void)run_remote_kv_vault_daemon(
            0, 0,
            (32ull << 20),
            (512ull << 20),
            mock_flex_fn,
            &big_stop,
            &big_http_port,
            &big_rpc_port,
            &big_ready);
    });
    while (!big_ready.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    RemoteKvVaultClient big_client;
    assert(big_client.init("127.0.0.1", big_rpc_port));
    const auto big_blob = make_blob(0x5A, 10u * 1024u * 1024u + 321u);
    const void * bptrs[2] = { big_blob.data(), big_blob.data() + 4096u };
    const size_t blens[2] = { 4096u, big_blob.size() - 4096u };
    assert(big_client.put_slot_segments(7u, bptrs, blens, 2u));
    std::vector<uint8_t> big_rx_a(4096u), big_rx_b(big_blob.size() - 4096u);
    void * bdptrs[2] = { big_rx_a.data(), big_rx_b.data() };
    const size_t bdlens[2] = { big_rx_a.size(), big_rx_b.size() };
    assert(big_client.get_slot_segments(7u, bdptrs, bdlens, 2u));
    assert(std::memcmp(big_rx_a.data(), big_blob.data(), 4096u) == 0);
    assert(std::memcmp(big_rx_b.data(), big_blob.data() + 4096u, big_blob.size() - 4096u) == 0);

    // 8. Concurrent AsyncLookaheadClient + RemoteKvVaultStore co-residency over shared :8089 RPC daemon
    AsyncLookaheadClient la_client;
    assert(la_client.init("127.0.0.1", big_rpc_port));
    const int32_t c_toks[3] = { 111, 222, 333 };
    const int32_t cur_a[3]  = { 401, 402, 403 };
    const int32_t cur_b[1]  = { 501 };
    const uint64_t jid1 = la_client.kickoff_async(
        1u, 20, 3u, c_toks,
        s0.data(), s1.data(), s2.data(),
        22, 333,
        3u, cur_a, 0u, 1u, cur_b);
    assert(jid1 == 1ull);
    int32_t t18[18]{};
    assert(la_client.try_consume_tree18(jid1, /*actual_path=*/0u, /*actual_acc=*/3u, /*actual_next_pending=*/4242, t18, 200000u));
    assert(t18[0] == 2 && t18[1] == 9001 && t18[2] == 9002);
    assert(t18[8] == 0 && t18[9] == 1 && t18[10] == 9003);

    const uint64_t jid2 = la_client.kickoff_async(
        0u, 23, 2u, c_toks + 1,
        s0.data(), s1.data(), s2.data(),
        24, 333,
        2u, cur_a, 0u, 0u, nullptr);
    assert(jid2 == 2ull);
    assert(!la_client.try_consume_tree18(jid2, 0u, 1u, 9999, t18, 200000u)); // non-matching continuation -> clean miss
    la_client.shutdown();

    const int hcfd2 = connect_tcp_nodelay("127.0.0.1", big_http_port);
    assert(hcfd2 >= 0);
    assert(send_all_exact(hcfd2, hreq, sizeof(hreq) - 1u));
    std::string hresp2;
    for (;;) {
        const ssize_t r = ::recv(hcfd2, hbuf, sizeof(hbuf), 0);
        if (r <= 0) break;
        hresp2.append(hbuf, static_cast<size_t>(r));
    }
    ::close(hcfd2);
    assert(hresp2.find("\"vault_gpu_drafter\":{\"ready\":true,\"lookahead_calls\":2") != std::string::npos);

    // 9. Dual-BigApp 5-Layer DFlash-2 Multi-Outcome Lookahead (`kDualCmdLookaheadInject5` + `kDualCmdLookaheadDraft5`)
    g_mock_df5_enabled.store(true, std::memory_order_release);
    std::vector<float> taps5(4u * kDualTap5Floats, 0.25f);
    std::vector<uint8_t> taps5_q8(4u * kDualTap5Q8Bytes);
    std::vector<float> taps5_rt(4u * kDualTap5Floats);
    quantize_taps_5x6656_q8_0(taps5.data(), 4u, taps5_q8.data());
    dequantize_taps_5x6656_q8_0(taps5_q8.data(), 4u, taps5_rt.data());
    assert(std::fabs(taps5_rt[0] - 0.25f) < 0.01f);

    AsyncLookaheadClient df5_client;
    assert(df5_client.init("127.0.0.1", big_rpc_port));
    for (int w = 0; w < 100 && !df5_client.remote_has_dflash2(); ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    assert(df5_client.remote_has_dflash2());
    df5_client.enqueue_prefill_inject5(0, 4u, taps5.data());
    const int32_t cands9[9] = { 0, 4, 1234,  0, 1, 2345,  -1, -1, -1 };
    const uint64_t df_jid = df5_client.kickoff_async_df5(
        0u, 4, 2u, taps5.data(), 6, 5u | (4u << 8u), 0.60f, 2u, cands9);
    assert(df_jid == 1ull);
    int32_t df_t18[18]{};
    int32_t df_nc9[9]{};
    assert(df5_client.try_consume_df5(df_jid, 0u, 4u, 1234, df_t18, df_nc9, 200000u));
    assert(df_t18[0] == 3 && df_t18[1] == 11234 && df_nc9[0] == 0 && df_nc9[1] == 3 && df_nc9[2] == 5555);
    assert(g_mock_df5_inject_toks.load() == 6ull);

    // 9B. Exact-KV Single-Pass 4-Outcome Lattice mode (`flags = 2u`, 4 x 21-int32 entries + `enqueue_commit_inject5` coalescing)
    df5_client.enqueue_commit_inject5(6, 3u, taps5.data());
    const int32_t lq9[9] = { 999, 4, 10, 20, 30, 40, 0, 1, 50 };
    const uint64_t df_jid2 = df5_client.kickoff_async_df5(
        2u, 0, 0u, nullptr, 9, 5u | (4u << 8u), 0.60f, 3u, lq9);
    assert(df_jid2 == 2ull);
    std::memset(df_t18, 0, sizeof(df_t18));
    std::memset(df_nc9, 0, sizeof(df_nc9));
    assert(df5_client.try_consume_df5(df_jid2, 0u, 0u, 7003, df_t18, df_nc9, 200000u)); // 4th entry (e = 3, stride 21)
    assert(df_t18[0] == 3 && df_t18[1] == 27003 && df_nc9[0] == -1);
    assert(g_mock_df5_inject_toks.load() == 9ull);
    df5_client.shutdown();
    g_mock_df5_enabled.store(false, std::memory_order_release);

    big_client.shutdown();
    big_stop.store(true, std::memory_order_release);
    big_thr.join();

    // 10. 3-Branch Dynamic CTree-6 (`Branch A + B + C`), Prepacked GPU Wire Packets, & Non-Blocking Suffix Fast-Fire
    {
        const int lfd6 = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd6 >= 0);
        sockaddr_in a6{};
        a6.sin_family = AF_INET;
        a6.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a6.sin_port = 0;
        assert(::bind(lfd6, reinterpret_cast<const sockaddr *>(&a6), sizeof(a6)) == 0);
        socklen_t alen6 = sizeof(a6);
        assert(::getsockname(lfd6, reinterpret_cast<sockaddr *>(&a6), &alen6) == 0);
        const int port6 = ntohs(a6.sin_port);
        assert(::listen(lfd6, 4) == 0);

        std::atomic<bool> release_dtail{false};
        std::atomic<uint32_t> seen_ctree6_meta{0u};
        std::thread ctree6_tail([&]() {
            const int cfd6 = ::accept(lfd6, nullptr, nullptr);
            assert(cfd6 >= 0);
            for (int step = 0; step < 3; ++step) {
                DualRpcReqHeader req{};
                assert(recv_all_exact(cfd6, &req, sizeof(req)) && req.magic == kDualReqMagic);
                if (req.cmd == kDualCmdPingStatus) {
                    DualTailStatusPayload st{};
                    st.n_ctx = 131072u;
                    st.trunk_layers = 24u;
                    DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, sizeof(st), 0, 0, 0, 0 };
                    iovec iov[2] = { { &resp, sizeof(resp) }, { &st, sizeof(st) } };
                    assert(send_iov_exact(cfd6, iov, 2));
                } else if (req.cmd == kDualCmdDecodeVerify) {
                    const uint32_t ncols = uint32_t(req.arg1);
                    DualDecodeMetaPayload meta{};
                    assert(recv_all_exact(cfd6, &meta, sizeof(meta)));
                    std::vector<uint8_t> skip_wire(req.payload_bytes - sizeof(meta));
                    assert(recv_all_exact(cfd6, skip_wire.data(), skip_wire.size()));
                    if (step == 2) {
                        seen_ctree6_meta.store(meta.block_tokens, std::memory_order_release);
                        assert(ncols == 6u);
                        assert(((meta.block_tokens >> 16u) & 0xFu) == 3u); // na = 3
                        assert(((meta.block_tokens >> 20u) & 0xFu) == 0u); // sb = 0
                        assert(((meta.block_tokens >> 24u) & 0x3u) == 1u); // nb = 1
                        assert(((meta.block_tokens >> 26u) & 0xFu) == 2u); // sc = 2
                        assert(((meta.block_tokens >> 30u) & 0x3u) == 1u); // nc = 1
                        assert(meta.draft_ids[0] == 301 && meta.draft_ids[1] == 302 && meta.draft_ids[2] == 303);
                        assert(meta.draft_ids[3] == 401 && meta.draft_ids[4] == 501);
                    }
                    std::vector<float> pkt_out(size_t(ncols) * kDualQ4t2Floats, 0.0f);
                    for (uint32_t c = 0; c < ncols; ++c) {
                        std::vector<float> tmp_lg(kDualVocabSize, 0.0f);
                        tmp_lg[900 + c] = 12.0f;
                        assert(encode_q4t2_packet_from_logits(
                            tmp_lg.data(), kDualVocabSize, pkt_out.data() + size_t(c) * kDualQ4t2Floats));
                    }
                    const size_t lg_b = pkt_out.size() * sizeof(float);
                    DualDraftBlockTail dt{};
                    dt.anchor_tok = 900;
                    // Pack 3-branch CTree-6: na=3 [301,302,303], sb=0, nb=1 [401], sc=2, nc=1 [501]
                    dt.n_draft = 3u | (0u << 8u) | (1u << 16u) | (2u << 24u) | (1u << 28u);
                    dt.draft_ids[0] = 301;
                    dt.draft_ids[1] = 302;
                    dt.draft_ids[2] = 303;
                    dt.draft_ids[3] = 401;
                    dt.draft_ids[4] = 501;
                    DualRpcRespHeader resp{
                        kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no,
                        uint32_t(lg_b + sizeof(dt)), /*n_acc=*/0, 0, 0, 0
                    };
                    iovec iov_lg[2] = { { &resp, sizeof(resp) }, { pkt_out.data(), lg_b } };
                    assert(send_iov_exact(cfd6, iov_lg, 2));
                    if (step == 2) {
                        while (!release_dtail.load(std::memory_order_acquire)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                    }
                    assert(send_all_exact(cfd6, &dt, sizeof(dt)));
                }
            }
            ::close(cfd6);
            ::close(lfd6);
        });

        DualPipelineConfig cfg6{};
        cfg6.role = PipelineRole::Head;
        cfg6.peer_host = "127.0.0.1";
        cfg6.peer_port = port6;
        DualPipelineClient c6;
        assert(c6.init(cfg6));
        assert(c6.config().dflash2_block_tokens == 4u);

        std::vector<float> x27_6(6u * kDualEmbdDim, 0.125f);
        std::vector<uint8_t> pre_x27(6u * kDualX27Q16Bytes);
        std::vector<uint8_t> pre_taps(6u * kDualTapQ4Bytes);
        quantize_q16_0_span_f32(x27_6.data(), 6u * kDualEmbdDim, pre_x27.data());
        quantize_taps_3x6656_q4_0(s0.data(), s1.data(), s2.data(), 0u, 6u, pre_taps.data());

        // Step 0: 1-col anchor verify -> stages 3-branch CTree-6 dtail
        uint32_t st6 = 0u;
        assert(c6.decode_verify_step(
            10, 1u, nullptr, nullptr, nullptr, nullptr, nullptr, false, true, kDualVocabSize, &st6,
            true, 0u, 0u, 0u, -1, 0u, -1.0f, true, -1, 0u, 0u, -1, pre_x27.data(), pre_taps.data()) != nullptr);

        int32_t ua[16]{};
        uint32_t una = 0u, usb = 0u, unb = 0u, usc = 0u, unc = 0u;
        int32_t ub0 = -1, ub1 = -1, uc0 = -1;
        const uint32_t tot6 = c6.take_staged_tree_draft(
            900, 11, 5u, ua, &una, &usb, &ub0, &unb, true, &ub1, &usc, &uc0, &unc);
        assert(tot6 == 5u && una == 3u && usb == 0u && unb == 1u && ub0 == 401 && usc == 2u && unc == 1u && uc0 == 501);

        // Step 1: Send 6-col 3-branch CTree-6 with prepacked GPU wire buffers; Tail holds dtail until released!
        assert(c6.decode_verify_step(
            11, 6u, ua, nullptr, nullptr, nullptr, nullptr, false, true, kDualVocabSize, &st6,
            true, una, usb, unb, ub0, 0u, -1.0f, true, ub1, usc, unc, uc0, pre_x27.data(), pre_taps.data()) != nullptr);
        assert(!c6.is_staged_draft_ready_nonblocking()); // dtail not sent yet -> Suffix Fast-Fire triggers!
        c6.clear_staged_draft();
        release_dtail.store(true, std::memory_order_release);
        for (int w = 0; w < 100 && !c6.is_staged_draft_ready_nonblocking(); ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        assert(c6.is_staged_draft_ready_nonblocking());
        assert(seen_ctree6_meta.load(std::memory_order_acquire) != 0u);
        c6.shutdown();
        ctree6_tail.join();
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cpp_path = td_path / "test_dual_rpc.cpp"
            bin_path = td_path / "test_dual_rpc"
            cpp_path.write_text(harness_src, encoding="utf-8")
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-O2",
                    "-mavx2",
                    "-mf16c",
                    "-pthread",
                    "-I",
                    str(ROOT / "native/app"),
                    str(cpp_path),
                    "-o",
                    str(bin_path),
                ],
                check=True,
            )
            subprocess.run([str(bin_path)], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
