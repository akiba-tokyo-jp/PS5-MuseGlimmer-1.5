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
                std::vector<float> multi_pkt(size_t(n_cols) * kDualQ4amFloats);
                const int32_t forced_winners[4] = { 101, 102, 777, 888 };
                for (uint32_t c = 0; c < n_cols; ++c) {
                    std::vector<float> tmp_lg = logits;
                    tmp_lg[143210] = 1.0f;
                    tmp_lg[forced_winners[c]] = 33.0f;
                    assert(encode_q4am_packet_from_logits(
                        tmp_lg.data(), kDualVocabSize, multi_pkt.data() + size_t(c) * kDualQ4amFloats));
                }
                DualDraftBlockTail dt{};
                dt.anchor_tok = 777;
                dt.n_draft = 2u;
                dt.draft_ids[0] = 501;
                dt.draft_ids[1] = 502;
                const size_t lg_b = size_t(n_cols) * kDualQ4amBytes;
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
    assert(rx_dec != nullptr && stride == kDualQ4amFloats);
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
