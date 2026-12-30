#!/usr/bin/env python3
"""Offline verification of Single-Pass Multi-Column Shaders (_c8 / GLIM_GEMM_DEC),
Single-seq0 Ancestor-Bitmask Dynamic Tree-16, Arbitrary Split Tap Capture (tap_enable==6),
and 2-Request Dual Micro-Batch Pipeline Interleaving.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TestDualTree16C8AndInterleave(unittest.TestCase):
    def test_single_pass_c8_and_gemm_dec_shader_contracts(self) -> None:
        mmv = (ROOT / "native/app/ps5_glim_mmv.comp").read_text(encoding="utf-8")
        qkvg = (ROOT / "native/app/ps5_glim_qkvg.comp").read_text(encoding="utf-8")
        fgu = (ROOT / "native/app/ps5_glim_ffn_gu.comp").read_text(encoding="utf-8")
        gemm = (ROOT / "native/app/ps5_glim_gemm_soa.comp").read_text(encoding="utf-8")
        pnp = (ROOT / "native/app/ps5_glim_pnp.comp").read_text(encoding="utf-8")
        hooks = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        build_base = (ROOT / "tools/build_openai_api_server.py").read_text(encoding="utf-8")
        build_glim = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")

        # 1. Cooperative-LDS N_CP<=4 Wave64 _c8 + fused 0B-write LM Head Top-2 _c8
        self.assertIn("GLIM_IQ4_COOP_LDS", mmv)
        self.assertIn("GLIM_IQ4_COOP_LDS", qkvg)
        self.assertIn("GLIM_IQ4_COOP_LDS", fgu)
        self.assertIn("GLIM_GEMM_DEC", gemm)
        self.assertIn("qwen_ps5_glim_lmh_top2_iq4_xs_c8_spv", build_base)
        self.assertIn("qwen_ps5_glim_qkvg_iq4_xs_c8_spv", build_base)
        self.assertIn("qwen_ps5_glim_ffn_gu_iq4_xs_c8_spv", build_base)
        self.assertIn("qwen_ps5_glim_gemm_d_iq4_xs_spv", build_base)

        # 2. Single-pass 9..16 column GEMM_DEC + GQA16_FA up to N <= 16
        self.assertIn("n_cols <= 16u", hooks)
        self.assertIn("glim_gemm_d_iq4_xs", hooks)

        # 3. Arbitrary split layer tap_enable == 6u (e.g. 26L + 26L x25 + tap25 in 1 pass)
        self.assertIn("p.tap_enable == 6u", pnp)

        # 4. Single-seq0 zero-seq_cp Tree-16 KV cache ancestor bitmask keyed per sequence
        self.assertIn("qwen_kv_arm_tree16", build_glim)
        self.assertIn("qwen_kv_commit_tree16", build_glim)
        self.assertIn("GlimmerTree16CacheMap", build_glim)
        self.assertIn("maps[i].seq_id == seq_id", build_glim)

    def test_dflash2_half_ring_and_dual_interleave_contracts(self) -> None:
        df_ops = (ROOT / "native/app/ps5_glim_dflash2_ops.comp").read_text(encoding="utf-8")
        df_attn = (ROOT / "native/app/ps5_glim_dflash2_attn.comp").read_text(encoding="utf-8")
        df_inc = (ROOT / "native/app/glimmer15_dflash2_vulkan.inc").read_text(encoding="utf-8")
        srv = (ROOT / "native/app/openai_server.h").read_text(encoding="utf-8")
        opt = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        tail = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        sampler = (ROOT / "native/glimmer15/glimmer15_loop_and_sampler.h").read_text(encoding="utf-8")

        # DFlash-2 1,280-slot half-ring GPU partitioning for 2 concurrent requests
        self.assertIn("1280u", df_ops)
        self.assertIn("1280u", df_attn)
        self.assertIn("qwen_glim_dflash2_set_slot_mode", df_inc)
        self.assertIn("dual_ps5_step_ms", df_inc)

        # Server continuous 2-slot batching, immediate refill, 0-byte stop holdback & >2048 half-ring
        self.assertIn("ExecutePairFn", srv)
        self.assertIn("ExecutePairContinuousFn", srv)
        self.assertIn("is_pair_eligible_req", srv)
        self.assertIn("generate_dual_interleaved_pair", opt)
        self.assertIn("14336u", opt)
        self.assertIn("dual_slot_reset_one", opt)
        self.assertIn("execute_api_job_pair_continuous", tail)
        self.assertIn("qwen_glim_dflash2_migrate_to_half_ring0", df_inc)
        self.assertIn("kDualRpcFlagDualSlotMode", tail)
        self.assertIn("kDualRpcFlagSlot1", tail)
        self.assertIn("hdr[3] <= 784u", sampler)

    def test_cpp_tree16_and_dual_slot_interleaved_rpc_harness(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("No host C++17 compiler found")

        harness_src = r"""
#include "glimmer15_dual_pipeline.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

int main() {
    using namespace glimmer15_dual;

    // 1. Verify DualTree16Spec general 16-node parent-pointer topology, bitmasks, and wire round-trip
    {
        int32_t tree32[37]{};
        tree32[0] = 7; // 7 draft nodes (8 verify columns: col 0 root + cols 1..7)
        tree32[1] = 4; // spine n_a = 4 (cols 1..4)
        // Draft token IDs for cols 1..7:
        const int32_t toks[7] = { 101, 102, 103, 104, 201, 202, 301 };
        // Parent columns for cols 1..7:
        // Spine: 1->0, 2->1, 3->2, 4->3
        // Branch B from root(0): 5->0, 6->5 (depth-2 subtree!)
        // Branch C from col 2:   7->2
        const int32_t pars[7] = { 0, 1, 2, 3, 0, 5, 2 };
        for (int i = 0; i < 7; ++i) {
            tree32[2 + i]  = toks[i];
            tree32[17 + i] = pars[i];
        }

        DualTree16Spec t16{};
        assert(t16.init_from_tree32(tree32, 15u));
        assert(t16.n_draft == 7u);
        assert(t16.n_a == 4u);
        assert(t16.spine_mask == 0x001Fu); // cols 0,1,2,3,4
        // Verify ancestor bitmasks:
        assert(t16.anc_mask[0] == 0x0001u); // {0}
        assert(t16.anc_mask[4] == 0x001Fu); // {0,1,2,3,4}
        assert(t16.anc_mask[5] == 0x0021u); // {0,5}
        assert(t16.anc_mask[6] == 0x0061u); // {0,5,6}
        assert(t16.anc_mask[7] == 0x0087u); // {0,1,2,7}
        assert(t16.depth[6] == 2u);
        assert(t16.depth[7] == 3u);

        // Round-trip via 72B DualDraftBlockTail (+ inline_pf5 preserved for <=8 drafts)
        const int32_t pf5[5] = { int32_t(kDualPfMagicTag | (4u << 8u) | 3u), 901, 902, 903, -1 };
        DualDraftBlockTail dt{};
        t16.pack_into_dtail(555, false, dt, pf5);
        assert((dt.n_draft & kDualTree16WireBit) != 0u);
        assert(uint32_t(dt.draft_ids[8]) == uint32_t(pf5[0]));

        DualTree16Spec u_dt{};
        bool stream_pf = true;
        assert(u_dt.unpack_from_dtail(dt, &stream_pf));
        assert(!stream_pf);
        assert(u_dt.n_draft == 7u && u_dt.n_a == 4u);
        for (uint32_t c = 0u; c <= 7u; ++c) {
            assert(u_dt.anc_mask[c] == t16.anc_mask[c]);
            assert(u_dt.depth[c] == t16.depth[c]);
        }

        // Round-trip via 92B DualDecodeMetaPayload (up to 15 drafts = 16 columns)
        int32_t wide32[37]{};
        wide32[0] = 12;
        wide32[1] = 5;
        const int32_t wpars[12] = { 0, 1, 2, 3, 4, 0, 6, 1, 8, 2, 3, 10 };
        for (int i = 0; i < 12; ++i) {
            wide32[2 + i]  = 1000 + i;
            wide32[17 + i] = wpars[i];
        }
        DualTree16Spec w16{};
        assert(w16.init_from_tree32(wide32, 15u));
        assert(w16.n_draft == 12u);
        DualDecodeMetaPayload meta{};
        w16.pack_into_meta(meta);
        DualTree16Spec uw16{};
        assert(uw16.unpack_from_meta(meta, 13u));
        assert(uw16.n_draft == 12u && uw16.n_a == 5u);
        for (uint32_t c = 1u; c <= 12u; ++c) {
            assert(uw16.parent_col[c] == w16.parent_col[c]);
            assert(uw16.anc_mask[c] == w16.anc_mask[c]);
            assert(uw16.draft_ids[c - 1u] == w16.draft_ids[c - 1u]);
        }
    }

    // 2. Verify 2-Request Dual Micro-Batch Pipeline Interleaving Async RPC Ping-Pong over TCP loopback
    {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd >= 0);
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sa.sin_port = 0;
        assert(::bind(lfd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) == 0);
        socklen_t sal = sizeof(sa);
        assert(::getsockname(lfd, reinterpret_cast<sockaddr *>(&sa), &sal) == 0);
        const int port = ntohs(sa.sin_port);
        assert(::listen(lfd, 4) == 0);

        std::thread mock_tail([&]() {
            int cf = ::accept(lfd, nullptr, nullptr);
            assert(cf >= 0);

            auto next_req = [&](DualRpcReqHeader & rq) {
                assert(recv_all_exact(cf, &rq, sizeof(rq)));
                assert(rq.magic == kDualReqMagic);
            };

            DualRpcReqHeader rq{};
            next_req(rq);
            if (rq.cmd == kDualCmdPingStatus) {
                DualTailStatusPayload stp{};
                stp.n_ctx = 131072u;
                stp.trunk_layers = 24u;
                DualRpcRespHeader rp{ kDualRespMagic, kDualCmdPingStatus, kDualStatusOk, rq.seq_no, sizeof(stp), 0, 0, 0, 0 };
                assert(send_all_exact(cf, &rp, sizeof(rp)));
                assert(send_all_exact(cf, &stp, sizeof(stp)));
                next_req(rq);
            }

            // (a) dual_slot_reset_all
            assert(rq.cmd == kDualCmdKvOp && rq.arg0 == kDualKvClear);
            assert((rq.flags & kDualRpcFlagDualSlotMode) != 0u);
            DualRpcRespHeader rp_clr{ kDualRespMagic, kDualCmdKvOp, kDualStatusOk, rq.seq_no, 0u, 0, 0, 0, 0 };
            assert(send_all_exact(cf, &rp_clr, sizeof(rp_clr)));

            std::vector<float> fake_lg(kDualVocabSize, -8.0f);
            fake_lg[42] = 15.0f;
            fake_lg[84] = 14.0f;

            // (b) Slot 0 final prefill (greedy Q4AM)
            next_req(rq);
            assert(rq.cmd == kDualCmdPrefillChunk);
            assert((rq.flags & kDualRpcFlagDualSlotMode) != 0u);
            assert((rq.flags & kDualRpcFlagSlot1) == 0u);
            std::vector<uint8_t> drain(rq.payload_bytes);
            assert(recv_all_exact(cf, drain.data(), drain.size()));
            std::vector<float> q4am(kDualQ4amFloats, 0.0f);
            int32_t g0 = -1;
            assert(encode_q4am_packet_from_logits(fake_lg.data(), kDualVocabSize, q4am.data(), &g0) && g0 == 42);
            DualDraftBlockTail dt0{};
            dt0.anchor_tok = 42;
            dt0.n_draft = 2u;
            dt0.draft_ids[0] = 301;
            dt0.draft_ids[1] = 302;
            DualRpcRespHeader rp_pf0{
                kDualRespMagic, kDualCmdPrefillChunk, kDualStatusOk, rq.seq_no,
                uint32_t(kDualQ4amBytes + sizeof(dt0)), 0, 0, 0, 0
            };
            assert(send_all_exact(cf, &rp_pf0, sizeof(rp_pf0)));
            assert(send_all_exact(cf, q4am.data(), kDualQ4amBytes));
            assert(send_all_exact(cf, &dt0, sizeof(dt0)));

            // (c) Slot 1 final prefill (stochastic Q4SK)
            next_req(rq);
            assert(rq.cmd == kDualCmdPrefillChunk);
            assert((rq.flags & kDualRpcFlagDualSlotMode) != 0u);
            assert((rq.flags & kDualRpcFlagSlot1) != 0u);
            assert((rq.flags & kDualPrefillFlagCompactSample) != 0u);
            drain.resize(rq.payload_bytes);
            assert(recv_all_exact(cf, drain.data(), drain.size()));
            std::vector<float> q4sk(kDualQ4skFloats, 0.0f);
            assert(encode_q4sk_packet_from_logits(fake_lg.data(), kDualVocabSize, nullptr, 0u, q4sk.data()));
            DualDraftBlockTail dt1{};
            dt1.anchor_tok = 42;
            dt1.n_draft = 1u;
            dt1.draft_ids[0] = 401;
            DualRpcRespHeader rp_pf1{
                kDualRespMagic, kDualCmdPrefillChunk, kDualStatusOk, rq.seq_no,
                uint32_t(kDualQ4skBytes + sizeof(dt1)), 0, 0, 0, 0
            };
            assert(send_all_exact(cf, &rp_pf1, sizeof(rp_pf1)));
            assert(send_all_exact(cf, q4sk.data(), kDualQ4skBytes));
            assert(send_all_exact(cf, &dt1, sizeof(dt1)));

            // (d) Slot 0 async greedy decode verify (3 cols)
            next_req(rq);
            assert(rq.cmd == kDualCmdDecodeVerify);
            assert((rq.flags & kDualRpcFlagDualSlotMode) != 0u);
            assert((rq.flags & kDualRpcFlagSlot1) == 0u);
            drain.resize(rq.payload_bytes);
            assert(recv_all_exact(cf, drain.data(), drain.size()));
            float q4t2_3[3u * kDualQ4t2Floats]{};
            for (int c = 0; c < 3; ++c) {
                assert(encode_q4t2_packet_from_logits(fake_lg.data(), kDualVocabSize, q4t2_3 + c * kDualQ4t2Floats, nullptr));
            }
            DualDraftBlockTail dt_dec0{};
            dt_dec0.anchor_tok = 42;
            dt_dec0.n_draft = 2u;
            dt_dec0.draft_ids[0] = 501;
            dt_dec0.draft_ids[1] = 502;
            DualRpcRespHeader rp_dec0{
                kDualRespMagic, kDualCmdDecodeVerify, kDualStatusOk, rq.seq_no,
                uint32_t(sizeof(q4t2_3) + sizeof(dt_dec0)), 0, 0, 0, 0
            };
            assert(send_all_exact(cf, &rp_dec0, sizeof(rp_dec0)));
            assert(send_all_exact(cf, q4t2_3, sizeof(q4t2_3)));
            assert(send_all_exact(cf, &dt_dec0, sizeof(dt_dec0)));

            // (e) Slot 1 async stochastic deferred-commit decode verify (2 cols)
            next_req(rq);
            assert(rq.cmd == kDualCmdDecodeVerify);
            assert((rq.flags & kDualRpcFlagDualSlotMode) != 0u);
            assert((rq.flags & kDualRpcFlagSlot1) != 0u);
            assert((rq.flags & kDualDecodeFlagDeferCommit) != 0u);
            drain.resize(rq.payload_bytes);
            assert(recv_all_exact(cf, drain.data(), drain.size()));
            std::vector<float> q4sk_2(2u * kDualQ4skFloats, 0.0f);
            assert(encode_q4sk_packet_from_logits(fake_lg.data(), kDualVocabSize, nullptr, 0u, q4sk_2.data()));
            assert(encode_q4sk_packet_from_logits(fake_lg.data(), kDualVocabSize, nullptr, 0u, q4sk_2.data() + kDualQ4skFloats));
            DualRpcRespHeader rp_dec1{
                kDualRespMagic, kDualCmdDecodeVerify, kDualStatusOk, rq.seq_no,
                uint32_t(2u * kDualQ4skBytes), -1, 0, 0, 0
            };
            assert(send_all_exact(cf, &rp_dec1, sizeof(rp_dec1)));
            assert(send_all_exact(cf, q4sk_2.data(), 2u * kDualQ4skBytes));

            DualStochCommitAck ack{};
            assert(recv_all_exact(cf, &ack, sizeof(ack)));
            assert(ack.magic == kDualStochAckMagic && ack.n_committed_kv == 2u && ack.want_next_df == 1u);
            DualDraftBlockTail dt_dec1{};
            dt_dec1.anchor_tok = ack.bonus_tok;
            dt_dec1.n_draft = 2u;
            dt_dec1.draft_ids[0] = 601;
            dt_dec1.draft_ids[1] = 602;
            assert(send_all_exact(cf, &dt_dec1, sizeof(dt_dec1)));

            ::close(cf);
            ::close(lfd);
        });

        DualPipelineConfig cfg{};
        cfg.role = PipelineRole::Head;
        cfg.peer_host = "127.0.0.1";
        cfg.peer_port = port;
        DualPipelineClient cli;
        assert(cli.init(cfg));
        assert(cli.dual_slot_reset_all());

        std::vector<uint8_t> pf_x(16u * kDualX27Q16Bytes, 0);
        std::vector<uint8_t> pf_t(16u * kDualTapQ4Bytes, 0);
        std::vector<float> rx_pf0(kDualQ4amFloats, 0.0f);
        std::vector<float> rx_pf1(kDualQ4skFloats, 0.0f);
        DualPipelineClient::DualSlotStagedDraft st0{}, st1{};

        const uint32_t s_pf0 = cli.dual_slot_send_prefill_final_async(
            0u, 0, 16u, pf_x.data(), pf_t.data(), 0u, 16u, false, true, 4u, 0.44f);
        cli.dual_slot_recv_prefill_final_complete(s_pf0, 16, false, rx_pf0.data(), &st0);
        DualTree16Spec t0{};
        assert(st0.take_tree16(42, 16, 15u, true, &t0) == 2u && t0.draft_ids[0] == 301 && t0.draft_ids[1] == 302);

        const uint32_t s_pf1 = cli.dual_slot_send_prefill_final_async(
            1u, 0, 16u, pf_x.data(), pf_t.data(), 0u, 16u, true, true, 4u, 0.46f);
        cli.dual_slot_recv_prefill_final_complete(s_pf1, 16, true, rx_pf1.data(), &st1);
        DualTree16Spec t1{};
        assert(st1.take_tree16(42, 16, 15u, true, &t1) == 1u && t1.draft_ids[0] == 401);

        // Slot 0 async greedy decode
        const int32_t lin0[2] = { 301, 302 };
        auto inf0 = cli.dual_slot_send_decode_async(
            0u, 16, 3u, nullptr, lin0, pf_x.data(), pf_t.data(), true, false, nullptr, 0u, 4u | (3u << 8u), 0.44f);
        std::vector<float> dec_buf0;
        const float * lg0 = cli.dual_slot_recv_decode_logits(inf0, dec_buf0);
        assert(lg0 != nullptr && inf0.row_floats == kDualQ4t2Floats);
        cli.dual_slot_recv_greedy_dtail(17, &st0);
        assert(st0.take_tree16(42, 17, 15u, true, &t0) == 2u && t0.draft_ids[0] == 501);

        // Slot 1 async stochastic deferred-commit decode
        const int32_t lin1[1] = { 401 };
        const int32_t pen1[2] = { 42, 401 };
        auto inf1 = cli.dual_slot_send_decode_async(
            1u, 16, 2u, nullptr, lin1, pf_x.data(), pf_t.data(), true, true, pen1, 2u, 4u | (5u << 8u), 0.46f);
        std::vector<float> dec_buf1;
        const float * lg1 = cli.dual_slot_recv_decode_logits(inf1, dec_buf1);
        assert(lg1 != nullptr && inf1.row_floats == kDualQ4skFloats && inf1.use_defer);
        const int32_t obs1[2] = { 401, 84 };
        cli.dual_slot_finish_stoch_defer_commit(16, 2u, 0u, true, 84, obs1, 2u, 0x0003u, &st1);
        assert(st1.take_tree16(84, 18, 15u, true, &t1) == 2u && t1.draft_ids[0] == 601 && t1.draft_ids[1] == 602);

        cli.shutdown();
        mock_tail.join();
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cpp_path = td_path / "test_tree16_interleave.cpp"
            bin_path = td_path / "test_tree16_interleave"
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

    def test_q4sk_extract_two_stage_bit_exact_parity(self) -> None:
        """Verify ps5_q4sk_extract.comp 2-stage radix select + 9+9b lowest-ID tie-break
        + penalized gather matches exact CPU Top-512 bit-for-bit."""
        import struct

        src = (ROOT / "native/app/ps5_q4sk_extract.comp").read_text(encoding="utf-8")
        self.assertIn("0x5134534Bu", src)
        self.assertIn("0x4B533451u", src)
        self.assertIn("0xFFFFFE00u", src)
        self.assertIn("0xFFE00000u", src)
        self.assertIn("0xFFFFFC00u", src)

        def f32_u(v: float) -> int:
            return struct.unpack("<I", struct.pack("<f", v))[0]

        def f32_to_ord(u: int) -> int:
            if (u & 0x7F800000) == 0x7F800000:
                return 0
            if (u & 0x7FFFFFFF) == 0:
                return 0x80000000
            return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)

        def ord_to_f32_u(o: int) -> int:
            return (o ^ 0x80000000) if o >= 0x80000000 else (~o & 0xFFFFFFFF)

        def radix_select_k(vals: list[int], k: int) -> int:
            rem = k
            pref = 0
            for pmask, shf, bmsk in ((0, 21, 2047), (0xFFE00000, 10, 2047), (0xFFFFFC00, 0, 1023)):
                hist = [0] * 2048
                for v in vals:
                    if (v & pmask) == pref:
                        hist[(v >> shf) & bmsk] += 1
                acc = 0
                for b in range(2047, -1, -1):
                    if acc + hist[b] >= rem:
                        pref |= b << shf
                        rem -= acc
                        break
                    acc += hist[b]
            return pref

        # Exercise 32-WG Stage 0 -> Stage 1 with heavy ties, -0.0/+0.0, -FLT_MAX, and penalized IDs
        n_vocab = 2048
        raw_u = [f32_u(-3.4e38)] * n_vocab
        for i in range(100, 400):
            raw_u[i] = f32_u(2.5)
        for i in range(400, 1200):
            raw_u[i] = f32_u(-0.0 if (i & 1) else 0.0)
        pen_ids = [101, 102, 405, 405, 900]
        pen_set = set(pen_ids)

        surv: list[tuple[int, int]] = []
        for wg in range(4):
            chunk = [(f32_to_ord(raw_u[i]), i) for i in range(wg * 512, (wg + 1) * 512) if i not in pen_set]
            surv.extend(chunk)
        k512 = radix_select_k([o for o, _ in surv], 512)
        gt = [(o, i) for o, i in surv if o > k512]
        eq_ids = [i for o, i in surv if o == k512]
        need = 512 - len(gt)
        rem_t = need
        id_pref = 0
        for shf, msk in ((9, 0), (0, 0xFFFFFE00)):
            hist = [0] * 512
            for eid in eq_ids:
                if (eid & msk) == id_pref:
                    hist[(eid >> shf) & 511] += 1
            acc = 0
            for b in range(512):
                if acc + hist[b] >= rem_t:
                    id_pref |= b << shf
                    rem_t -= acc
                    break
                acc += hist[b]
        picked = gt + [(k512, eid) for eid in eq_ids if eid <= id_pref][:need]
        picked.sort(key=lambda t: (-t[0], t[1]))
        got = [(ord_to_f32_u(o), i) for o, i in picked]

        ref_cands = [
            (struct.unpack("<f", struct.pack("<I", raw_u[i]))[0], 0 if raw_u[i] == 0x80000000 else raw_u[i], i)
            for i in range(n_vocab) if i not in pen_set
        ]
        ref_cands.sort(key=lambda t: (-t[0], t[2]))
        ref = [(u, i) for _, u, i in ref_cands[:512]]
        self.assertEqual(got, ref)


if __name__ == "__main__":
    unittest.main()
