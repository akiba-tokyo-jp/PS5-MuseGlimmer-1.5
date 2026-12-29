import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
HEADER_PATH = REPO_ROOT / "native/glimmer15/glimmer15_tiered_kv_1m.h"


CPP_HARNESS = r"""
#include "glimmer15_tiered_kv_1m.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kLayers     = 7u;   // 28L Head has 7 NoPE Global layers
constexpr uint32_t kPageToks   = 64u;
constexpr uint32_t kFrames     = 256u; // 16,384 physical GPU cells
constexpr uint32_t kKRowBytes  = 272u; // 8 x 34B block_q8_0
constexpr uint32_t kVRowBytes  = 144u; // 8 x 18B block_q4_0
constexpr size_t   kKPageBytes = size_t(kPageToks) * kKRowBytes;
constexpr size_t   kVPageBytes = size_t(kPageToks) * kVRowBytes;
constexpr size_t   kLayerBytes = kKPageBytes + kVPageBytes;
constexpr size_t   kPageBytes  = size_t(kLayers) * kLayerBytes;

struct MockGpuKvBase {
    uint32_t              nl = kLayers;
    size_t                page_b = kPageBytes;
    std::vector<uint8_t>  data;
    std::vector<int32_t>  cell_pos;
    std::vector<bool>     cell_used;
    uint32_t              v_head = 0u;
    std::vector<uint8_t>  swa_blob;
    int32_t               last_swa_trim_pos = -1;

    explicit MockGpuKvBase(uint32_t n_layers = kLayers)
        : nl(n_layers),
          page_b(size_t(n_layers) * kLayerBytes),
          data(size_t(kFrames) * size_t(n_layers) * kLayerBytes, 0u),
          cell_pos(kFrames * kPageToks, -1),
          cell_used(kFrames * kPageToks, false) {}

    void clear() {
        std::fill(data.begin(), data.end(), 0u);
        std::fill(cell_pos.begin(), cell_pos.end(), -1);
        std::fill(cell_used.begin(), cell_used.end(), false);
        v_head = 0u;
    }

    uint8_t * cell_k_ptr(uint32_t layer, uint32_t cell) {
        const uint32_t f = cell / kPageToks;
        const uint32_t t = cell % kPageToks;
        return data.data() + size_t(f) * page_b + size_t(layer) * kLayerBytes + size_t(t) * kKRowBytes;
    }

    uint8_t * cell_v_ptr(uint32_t layer, uint32_t cell) {
        const uint32_t f = cell / kPageToks;
        const uint32_t t = cell % kPageToks;
        return data.data() + size_t(f) * page_b + size_t(layer) * kLayerBytes + kKPageBytes + size_t(t) * kVRowBytes;
    }

    // Mimics llama_kv_cache::find_slot(cont=false) + apply_ubatch
    bool insert_tokens(int32_t pos0, uint32_t count, const uint8_t * pages_src_interleaved) {
        const uint32_t total_cells = kFrames * kPageToks;
        uint32_t used_cnt = 0u;
        for (bool u : cell_used) if (u) ++used_cnt;
        uint32_t head_cur = v_head;
        if (head_cur > used_cnt + 2u * count) {
            head_cur = 0u;
        }
        std::vector<uint32_t> idxs;
        idxs.reserve(count);
        uint32_t tested = 0u;
        while (idxs.size() < count && tested < total_cells) {
            if (head_cur >= total_cells) head_cur = 0u;
            if (!cell_used[head_cur]) {
                idxs.push_back(head_cur);
            }
            ++head_cur;
            ++tested;
        }
        if (idxs.size() != count) return false;
        v_head = (idxs.back() + 1u) % total_cells;

        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t ci = idxs[i];
            cell_used[ci] = true;
            cell_pos[ci]  = pos0 + static_cast<int32_t>(i);
            for (uint32_t l = 0u; l < nl; ++l) {
                const uint8_t * sk = pages_src_interleaved + (size_t(i) * nl + l) * (kKRowBytes + kVRowBytes);
                const uint8_t * sv = sk + kKRowBytes;
                std::memcpy(cell_k_ptr(l, ci), sk, kKRowBytes);
                std::memcpy(cell_v_ptr(l, ci), sv, kVRowBytes);
            }
        }
        return true;
    }

    void seq_rm_from(int32_t p0) {
        uint32_t new_head = kFrames * kPageToks;
        for (uint32_t ci = 0u; ci < kFrames * kPageToks; ++ci) {
            if (cell_used[ci] && cell_pos[ci] >= p0) {
                cell_used[ci] = false;
                cell_pos[ci]  = -1;
                if (new_head == kFrames * kPageToks) new_head = ci;
            }
        }
        if (new_head != kFrames * kPageToks) v_head = new_head;
    }

    static int32_t cb_scan_frames(void * vctx, int32_t * out_pos0, uint8_t * out_cnt) {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        for (uint32_t f = 0u; f < kFrames; ++f) {
            const uint32_t c0 = f * kPageToks;
            uint8_t valid = 0u;
            int32_t first = -1;
            bool contig = true;
            for (uint32_t t = 0u; t < kPageToks; ++t) {
                const uint32_t ci = c0 + t;
                if (!m->cell_used[ci]) {
                    for (uint32_t t2 = t + 1u; t2 < kPageToks; ++t2) {
                        if (m->cell_used[c0 + t2]) { contig = false; break; }
                    }
                    break;
                }
                if (t == 0u) first = m->cell_pos[ci];
                else if (m->cell_pos[ci] != first + static_cast<int32_t>(t)) contig = false;
                ++valid;
            }
            out_pos0[f] = contig ? first : -2;
            out_cnt[f]  = contig ? valid : 0u;
        }
        return static_cast<int32_t>(kFrames);
    }

    static bool cb_read_frame(void * vctx, uint32_t frame_idx, void * dst, size_t nbytes) {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        if (frame_idx >= kFrames || nbytes != m->page_b) return false;
        std::memcpy(dst, m->data.data() + size_t(frame_idx) * m->page_b, nbytes);
        return true;
    }

    static bool cb_write_frame(
        void * vctx, uint32_t frame_idx, int32_t logical_pos0, uint32_t n_valid, const void * src, size_t nbytes)
    {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        if (frame_idx >= kFrames || nbytes != m->page_b || n_valid == 0u || n_valid > kPageToks) return false;
        std::memcpy(m->data.data() + size_t(frame_idx) * m->page_b, src, nbytes);
        const uint32_t c0 = frame_idx * kPageToks;
        for (uint32_t t = 0u; t < kPageToks; ++t) {
            if (t < n_valid) {
                m->cell_used[c0 + t] = true;
                m->cell_pos[c0 + t]  = logical_pos0 + static_cast<int32_t>(t);
            } else {
                m->cell_used[c0 + t] = false;
                m->cell_pos[c0 + t]  = -1;
            }
        }
        return true;
    }

    static bool cb_evict_frame(void * vctx, uint32_t frame_idx, bool set_head) {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        if (frame_idx >= kFrames) return false;
        const uint32_t c0 = frame_idx * kPageToks;
        for (uint32_t t = 0u; t < kPageToks; ++t) {
            m->cell_used[c0 + t] = false;
            m->cell_pos[c0 + t]  = -1;
        }
        if (set_head) m->v_head = c0;
        return true;
    }

    static size_t cb_get_swa_size(void * vctx) {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        return m->swa_blob.size();
    }

    static size_t cb_read_swa(void * vctx, void * dst, size_t cap) {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        if (!dst || cap < m->swa_blob.size()) return 0u;
        if (!m->swa_blob.empty()) std::memcpy(dst, m->swa_blob.data(), m->swa_blob.size());
        return m->swa_blob.size();
    }

    static bool cb_write_swa(void * vctx, const void * src, size_t nbytes, int32_t trim_pos) {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        if (!src || nbytes == 0u || trim_pos < 0) return false;
        m->seq_rm_from(trim_pos);
        m->swa_blob.assign(static_cast<const uint8_t *>(src), static_cast<const uint8_t *>(src) + nbytes);
        m->last_swa_trim_pos = trim_pos;
        return true;
    }

    static bool cb_compact_tail(void * vctx, uint32_t src_frame, uint32_t n_partial, int32_t logical_pos0) {
        auto * m = static_cast<MockGpuKvBase *>(vctx);
        constexpr uint32_t kDstFrame = glimmer15::Glimmer1mTieredKvPager::kFrontierBaseFrame;
        if (src_frame >= kFrames || n_partial == 0u || n_partial >= kPageToks) return false;
        if (src_frame != kDstFrame) {
            for (uint32_t l = 0u; l < m->nl; ++l) {
                for (uint32_t t = 0u; t < n_partial; ++t) {
                    std::memcpy(m->cell_k_ptr(l, kDstFrame * kPageToks + t), m->cell_k_ptr(l, src_frame * kPageToks + t), kKRowBytes);
                    std::memcpy(m->cell_v_ptr(l, kDstFrame * kPageToks + t), m->cell_v_ptr(l, src_frame * kPageToks + t), kVRowBytes);
                }
            }
            cb_evict_frame(vctx, src_frame, false);
            cb_evict_frame(vctx, kDstFrame, false);
            for (uint32_t t = 0u; t < n_partial; ++t) {
                m->cell_used[kDstFrame * kPageToks + t] = true;
                m->cell_pos[kDstFrame * kPageToks + t]  = logical_pos0 + static_cast<int32_t>(t);
            }
        } else {
            for (uint32_t t = n_partial; t < kPageToks; ++t) {
                m->cell_used[kDstFrame * kPageToks + t] = false;
                m->cell_pos[kDstFrame * kPageToks + t]  = -1;
            }
        }
        m->v_head = kDstFrame * kPageToks + n_partial;
        return true;
    }
};

void encode_k_q8_row(const float vals[256], uint8_t * dst_k) {
    auto * blks = reinterpret_cast<glimmer15::detail_kv1m::BlockQ8_0 *>(dst_k);
    for (uint32_t b = 0u; b < 8u; ++b) {
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            amax = std::max(amax, std::fabs(vals[b * 32u + j]));
        }
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        blks[b].d = glimmer15::detail_kv1m::fp32_to_fp16_scalar(d, 0);
        const float d_dec = glimmer15::detail_kv1m::fp16_to_fp32_scalar(blks[b].d);
        const float id = (d_dec > 0.0f) ? (1.0f / d_dec) : 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            int q = static_cast<int>(std::round(vals[b * 32u + j] * id));
            q = std::max(-127, std::min(127, q));
            blks[b].qs[j] = static_cast<int8_t>(q);
        }
    }
}

void build_page_interleaved(
    uint32_t page_id,
    const float * needle_dir_256, // optional strong needle direction on layer 3
    std::vector<uint8_t> & out_interleaved,
    std::vector<uint8_t> & out_canonical_frame)
{
    out_interleaved.assign(size_t(kPageToks) * kLayers * (kKRowBytes + kVRowBytes), 0u);
    out_canonical_frame.assign(kPageBytes, 0u);
    std::mt19937 rng(0xC0FFEE00u + page_id * 1337u);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    for (uint32_t t = 0u; t < kPageToks; ++t) {
        for (uint32_t l = 0u; l < kLayers; ++l) {
            float k_f32[256];
            for (uint32_t d = 0u; d < 256u; ++d) {
                k_f32[d] = dist(rng);
            }
            if (needle_dir_256 && l == 3u && t == 58u) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    k_f32[d] = 7.5f * needle_dir_256[d];
                }
            }
            uint8_t * ik = out_interleaved.data() + (size_t(t) * kLayers + l) * (kKRowBytes + kVRowBytes);
            uint8_t * iv = ik + kKRowBytes;
            encode_k_q8_row(k_f32, ik);
            for (uint32_t vb = 0u; vb < kVRowBytes; ++vb) {
                iv[vb] = static_cast<uint8_t>((page_id * 31u + l * 17u + t * 13u + vb * 7u) & 0xFFu);
            }

            uint8_t * fk = out_canonical_frame.data() + size_t(l) * kLayerBytes + size_t(t) * kKRowBytes;
            uint8_t * fv = out_canonical_frame.data() + size_t(l) * kLayerBytes + kKPageBytes + size_t(t) * kVRowBytes;
            std::memcpy(fk, ik, kKRowBytes);
            std::memcpy(fv, iv, kVRowBytes);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const std::string ssd_dir = argv[1];

    MockGpuKvBase gpu;
    glimmer15::Glimmer1mKvBackendOps ops{};
    ops.read_frame            = MockGpuKvBase::cb_read_frame;
    ops.write_frame           = MockGpuKvBase::cb_write_frame;
    ops.evict_frame           = MockGpuKvBase::cb_evict_frame;
    ops.scan_frames           = MockGpuKvBase::cb_scan_frames;
    ops.compact_frontier_tail = MockGpuKvBase::cb_compact_tail;

    glimmer15::Glimmer1mTieredKvPager pager;
    // 260-page Hot RAM Ring (> 236 unpinned GPU frames): at 640 pages, pages [4..379] spill to NVMe SSD,
    // while pages [380..403] are evicted from GPU `kv_base` yet remain hot in the GDDR6 RAM Ring!
    pager.configure(
        /*logical_n_ctx=*/1048576u,
        /*physical_gpu_cells=*/16384u,
        /*n_global_layers=*/kLayers,
        /*k_row_bytes=*/kKRowBytes,
        /*v_row_bytes=*/kVRowBytes,
        ssd_dir,
        "unittest",
        ops,
        /*hot_ram_ring_pages=*/260u);
    assert(pager.is_enabled());

    // Define 4 orthogonal random needle directions for multi-span query retrieval:
    // pages 12 (NVMe SSD), 95 (NVMe SSD + boundary halo 96!), 280 (NVMe SSD), 390 (Hot RAM Ring)
    const uint32_t needle_pages[4] = { 12u, 95u, 280u, 390u };
    float needle_dirs[4][256]{};
    {
        std::mt19937 nrng(42u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int n = 0; n < 4; ++n) {
            for (int d = 0; d < 256; ++d) needle_dirs[n][d] = nd(nrng);
        }
    }

    std::unordered_map<uint32_t, std::vector<uint8_t>> expected_frames;
    std::vector<uint8_t> inter_buf, canon_buf;

    // 1. Stream 240 pages (15,360 tokens): verify ZERO paging overhead!
    for (uint32_t g = 0u; g < 240u; ++g) {
        const float * ndir = nullptr;
        for (int n = 0; n < 4; ++n) if (needle_pages[n] == g) ndir = needle_dirs[n];
        build_page_interleaved(g, ndir, inter_buf, canon_buf);
        if (ndir || g == 96u) expected_frames[g] = canon_buf;

        const int32_t pos0 = static_cast<int32_t>(g * kPageToks);
        assert(pager.before_batch(&gpu, pos0, kPageToks));
        assert(gpu.insert_tokens(pos0, kPageToks, inter_buf.data()));
    }
    {
        const auto st0 = pager.get_stats();
        assert(!st0.paging_active);
        assert(st0.pages_evicted_total == 0u);
        assert(st0.ssd_tier_writes == 0u);
    }

    // 2. Continue streaming up to 640 pages (40,960 tokens) in 512-token (8-page) prefill chunks!
    for (uint32_t g_base = 240u; g_base < 640u; g_base += 8u) {
        std::vector<uint8_t> chunk_inter;
        chunk_inter.reserve(8u * size_t(kPageToks) * kLayers * (kKRowBytes + kVRowBytes));
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t g = g_base + sub;
            const float * ndir = nullptr;
            for (int n = 0; n < 4; ++n) if (needle_pages[n] == g) ndir = needle_dirs[n];
            build_page_interleaved(g, ndir, inter_buf, canon_buf);
            if (ndir || g == 96u) expected_frames[g] = canon_buf;
            chunk_inter.insert(chunk_inter.end(), inter_buf.begin(), inter_buf.end());
        }
        const int32_t pos0 = static_cast<int32_t>(g_base * kPageToks);
        assert(pager.before_batch(&gpu, pos0, 8u * kPageToks));
        assert(gpu.insert_tokens(pos0, 8u * kPageToks, chunk_inter.data()));
    }
    // Flush final Frontier batch before final query chunk at pos = 40,960 (`page 640`)
    assert(pager.before_batch(&gpu, 640 * 64, 40u));

    {
        const auto st1 = pager.get_stats();
        assert(st1.paging_active);
        assert(st1.active_archived_pages == 640u);
        assert(st1.ssd_tier_writes >= 350u);
        // Sink pages 0..3 must still be pinned in frames 0..3
        for (uint32_t s = 0u; s < 4u; ++s) {
            assert(pager.get_page_resident_frame(s) == static_cast<int32_t>(s));
        }
        // Early needle pages 12, 95, 280 must have been evicted to SSD, and 390 evicted to Hot RAM Ring!
        assert(pager.get_page_resident_frame(12u) < 0 && pager.is_page_on_ssd(12u));
        assert(pager.get_page_resident_frame(95u) < 0 && pager.is_page_on_ssd(95u));
        assert(pager.get_page_resident_frame(280u) < 0 && pager.is_page_on_ssd(280u));
        assert(pager.get_page_resident_frame(390u) < 0 && !pager.is_page_on_ssd(390u));
    }

    // 3. Build 32-token multi-span query `[kLayers][32][32][128]` where spans 0..3 ask for Needles 0..3
    //    and trailing tokens 24..31 are template trailer noise (`<|end|><|start|>assistant to=self<|message|>`).
    constexpr uint32_t kQToks = 32u;
    std::vector<float> q_cap(size_t(kLayers) * kQToks * 32u * 128u, 0.01f);
    for (int n = 0; n < 4; ++n) {
        const uint32_t tok_idx = static_cast<uint32_t>(n * 6 + 2); // tokens 2, 8, 14, 20
        float * q_l3 = q_cap.data() + (size_t(3u) * kQToks + tok_idx) * (32u * 128u);
        // Put needle signal on just 2 specialized retrieval Q-heads (head 5 -> KV0, head 21 -> KV1)!
        for (uint32_t d = 0u; d < 128u; ++d) {
            q_l3[5u * 128u + d]  = needle_dirs[n][d];
            q_l3[21u * 128u + d] = needle_dirs[n][128u + d];
        }
    }

    const uint32_t swapped = pager.retrieve_and_swap_topk(&gpu, 640 * 64, q_cap.data(), kLayers, kQToks);
    assert(swapped > 0u);
    assert(pager.get_stats().ssd_tier_reads >= 4u);
    assert(pager.get_stats().ram_tier_hits >= 1u);

    // Verify all 4 needles AND Causal Neighbor Halo page 96 (`95 + 1`) are now resident in GPU `kv_base`,
    // and their 186,368 bytes of Q8_0 K + Q4_0 V match the original tensors BIT-FOR-BIT!
    const uint32_t must_have[5] = { 12u, 95u, 96u, 280u, 390u };
    std::vector<uint8_t> readback(kPageBytes);
    for (uint32_t pg : must_have) {
        const int32_t rf = pager.get_page_resident_frame(pg);
        assert(rf >= 4 && rf < 240);
        assert(MockGpuKvBase::cb_read_frame(&gpu, static_cast<uint32_t>(rf), readback.data(), kPageBytes));
        assert(readback == expected_frames[pg]);
        assert(gpu.cell_pos[static_cast<uint32_t>(rf) * kPageToks] == static_cast<int32_t>(pg * kPageToks));
    }

    // 4. Test mid-page multi-turn trim (`trim_from_pos` inside a resident pool frame!)
    //    Page 638 (`40,832 .. 40,895`) is resident in `[4..239]`; trim back to `40,852` (20 tokens into page 638).
    gpu.seq_rm_from(40852);
    assert(pager.trim_from_pos(&gpu, 40852));
    // Verify frames `0..239` remain 100% hole-free (all 64/64 cells occupied) and the 20 partial cells moved to frame 240!
    {
        int32_t sp0[kFrames]{};
        uint8_t scnt[kFrames]{};
        MockGpuKvBase::cb_scan_frames(&gpu, sp0, scnt);
        for (uint32_t f = 0u; f < 240u; ++f) {
            assert(scnt[f] == kPageToks);
        }
        assert(scnt[240] == 20u && sp0[240] == 40832);
    }

    // 5. Full 1,048,576-token (16,384-page) Quest Index Scale & Latency Test!
    //    Populate Quest index across all 16,384 pages (planting a deep 1M needle at page 15,900 = pos 1,017,600)
    //    using fast in-RAM ring (`hot_ram_ring_pages = 16384` skipped; instead test index + SSD/RAM at 2,048 pages
    //    AND direct 16,384-page Quest scan with a lightweight 1-layer 1M pager!).
    {
        MockGpuKvBase gpu_1m(1u);
        glimmer15::Glimmer1mTieredKvPager pager_1m;
        pager_1m.configure(
            1048576u, 16384u, /*n_global_layers=*/1u, kKRowBytes, kVRowBytes,
            ssd_dir, "scale1m", ops, /*hot_ram_ring_pages=*/16384u);

        std::vector<uint8_t> base_page(size_t(kPageToks) * (kKRowBytes + kVRowBytes), 0u);
        std::mt19937 srng(777u);
        std::normal_distribution<float> sdist(0.0f, 0.30f);
        float k_row[256];
        for (uint32_t t = 0u; t < kPageToks; ++t) {
            for (uint32_t d = 0u; d < 256u; ++d) k_row[d] = sdist(srng);
            encode_k_q8_row(k_row, base_page.data() + size_t(t) * (kKRowBytes + kVRowBytes));
        }
        std::vector<uint8_t> needle_1m_page = base_page;
        for (uint32_t d = 0u; d < 256u; ++d) k_row[d] = 8.0f * needle_dirs[0][d];
        encode_k_q8_row(k_row, needle_1m_page.data() + size_t(33u) * (kKRowBytes + kVRowBytes));

        // Stream all 16,384 pages (1,048,576 tokens!) in 1024-token (16-page) batches — verifying Plan 3 full 16-frame Frontier!
        std::vector<uint8_t> batch16(16u * base_page.size());
        for (uint32_t b = 0u; b < 16u; ++b) {
            std::memcpy(batch16.data() + b * base_page.size(), base_page.data(), base_page.size());
        }
        for (uint32_t g_base = 0u; g_base < 16384u; g_base += 16u) {
            const int32_t p0 = static_cast<int32_t>(g_base * 64u);
            assert(pager_1m.before_batch(&gpu_1m, p0, 1024u));
            if (g_base <= 15900u && 15900u < g_base + 16u) {
                std::vector<uint8_t> special = batch16;
                std::memcpy(
                    special.data() + size_t(15900u - g_base) * base_page.size(),
                    needle_1m_page.data(),
                    needle_1m_page.size());
                assert(gpu_1m.insert_tokens(p0, 1024u, special.data()));
            } else {
                assert(gpu_1m.insert_tokens(p0, 1024u, batch16.data()));
            }
        }
        assert(pager_1m.before_batch(&gpu_1m, 16383 * 64, 64u));
        assert(pager_1m.get_page_resident_frame(15900u) < 0); // Evicted past the 16K window!

        std::vector<float> q_1m(4u * 32u * 128u, 0.0f);
        for (uint32_t d = 0u; d < 128u; ++d) {
            q_1m[5u * 128u + d]  = needle_dirs[0][d];
            q_1m[21u * 128u + d] = needle_dirs[0][128u + d];
        }
        const uint32_t sw_1m = pager_1m.retrieve_and_swap_topk(&gpu_1m, 16384 * 64, q_1m.data(), 1u, 4u);
        assert(sw_1m > 0u);
        assert(pager_1m.get_page_resident_frame(15900u) >= 4);
        assert(pager_1m.get_page_resident_frame(15901u) >= 4); // Causal neighbor halo at >1M tokens!
        const auto st_1m = pager_1m.get_stats();
        assert(st_1m.active_archived_pages == 16384u);
        assert(st_1m.max_logical_pos_seen == 1048575);
        std::printf("OK_1M_PAGER swapped=%u ssd_writes=%llu ssd_reads=%llu quest_1m_us=%llu\n",
                    swapped,
                    static_cast<unsigned long long>(pager.get_stats().ssd_tier_writes),
                    static_cast<unsigned long long>(pager.get_stats().ssd_tier_reads),
                    static_cast<unsigned long long>(st_1m.quest_total_us));
    }

    // 6. Plan A3 + Plan B1-B3: Content-Addressable Persistent 1M NVMe KV Vault + `0444` Permission Adoption
    //    + Cold-Reboot ~1s Lazy Restore + Bit-Exact SWA / DFlash-2 / Quest Top-K Needle Retrieval!
    {
        glimmer15::Glimmer1mKvBackendOps v_ops = ops;
        v_ops.get_swa_size    = MockGpuKvBase::cb_get_swa_size;
        v_ops.read_swa_state  = MockGpuKvBase::cb_read_swa;
        v_ops.write_swa_state = MockGpuKvBase::cb_write_swa;

        constexpr uint32_t kDocPages  = 640u;  // 40,960 tokens
        constexpr uint32_t kCkptPages = 636u;  // 40,704 tokens (shared document prefix before trailing question!)
        std::vector<int32_t> doc_tokens(kDocPages * kPageToks);
        for (size_t i = 0u; i < doc_tokens.size(); ++i) {
            doc_tokens[i] = static_cast<int32_t>((i * 2654435761ull) % 200000ull);
        }
        std::vector<uint8_t> expected_swa(131072u);
        for (size_t i = 0u; i < expected_swa.size(); ++i) expected_swa[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        std::vector<uint8_t> expected_df2(4096u);
        for (size_t i = 0u; i < expected_df2.size(); ++i) expected_df2[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);

        // Session 1 (Cold Ingestion -> Background Async Vault Persist + Checkpoint Save):
        {
            MockGpuKvBase gpu_s1(kLayers);
            gpu_s1.swa_blob = expected_swa;
            glimmer15::Glimmer1mTieredKvPager pager_s1;
            pager_s1.configure(1048576u, 16384u, kLayers, kKRowBytes, kVRowBytes, ssd_dir, "vtest", v_ops, /*hot_ram_ring_pages=*/64u);

            std::vector<glimmer15::PageHash128> hashes_s1;
            glimmer15::Glimmer1mTieredKvPager::compute_page_hash_chain(doc_tokens.data(), doc_tokens.size(), hashes_s1);
            assert(hashes_s1.size() == kDocPages);
            pager_s1.set_prompt_page_hashes(hashes_s1.data(), hashes_s1.size());

            for (uint32_t g_base = 0u; g_base < kDocPages; g_base += 8u) {
                std::vector<uint8_t> chunk_inter;
                chunk_inter.reserve(8u * size_t(kPageToks) * kLayers * (kKRowBytes + kVRowBytes));
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    const uint32_t g = g_base + sub;
                    const float * ndir = nullptr;
                    for (int n = 0; n < 4; ++n) if (needle_pages[n] == g) ndir = needle_dirs[n];
                    build_page_interleaved(g, ndir, inter_buf, canon_buf);
                    chunk_inter.insert(chunk_inter.end(), inter_buf.begin(), inter_buf.end());
                }
                const int32_t p0 = static_cast<int32_t>(g_base * kPageToks);
                assert(pager_s1.before_batch(&gpu_s1, p0, 512u));
                assert(gpu_s1.insert_tokens(p0, 512u, chunk_inter.data()));
                if (g_base + 8u == 640u) {
                    // Item 1A: Save checkpoint asynchronously (`async_write = true`) at 636 pages (`40,704` tokens)
                    // so NVMe checkpoint persistence runs on `io_thread_` without blocking the caller!
                    assert(pager_s1.save_vault_checkpoint(
                        &gpu_s1, kCkptPages, expected_df2.data(), expected_df2.size(), /*async_write=*/true));
                }
            }
            const auto st_v1 = pager_s1.get_stats();
            assert(st_v1.async_io_jobs >= 632u);
            assert(st_v1.vault_page_saves >= kCkptPages);
            assert(st_v1.vault_ckpt_saves == 1u);
            assert(st_v1.vault_checkpoints == 1u);
            // Because Vault already persisted evicted pages asynchronously, duplicate `ssd_fd_` writes were skipped!
            assert(st_v1.ssd_tier_writes == 0u);
        }

        // Simulate `glimmer15_mgr --normalize-perms` making persistent Vault files read-only (`0444`) inside `0777` `ssd_dir`!
        assert(::chmod((ssd_dir + "/vault_1m_vtest_pages.bin").c_str(), 0444) == 0);
        assert(::chmod((ssd_dir + "/vault_1m_vtest_qidx.bin").c_str(), 0444) == 0);
        assert(::chmod((ssd_dir + "/vault_1m_vtest.idx").c_str(), 0444) == 0);

        // Session 2 (Brand-New Process After Cold PS5 Reboot + Brand-New Trailing Question on Pages 636..639!):
        {
            std::vector<int32_t> doc_q2 = doc_tokens;
            for (size_t i = size_t(kCkptPages) * kPageToks; i < doc_q2.size(); ++i) {
                doc_q2[i] = static_cast<int32_t>(190000 + (i % 997)); // Completely new user question!
            }

            MockGpuKvBase gpu_reboot(kLayers);
            glimmer15::Glimmer1mTieredKvPager pager_reboot;
            pager_reboot.configure(1048576u, 16384u, kLayers, kKRowBytes, kVRowBytes, ssd_dir, "vtest", v_ops, /*hot_ram_ring_pages=*/64u);
            assert(pager_reboot.get_stats().vault_checkpoints == 1u);
            assert(pager_reboot.get_stats().vault_indexed_pages >= kCkptPages);

            std::vector<glimmer15::PageHash128> hashes_q2;
            glimmer15::Glimmer1mTieredKvPager::compute_page_hash_chain(doc_q2.data(), doc_q2.size(), hashes_q2);
            pager_reboot.set_prompt_page_hashes(hashes_q2.data(), hashes_q2.size());

            std::vector<uint32_t> restorable;
            pager_reboot.query_vault_restorable_checkpoints(639u, restorable);
            assert(restorable.size() == 1u && restorable[0] == kCkptPages);

            std::vector<uint8_t> restored_df2;
            assert(pager_reboot.restore_vault_checkpoint(&gpu_reboot, kCkptPages, &restored_df2));
            assert(gpu_reboot.swa_blob == expected_swa);
            assert(gpu_reboot.last_swa_trim_pos == static_cast<int32_t>(kCkptPages * kPageToks));
            assert(restored_df2 == expected_df2);
            assert(pager_reboot.is_paging_active());

            // Verify `[0..239]` Resident Pool is 100% hole-free immediately after lazy restore
            {
                int32_t sp0[kFrames]{};
                uint8_t scnt[kFrames]{};
                MockGpuKvBase::cb_scan_frames(&gpu_reboot, sp0, scnt);
                for (uint32_t f = 0u; f < 240u; ++f) assert(scnt[f] == kPageToks);
                for (uint32_t f = 240u; f < kFrames; ++f) assert(scnt[f] == 0u);
            }

            // Append 4 new pages (`636..639`) of the new question and save a second checkpoint at `640` pages
            // (verifying `open_rw_adopt_0777` seamlessly adopts the `0444` files for R/W without losing any data!).
            for (uint32_t g = kCkptPages; g < kDocPages; ++g) {
                build_page_interleaved(g + 1000u, nullptr, inter_buf, canon_buf);
                const int32_t p0 = static_cast<int32_t>(g * kPageToks);
                assert(pager_reboot.before_batch(&gpu_reboot, p0, kPageToks));
                assert(gpu_reboot.insert_tokens(p0, kPageToks, inter_buf.data()));
            }
            assert(pager_reboot.save_vault_checkpoint(
                &gpu_reboot, kDocPages, expected_df2.data(), expected_df2.size(), /*async_write=*/true));

            // Run Quest Top-K retrieval against the lazy-restored Vault and verify all 4 needles + Neighbor Halo 96
            // are pulled on-demand from `vault_1m_vtest_pages.bin` and match BIT-FOR-BIT!
            const uint32_t sw_v = pager_reboot.retrieve_and_swap_topk(&gpu_reboot, kDocPages * kPageToks, q_cap.data(), kLayers, kQToks);
            assert(sw_v > 0u);
            for (uint32_t pg : must_have) {
                const int32_t rf = pager_reboot.get_page_resident_frame(pg);
                assert(rf >= 4 && rf < 240);
                assert(MockGpuKvBase::cb_read_frame(&gpu_reboot, static_cast<uint32_t>(rf), readback.data(), kPageBytes));
                assert(readback == expected_frames[pg]);
            }
            const auto st_v2 = pager_reboot.get_stats();
            assert(st_v2.vault_ckpt_hits == 1u);
            assert(st_v2.vault_last_restored_tokens == kCkptPages * kPageToks);
            std::printf("OK_1M_VAULT restored_toks=%u restore_us=%llu swapped=%u\n",
                        st_v2.vault_last_restored_tokens,
                        static_cast<unsigned long long>(st_v2.vault_last_restore_us),
                        sw_v);
        }
    }

    // 7. Plan 3: Head 4,096-Page (262,144-Token) GDDR6 Hot RAM KV Ring (`kHeadHotRamPages = 4096u`):
    //    Verify > 40K-token uncached ingestion + Quest Top-K retrieval hits 100% RAM (`0` NVMe SSD reads/writes)!
    {
        static_assert(glimmer15::Glimmer1mTieredKvPager::kHeadHotRamPages == 4096u, "Head Hot RAM Ring must be 4096 pages (256K tokens)");
        MockGpuKvBase gpu_h256k(kLayers);
        glimmer15::Glimmer1mTieredKvPager pager_h256k;
        pager_h256k.configure(
            1048576u, 16384u, kLayers, kKRowBytes, kVRowBytes,
            ssd_dir, "head", ops, glimmer15::Glimmer1mTieredKvPager::kHeadHotRamPages);
        assert(pager_h256k.is_enabled());
        assert(pager_h256k.get_stats().hot_ram_ring_pages == 4096u);

        for (uint32_t g_base = 0u; g_base < 640u; g_base += 8u) {
            std::vector<uint8_t> chunk_inter;
            chunk_inter.reserve(8u * size_t(kPageToks) * kLayers * (kKRowBytes + kVRowBytes));
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                const uint32_t g = g_base + sub;
                const float * ndir = nullptr;
                for (int n = 0; n < 4; ++n) if (needle_pages[n] == g) ndir = needle_dirs[n];
                build_page_interleaved(g, ndir, inter_buf, canon_buf);
                chunk_inter.insert(chunk_inter.end(), inter_buf.begin(), inter_buf.end());
            }
            const int32_t p0 = static_cast<int32_t>(g_base * kPageToks);
            assert(pager_h256k.before_batch(&gpu_h256k, p0, 512u));
            assert(gpu_h256k.insert_tokens(p0, 512u, chunk_inter.data()));
        }
        const uint32_t sw_h256k = pager_h256k.retrieve_and_swap_topk(&gpu_h256k, 640u * kPageToks, q_cap.data(), kLayers, kQToks);
        assert(sw_h256k > 0u);
        const auto st_h256k = pager_h256k.get_stats();
        assert(st_h256k.hot_ram_ring_pages == 4096u);
        assert(st_h256k.ram_tier_hits > 0u);
        assert(st_h256k.ssd_tier_writes == 0u);
        assert(st_h256k.ssd_tier_reads == 0u);
        for (uint32_t pg : must_have) {
            const int32_t rf = pager_h256k.get_page_resident_frame(pg);
            assert(rf >= 4 && rf < 240);
            assert(MockGpuKvBase::cb_read_frame(&gpu_h256k, static_cast<uint32_t>(rf), readback.data(), kPageBytes));
            assert(readback == expected_frames[pg]);
        }
        std::printf("OK_HEAD_256K_RAM_RING ram_hits=%llu ssd_writes=%llu ssd_reads=%llu\n",
                    static_cast<unsigned long long>(st_h256k.ram_tier_hits),
                    static_cast<unsigned long long>(st_h256k.ssd_tier_writes),
                    static_cast<unsigned long long>(st_h256k.ssd_tier_reads));
    }
    return 0;
}
"""


class TestGlimmer15TieredKv1m(unittest.TestCase):
    def test_cpp_1m_tiered_kv_nvme_and_quest_retrieval(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        cxx = shutil.which("clang++") or shutil.which("g++")
        self.assertIsNotNone(cxx, "No C++ compiler found for host unit test")

        with tempfile.TemporaryDirectory(prefix="glimmer15_kv1m_test_") as tmp:
            tmp_dir = Path(tmp)
            cpp_file = tmp_dir / "harness.cpp"
            bin_file = tmp_dir / "harness_bin"
            ssd_dir = tmp_dir / "nvme_tier"
            cpp_file.write_text(CPP_HARNESS, encoding="utf-8")

            env = dict(os.environ)
            env["HIP_VISIBLE_DEVICES"] = ""
            env["CUDA_VISIBLE_DEVICES"] = ""

            cmd = [
                cxx,
                "-std=c++17",
                "-O3",
                "-mavx2",
                "-mf16c",
                "-mfma",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                "-I",
                str(HEADER_PATH.parent),
                str(cpp_file),
                "-o",
                str(bin_file),
            ]
            comp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(comp.returncode, 0, f"Compile failed:\n{comp.stderr}")

            run = subprocess.run([str(bin_file), str(ssd_dir)], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, f"Harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")
            self.assertIn("OK_1M_PAGER", run.stdout)
            self.assertIn("OK_1M_VAULT", run.stdout)
            self.assertIn("OK_HEAD_256K_RAM_RING", run.stdout)


if __name__ == "__main__":
    unittest.main()
