// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if (defined(__PROSPERO__) || defined(__ORBIS__) || __has_include(<ps5platform/kernel.h>)) && (defined(__unix__) || defined(__FreeBSD__))
#define QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP 1
#include <ps5platform/kernel.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#define QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP 0
#endif

namespace qwen_app {
// Reader-local lifetime seals the source generation. File identities are still
// checked by the reader on every access; no scratch pointer is retained here.
class ImmutableRowCache {
#if defined(GLIMMER15_NATIVE_TITLE)
    template <unsigned Bytes, unsigned PrimarySets, unsigned FallbackSets, unsigned Ways = 4, unsigned SuperSets = PrimarySets>
#elif defined(QWEN4_NATIVE_TITLE)
    template <unsigned Bytes, unsigned PrimarySets, unsigned FallbackSets, unsigned Ways = 4, unsigned SuperSets = PrimarySets>
#endif
#if defined(QWEN4_NATIVE_TITLE) || defined(GLIMMER15_NATIVE_TITLE)
    struct SetBank {
        static_assert(SuperSets >= PrimarySets && (SuperSets & (SuperSets - 1)) == 0, "Power-of-two super set count required");
        static_assert(PrimarySets > 0 && (PrimarySets & (PrimarySets - 1)) == 0, "Power-of-two primary set count required");
        static_assert(FallbackSets > 0 && (FallbackSets & (FallbackSets - 1)) == 0, "Power-of-two fallback set count required");
        static_assert(Ways >= 1 && Ways <= 8, "Bounded set associativity required");
        struct Row {
            std::uint64_t offset = 0;
            std::uint64_t tick = 0;
            std::size_t file = 0;
            bool valid = false;
            alignas(16) std::array<unsigned char, Bytes> data{};
        };
        struct Set {
            std::array<Row, Ways> ways{};
        };

#if QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
        Set * sets_ptr = nullptr;
        std::size_t active_sets = 0;
        std::size_t mapped_bytes = 0;
        bool heap_fallback = false;
        std::vector<Set> fallback_vec;

        SetBank() = default;
        ~SetBank() {
            if (sets_ptr && mapped_bytes && !heap_fallback) {
                (void)::munmap(sets_ptr, mapped_bytes);
            }
            sets_ptr = nullptr;
            active_sets = 0;
            mapped_bytes = 0;
        }
        SetBank(const SetBank &) = delete;
        SetBank & operator=(const SetBank &) = delete;

        void ensure_allocated() {
            if (sets_ptr) return;
            constexpr std::size_t kFlexReserveFloor = 312ull << 20; // >= 264 MiB OS reserve + 48 MiB safety margin
            std::size_t flex_avail = 0;
            const bool have_flex = (sceKernelAvailableFlexibleMemorySize(&flex_avail) == 0);
            for (const std::size_t cand_sets : { std::size_t(SuperSets), std::size_t(PrimarySets), std::size_t(FallbackSets) }) {
                const std::size_t raw_bytes = cand_sets * sizeof(Set);
                const std::size_t aligned_bytes = (raw_bytes + 16383ull) & ~std::size_t(16383ull);
                if (have_flex && flex_avail >= aligned_bytes + kFlexReserveFloor) {
                    void * p = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                    if (p != MAP_FAILED && p != nullptr) {
                        std::memset(p, 0, aligned_bytes);
                        sets_ptr = static_cast<Set *>(p);
                        active_sets = cand_sets;
                        mapped_bytes = aligned_bytes;
                        heap_fallback = false;
                        return;
                    }
                }
            }
            fallback_vec.resize(FallbackSets);
            sets_ptr = fallback_vec.data();
            active_sets = FallbackSets;
            mapped_bytes = 0;
            heap_fallback = true;
        }
#else
        std::vector<Set> sets_vec;
        Set * sets_ptr = nullptr;
        std::size_t active_sets = 0;

        SetBank() = default;
        void ensure_allocated() {
            if (!sets_ptr) {
                sets_vec.resize(PrimarySets);
                sets_ptr = sets_vec.data();
                active_sets = PrimarySets;
            }
        }
#endif

        static std::size_t index(std::size_t file, std::uint64_t offset, std::size_t set_count) noexcept {
            std::uint64_t h = (offset >> 8) ^ (static_cast<std::uint64_t>(file) * 0x9E3779B97F4A7C15ULL);
            h ^= h >> 30;
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 27;
            h *= 0x94D049BB133111EBULL;
            h ^= h >> 31;
            return static_cast<std::size_t>(h & (set_count - 1u));
        }
        bool contains_readonly(std::size_t file, std::uint64_t offset) const noexcept {
            if (!sets_ptr || active_sets == 0) return false;
            const auto & s = sets_ptr[index(file, offset, active_sets)];
            for (const auto & r : s.ways) {
                if (r.valid && r.file == file && r.offset == offset) {
                    return true;
                }
            }
            return false;
        }
        const void * get(std::size_t file, std::uint64_t offset, std::uint64_t tick) noexcept {
            if (!sets_ptr || active_sets == 0) return nullptr;
            auto & s = sets_ptr[index(file, offset, active_sets)];
            for (auto & r : s.ways) {
                if (r.valid && r.file == file && r.offset == offset) {
                    r.tick = tick;
                    return r.data.data();
                }
            }
            return nullptr;
        }
        void put(std::size_t file, std::uint64_t offset, std::size_t bytes, const void * data, std::uint64_t tick) {
            ensure_allocated();
            auto & s = sets_ptr[index(file, offset, active_sets)];
            Row * victim = &s.ways[0];
            for (auto & r : s.ways) {
                if (r.valid && r.file == file && r.offset == offset) {
                    victim = &r;
                    break;
                }
                if (!r.valid) {
                    victim = &r;
                    break;
                }
                if (r.tick < victim->tick) {
                    victim = &r;
                }
            }
            if (bytes < Bytes) {
                std::memset(victim->data.data() + bytes, 0, Bytes - bytes);
            }
            std::memcpy(victim->data.data(), data, bytes);
            victim->file = file;
            victim->offset = offset;
            victim->tick = tick;
            victim->valid = true;
        }
        void clear() noexcept {
            if (!sets_ptr) return;
            for (std::size_t i = 0; i < active_sets; ++i) {
                for (auto & r : sets_ptr[i].ways) {
                    r.valid = false;
                }
            }
        }
    };
#if defined(GLIMMER15_NATIVE_TITLE)
    SetBank<16, 1, 1, 1, 1> ple_;
    SetBank<7168, 1024, 128, 4, 1024> embedding_;
    SetBank<13312, 256, 32, 4, 256> embedding_bf16_;
#if QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
    struct DirectFileMirror {
        unsigned char * ptr         = nullptr;
        std::int64_t    phys        = -1;
        std::size_t     alloc_bytes = 0;
        std::uint64_t   valid_bytes = 0;
        std::size_t     file        = SIZE_MAX;
        bool            attempted   = false;

        DirectFileMirror() = default;
        ~DirectFileMirror() { release(); }
        DirectFileMirror(const DirectFileMirror &) = delete;
        DirectFileMirror & operator=(const DirectFileMirror &) = delete;

        void release() noexcept {
            if (ptr && alloc_bytes > 0) {
                (void)sceKernelMunmap(ptr, alloc_bytes);
            }
            if (phys >= 0 && alloc_bytes > 0) {
                (void)sceKernelReleaseDirectMemory(phys, alloc_bytes);
            }
            ptr         = nullptr;
            phys        = -1;
            alloc_bytes = 0;
            valid_bytes = 0;
            file        = SIZE_MAX;
        }
    } direct_mirror_;
#endif
#else
    SetBank<320, 16384, 1024, 4, 32768> ple_;
    SetBank<5120, 1024, 128, 4, 1024> embedding_;
#endif
#else
    template<unsigned Bytes,unsigned Count>struct Bank {
        struct Row {std::uint64_t offset=0,tick=0;std::size_t file=0;bool valid=false;alignas(16)std::array<unsigned char,Bytes> data{};};
        std::array<Row,Count> rows{};
        const void*get(std::size_t file,std::uint64_t offset,std::uint64_t tick){
            for(auto&r:rows)if(r.valid&&r.file==file&&r.offset==offset){r.tick=tick;return r.data.data();}return nullptr;
        }
        void put(std::size_t file,std::uint64_t offset,const void*data,std::uint64_t tick){
            Row*victim=&rows[0];for(auto&r:rows){if(r.valid&&r.file==file&&r.offset==offset){victim=&r;break;}
                if(!r.valid){victim=&r;break;}if(r.tick<victim->tick)victim=&r;}
            std::memcpy(victim->data.data(),data,Bytes);victim->file=file;victim->offset=offset;victim->tick=tick;victim->valid=true;
        }
        void clear(){for(auto&r:rows)r.valid=false;}
    };
    Bank<320,1024> ple_;Bank<5120,32> embedding_;
#endif
    std::uint64_t tick_=0,hits_=0,misses_=0;
#if defined(GLIMMER15_NATIVE_TITLE)
    static constexpr bool is_ple_row(std::size_t) noexcept { return false; }
    static constexpr bool is_emb_row(std::size_t bytes) noexcept { return bytes == 7072 || bytes == 7168; }
    static constexpr bool is_emb_bf16_row(std::size_t bytes) noexcept { return bytes == 13312; }
#else
    static constexpr bool is_ple_row(std::size_t bytes) noexcept { return bytes == 256 || bytes == 320; }
    static constexpr bool is_emb_row(std::size_t bytes) noexcept { return bytes == 4096 || bytes == 5120; }
    static constexpr bool is_emb_bf16_row(std::size_t) noexcept { return false; }
#endif
public:
#if defined(GLIMMER15_NATIVE_TITLE)
    static constexpr std::size_t ple_capacity = 0ull;
    static constexpr std::size_t embedding_capacity = 1024ull * 4ull;
    static constexpr std::size_t payload_bytes = 7168ull * embedding_capacity;
#elif defined(QWEN4_NATIVE_TITLE)
    static constexpr std::size_t ple_capacity = 16384ull * 4ull;
    static constexpr std::size_t embedding_capacity = 1024ull * 4ull;
    static constexpr std::size_t payload_bytes = 320ull * ple_capacity + 5120ull * embedding_capacity;
#else
    static constexpr std::size_t ple_capacity = 1024ull;
    static constexpr std::size_t embedding_capacity = 32ull;
    static constexpr std::size_t payload_bytes = 320 * 1024 + 5120 * 32;
#endif
    bool direct_mirror_attempted() const noexcept {
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
        return direct_mirror_.attempted;
#else
        return true;
#endif
    }

    bool try_preload_direct_file(std::size_t file, std::uint64_t file_bytes, int fd) noexcept {
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
        if (direct_mirror_.attempted) return direct_mirror_.ptr != nullptr;
        direct_mirror_.attempted = true;
        if (fd < 0 || file_bytes < (64ull << 20) || file_bytes > (2048ull << 20)) return false;

        const auto pool = sceKernelGetDirectMemorySize();
        if (pool <= 0) return false;
        std::int64_t largest_start = -1;
        std::size_t  largest_avail = 0;
        if (sceKernelAvailableDirectMemorySize(
                0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &largest_start, &largest_avail) != 0 ||
            largest_avail < (128ull << 20)) {
            return false;
        }
        struct Span { std::int64_t lo, hi; };
        Span stk[64];
        int sp = 0;
        stk[sp++] = { 0, pool };
        std::uint64_t total_avail = 0;
        int iters = 0;
        while (sp > 0 && iters++ < 128) {
            const Span cur = stk[--sp];
            if (cur.hi - cur.lo < std::int64_t(PS5_KERNEL_DIRECT_ALIGNMENT)) continue;
            std::int64_t st = -1;
            std::size_t  av = 0;
            if (sceKernelAvailableDirectMemorySize(
                    cur.lo, cur.hi, PS5_KERNEL_DIRECT_ALIGNMENT, &st, &av) != 0 ||
                av == 0 || st < cur.lo) {
                continue;
            }
            total_avail += av;
            const std::int64_t ed = st + static_cast<std::int64_t>(av);
            if (st > cur.lo && sp < 64) stk[sp++] = { cur.lo, st };
            if (ed < cur.hi && sp < 64) stk[sp++] = { ed, cur.hi };
        }

        // Preserve >= 1,344 MiB free Direct RAM (>= 1,024 MiB OS hard reserve + 320 MiB Prefix KV Cache headroom):
        //   - Single-PS5 52L (~1,213 MiB free): allocates 0 B (100% untouched).
        //   - Dual-PS5 28L Head (~3,632 MiB free): mirrors 100% of 1.33 GiB token_embd.weight -> 0 B runtime SSD I/O!
        //   - Dual-PS5 24L Tail (~2,010 MiB free): mirrors ~666 MiB (~98.7K most frequent BPE rows) + Flexible SetBank fallback!
        constexpr std::uint64_t kDirectReserveFloor = 1344ull << 20;
        constexpr std::uint64_t kGran = 2ull << 20;
        if (total_avail <= kDirectReserveFloor + (128ull << 20)) return false;

        const std::uint64_t budget = total_avail - kDirectReserveFloor;
        const std::uint64_t full_aligned = ((file_bytes + kGran - 1ull) / kGran) * kGran;
        std::size_t alloc_b = 0;
        std::uint64_t target_b = 0;
        if (budget >= full_aligned && largest_avail >= full_aligned) {
            alloc_b  = static_cast<std::size_t>(full_aligned);
            target_b = file_bytes;
        } else {
            const std::uint64_t cap = std::min<std::uint64_t>(budget, largest_avail) & ~(kGran - 1ull);
            if (cap < (128ull << 20)) return false;
            alloc_b  = static_cast<std::size_t>(cap);
            target_b = cap;
        }

        std::int64_t phys = -1;
        if (sceKernelAllocateDirectMemory(
                0, pool, alloc_b, PS5_KERNEL_DIRECT_ALIGNMENT,
                PS5_KERNEL_DIRECT_TYPE_CPU, &phys) != 0 || phys < 0) {
            return false;
        }
        // Map inside `[PS5_AI_DATA_VA_BASE, 0x7d80000000)` (`[0x7d00000000, 0x7d80000000)`) so CPU Direct-RAM
        // embedding mirrors never consume RADV's `< 4 GiB` 32-bit shader register-table window or `[0x4000000000, 0x7d00000000)` BO region!
        void * addr = reinterpret_cast<void *>(std::uintptr_t(0x7d00000000ull));
        if (sceKernelMapDirectMemory(
                &addr, alloc_b,
                PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                0, phys, PS5_KERNEL_DIRECT_ALIGNMENT) != 0 || !addr) {
            addr = reinterpret_cast<void *>(std::uintptr_t(0x7d60000000ull));
            if (sceKernelMapDirectMemory(
                    &addr, alloc_b,
                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                    0, phys, PS5_KERNEL_DIRECT_ALIGNMENT) != 0 || !addr) {
                (void)sceKernelReleaseDirectMemory(phys, alloc_b);
                return false;
            }
        }
        auto * dst = static_cast<unsigned char *>(addr);
        constexpr std::size_t kChunk = 4ull << 20;
        std::uint64_t done = 0;
        while (done < target_b) {
            const std::uint64_t rem = target_b - done;
            const std::size_t req_len = (rem >= kChunk)
                ? kChunk
                : static_cast<std::size_t>((rem + 16383ull) & ~16383ull);
            const ssize_t got = ::pread(fd, dst + done, req_len, static_cast<off_t>(done));
            const std::uint64_t min_need = std::min<std::uint64_t>(rem, file_bytes - done);
            if (got <= 0 || static_cast<std::uint64_t>(got) < std::min<std::uint64_t>(req_len, min_need)) {
                (void)sceKernelMunmap(addr, alloc_b);
                (void)sceKernelReleaseDirectMemory(phys, alloc_b);
                return false;
            }
            done += static_cast<std::uint64_t>(got);
        }
        direct_mirror_.ptr         = dst;
        direct_mirror_.phys        = phys;
        direct_mirror_.alloc_bytes = alloc_b;
        direct_mirror_.valid_bytes = target_b;
        direct_mirror_.file        = file;
        return true;
#else
        (void)file; (void)file_bytes; (void)fd;
        return false;
#endif
    }

    bool contains_readonly(std::size_t file, std::uint64_t offset, std::size_t bytes) const noexcept {
#if defined(GLIMMER15_NATIVE_TITLE)
#if QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
        if (is_emb_row(bytes) && direct_mirror_.ptr && direct_mirror_.file == file &&
            offset <= direct_mirror_.valid_bytes && bytes <= direct_mirror_.valid_bytes - offset) {
            return true;
        }
#endif
        return is_emb_row(bytes) ? embedding_.contains_readonly(file, offset)
             : is_emb_bf16_row(bytes) ? embedding_bf16_.contains_readonly(file, offset)
             : false;
#elif defined(QWEN4_NATIVE_TITLE)
        return is_ple_row(bytes) ? ple_.contains_readonly(file, offset)
             : is_emb_row(bytes) ? embedding_.contains_readonly(file, offset)
             : false;
#else
        (void)file; (void)offset; (void)bytes;
        return false;
#endif
    }
    const void*get(std::size_t file,std::uint64_t offset,std::size_t bytes){
#if defined(GLIMMER15_NATIVE_TITLE)
#if QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
        if(is_emb_row(bytes)&&direct_mirror_.ptr&&direct_mirror_.file==file&&
           offset<=direct_mirror_.valid_bytes&&bytes<=direct_mirror_.valid_bytes-offset){
            ++hits_;
            return direct_mirror_.ptr+offset;
        }
#endif
        const void*p=is_emb_row(bytes)?embedding_.get(file,offset,++tick_):is_emb_bf16_row(bytes)?embedding_bf16_.get(file,offset,++tick_):nullptr;
#else
        const void*p=is_ple_row(bytes)?ple_.get(file,offset,++tick_):is_emb_row(bytes)?embedding_.get(file,offset,++tick_):nullptr;
#endif
        p?++hits_:++misses_;return p;
    }
    void put(std::size_t file,std::uint64_t offset,std::size_t bytes,const void*data){
        if(!data)throw std::invalid_argument("Completed owned row required");
        if(is_ple_row(bytes)){
#if defined(QWEN4_NATIVE_TITLE) || defined(GLIMMER15_NATIVE_TITLE)
            ple_.put(file,offset,bytes,data,++tick_);
#else
            Row_copy(ple_,file,offset,bytes,data,++tick_);
#endif
        }else if(is_emb_row(bytes)){
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
            if(direct_mirror_.ptr&&direct_mirror_.file==file&&
               offset<=direct_mirror_.valid_bytes&&bytes<=direct_mirror_.valid_bytes-offset){
                return;
            }
#endif
#if defined(QWEN4_NATIVE_TITLE) || defined(GLIMMER15_NATIVE_TITLE)
            embedding_.put(file,offset,bytes,data,++tick_);
#else
            Row_copy(embedding_,file,offset,bytes,data,++tick_);
#endif
#if defined(GLIMMER15_NATIVE_TITLE)
        }else if(is_emb_bf16_row(bytes)){
            embedding_bf16_.put(file,offset,bytes,data,++tick_);
#endif
        }else throw std::invalid_argument("Unsupported immutable row size");
    }
#if !defined(QWEN4_NATIVE_TITLE) && !defined(GLIMMER15_NATIVE_TITLE)
private:
    template<class B> static void Row_copy(B&bank,std::size_t file,std::uint64_t offset,std::size_t bytes,const void*data,std::uint64_t tick){
        alignas(16) unsigned char tmp[sizeof(bank.rows[0].data)]{};
        std::memcpy(tmp,data,bytes);
        bank.put(file,offset,tmp,tick);
    }
#endif
public:
    void clear(){
        ple_.clear();embedding_.clear();
#if defined(GLIMMER15_NATIVE_TITLE)
        embedding_bf16_.clear();
#endif
        tick_=0;
    }
    std::array<std::uint64_t,2>stats()const{return {hits_,misses_};}
};
}
