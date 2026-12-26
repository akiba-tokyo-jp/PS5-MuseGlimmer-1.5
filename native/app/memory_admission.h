// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <limits>
#include <initializer_list>
#include <stdexcept>
#include <string>
namespace qwen_app {
inline std::uint64_t checked_memory_sum(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max()-a) throw std::overflow_error("Memory accounting overflow");
    return a+b;
}
struct ModelFootprint {
    std::uint64_t device_weights = 0, mapped_experts = 0, lazy_ple = 0, mapped_embeddings = 0;
    std::uint64_t skipped_mtp = 0, mapped_files = 0, largest_device_tensor = 0, tensors = 0;
    unsigned trunk_layers = 0;
    void tensor(const std::string & name, std::uint64_t bytes) {
        if (name.empty() || !bytes || !trunk_layers) throw std::invalid_argument("Invalid model footprint entry");
        ++tensors;
        if (name.rfind("blk.",0)==0) {
            const auto end=name.find('.',4); const auto text=name.substr(4,end-4);
            if(end==std::string::npos||text.empty()||text.find_first_not_of("0123456789")!=std::string::npos)
                throw std::invalid_argument("Invalid model layer name");
            if(std::stoull(text)>=trunk_layers) { skipped_mtp=checked_memory_sum(skipped_mtp,bytes);return; }
        }
        if(name=="per_layer_token_embd.weight") lazy_ple=checked_memory_sum(lazy_ple,bytes);
        else if(name=="token_embd.weight") mapped_embeddings=checked_memory_sum(mapped_embeddings,bytes);
        else if(name.find(".ffn_")!=std::string::npos && name.find("_exps.weight")!=std::string::npos)
            mapped_experts=checked_memory_sum(mapped_experts,bytes);
        else {
            device_weights=checked_memory_sum(device_weights,bytes);
            if(bytes>largest_device_tensor) largest_device_tensor=bytes;
        }
    }
};
struct MemoryObservation {
    std::uint64_t driver_free=0, direct_largest=0, flexible_available=0;
    // Conservative client limit: the backend's requested batching target is
    // reduced by its queried hard allocation/buffer limit. Require all aligned
    // tensors to fit so the upstream planner never emits an oversized buffer.
    std::uint64_t device_max_buffer=0, device_buffer_alignment=0;
};
struct MemoryBudget {
#if defined(GLIMMER15_NATIVE_TITLE)
    std::uint64_t expert_cache=0ull, context=512ull<<20, workspace=256ull<<20;
    std::uint64_t staging=128ull<<20, cpu_working=128ull<<20;
    std::uint64_t flexible_reserve=264ull<<20, platform_margin=256ull<<20, direct_reserve=768ull<<20;
#else
    std::uint64_t expert_cache=512ull<<20, context=1024ull<<20, workspace=512ull<<20;
    std::uint64_t staging=128ull<<20, cpu_working=128ull<<20;
    std::uint64_t flexible_reserve=256ull<<20, platform_margin=256ull<<20, direct_reserve=512ull<<20;
#endif
    std::uint64_t device_requirement(const ModelFootprint & model) const {
        auto bytes=model.device_weights;
        // Retain the former conservative Direct requirement in full for standalone 52L.
        // For Dual-PS5 split sub-models (<52L), scale fixed Direct margins proportionally.
#if defined(GLIMMER15_NATIVE_TITLE)
        if (model.trunk_layers > 0 && model.trunk_layers <= 12) {
            return checked_memory_sum(bytes, std::uint64_t(320ull << 20));
        }
        const std::uint64_t eff_platform_margin = (model.trunk_layers > 0 && model.trunk_layers < 52) ? std::uint64_t(128ull << 20) : platform_margin;
        const std::uint64_t eff_direct_reserve  = (model.trunk_layers > 0 && model.trunk_layers < 52) ? std::uint64_t(128ull << 20) : direct_reserve;
        for(auto value:{expert_cache,context,workspace,staging,cpu_working,eff_platform_margin,eff_direct_reserve}) bytes=checked_memory_sum(bytes,value);
#else
        for(auto value:{expert_cache,context,workspace,staging,cpu_working,platform_margin,direct_reserve}) bytes=checked_memory_sum(bytes,value);
#endif
        return bytes;
    }
    std::uint64_t post_load_requirement(unsigned trunk_layers = 52) const {
#if defined(GLIMMER15_NATIVE_TITLE)
        if (trunk_layers > 0 && trunk_layers <= 12) {
            return std::uint64_t(160ull << 20);
        }
#else
        (void)trunk_layers;
#endif
        return checked_memory_sum(context, checked_memory_sum(workspace, checked_memory_sum(staging, direct_reserve)));
    }
    void admit(const ModelFootprint & model,const MemoryObservation & observed) const {
#if defined(GLIMMER15_NATIVE_TITLE)
        if(!model.device_weights||model.mapped_experts!=0||model.lazy_ple!=0||!model.mapped_embeddings||
           !model.mapped_files||model.mapped_files>(512ull<<30))
            throw std::runtime_error("Complete Muse Glimmer 1.5 Profile B dense model footprint is required before loading");
#else
        if(!model.device_weights||!model.mapped_experts||!model.lazy_ple||!model.mapped_embeddings||
           !model.mapped_files||model.mapped_files>(512ull<<30))
            throw std::runtime_error("Complete original model footprint is required before loading");
#endif
        if(!observed.driver_free||!observed.direct_largest||!observed.flexible_available||!observed.device_max_buffer||
           !observed.device_buffer_alignment||observed.device_buffer_alignment>65536||
           (observed.device_buffer_alignment&(observed.device_buffer_alignment-1)))
            throw std::runtime_error("Fresh driver, Direct and qualified Flexible observations are required");
        const auto aligned_largest=checked_memory_sum(model.largest_device_tensor,
            observed.device_buffer_alignment-1)&~(observed.device_buffer_alignment-1);
        if(aligned_largest>observed.device_max_buffer)
            throw std::runtime_error("A resident model tensor exceeds the device buffer limit");
        const auto needed=device_requirement(model);
        if(needed>observed.driver_free||needed>observed.direct_largest||
           flexible_reserve>observed.flexible_available)
            throw std::runtime_error("Observed shared-memory headroom cannot admit the original model");
    }
};
}
