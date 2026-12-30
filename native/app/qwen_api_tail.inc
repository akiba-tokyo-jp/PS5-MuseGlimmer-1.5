// SPDX-License-Identifier: MIT
        // === PS5 Qwen OpenAI-Compatible API Server (Persistent Cache & Multi-Slot Turn-End Prefix Reuse) ===
        const auto * chat_template_ptr = llama_model_chat_template(model, nullptr);
        if (!chat_template_ptr || !*chat_template_ptr) {
            throw std::runtime_error("Original chat template required");
        }
        const std::string chat_template_str(chat_template_ptr);
        qwen_native_driver_complete();
        resident_sample("original_model_context_completed");
        qwen_native_stage("openai_api_model_ready");

#if defined(GLIMMER15_NATIVE_TITLE)
        std::string api_model_id = "muse-glimmer-1.5-30b";
        std::string api_bind = "0.0.0.0";
        int api_port = startup.port > 0 ? startup.port : 8088;
        const std::string qwen_default_runtime_dir = "/app0/glimmer15-runtime";
#elif defined(QWEN4_NATIVE_TITLE)
        std::string api_model_id = "qwen4-35b-a3b";
        std::string api_bind = "0.0.0.0";
        int api_port = startup.port > 0 ? startup.port : 8087;
        const std::string qwen_default_runtime_dir = "/app0/qwen4-runtime";
#else
        std::string api_model_id = "qwen3.8-flash-next";
        std::string api_bind = "0.0.0.0";
        int api_port = startup.port > 0 ? startup.port : 8086;
        const std::string qwen_default_runtime_dir = "/app0/qwen-runtime";
#endif
        bool qwen_p3_ssd_prefix_enabled = true;
        bool qwen_p4_prewarm_enabled = true;
        bool qwen4_mtp_speculative_enabled = true;
        std::string qwen_default_reasoning_effort;
        std::string qwen4_custom_bundles_dir;
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        glimmer15_dual::DualPipelineConfig glimmer15_dual_cfg{};
#endif
        const std::string qwen_active_runtime_dir =
            qwen_runtime_dir.empty() ? qwen_default_runtime_dir : qwen_runtime_dir;
        const std::string qwen_p3_ssd_prefix_dir = qwen_active_runtime_dir + "/prefix-cache";
        const std::string qwen_p4_residency_path = qwen_active_runtime_dir + "/moe-residency.bin";
        const std::string qwen_p4_coact_path = qwen_active_runtime_dir + "/moe-coact.bin";
        try {
            std::ifstream app_cfg(cfg_arg);
            if (app_cfg) {
                auto cfg_j = Json::parse(app_cfg);
                if (cfg_j.contains("model_id") && cfg_j.at("model_id").is_string()) {
                    api_model_id = cfg_j.at("model_id").get<std::string>();
                }
                if (cfg_j.contains("bind_address") && cfg_j.at("bind_address").is_string()) {
                    api_bind = cfg_j.at("bind_address").get<std::string>();
                }
                if (cfg_j.contains("prefix_cache_ssd_enabled") && cfg_j.at("prefix_cache_ssd_enabled").is_boolean()) {
                    qwen_p3_ssd_prefix_enabled = cfg_j.at("prefix_cache_ssd_enabled").get<bool>();
                }
                if (cfg_j.contains("expert_cache_prewarm_enabled") && cfg_j.at("expert_cache_prewarm_enabled").is_boolean()) {
                    qwen_p4_prewarm_enabled = cfg_j.at("expert_cache_prewarm_enabled").get<bool>();
                }
                if (cfg_j.contains("expert_bundles_dir") && cfg_j.at("expert_bundles_dir").is_string()) {
                    qwen4_custom_bundles_dir = cfg_j.at("expert_bundles_dir").get<std::string>();
                }
                if (cfg_j.contains("mtp_speculative_enabled") && cfg_j.at("mtp_speculative_enabled").is_boolean()) {
                    qwen4_mtp_speculative_enabled = cfg_j.at("mtp_speculative_enabled").get<bool>();
                }
                if (cfg_j.contains("default_reasoning_effort") && cfg_j.at("default_reasoning_effort").is_string()) {
                    qwen_default_reasoning_effort = cfg_j.at("default_reasoning_effort").get<std::string>();
                }
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (cfg_j.contains("pipeline_role") && cfg_j.at("pipeline_role").is_string()) {
                    glimmer15_dual_cfg.role = glimmer15_dual::parse_pipeline_role(
                        cfg_j.at("pipeline_role").get<std::string>());
                }
                if (cfg_j.contains("pipeline_rpc_port") && cfg_j.at("pipeline_rpc_port").is_number_integer()) {
                    const int rp = cfg_j.at("pipeline_rpc_port").get<int>();
                    if (rp > 0 && rp <= 65535) glimmer15_dual_cfg.rpc_port = rp;
                }
                if (cfg_j.contains("pipeline_peer_host") && cfg_j.at("pipeline_peer_host").is_string()) {
                    glimmer15_dual_cfg.peer_host = cfg_j.at("pipeline_peer_host").get<std::string>();
                }
                if (cfg_j.contains("pipeline_peer_port") && cfg_j.at("pipeline_peer_port").is_number_integer()) {
                    const int pp = cfg_j.at("pipeline_peer_port").get<int>();
                    if (pp > 0 && pp <= 65535) glimmer15_dual_cfg.peer_port = pp;
                }
                if (cfg_j.contains("dflash2_enabled") && cfg_j.at("dflash2_enabled").is_boolean()) {
                    glimmer15_dual_cfg.dflash2_enabled = cfg_j.at("dflash2_enabled").get<bool>();
                }
                if (cfg_j.contains("head_eagle1l_enabled") && cfg_j.at("head_eagle1l_enabled").is_boolean()) {
                    glimmer15_dual_cfg.head_eagle1l_enabled = cfg_j.at("head_eagle1l_enabled").get<bool>();
                }
                if (cfg_j.contains("dflash2_block_tokens") && cfg_j.at("dflash2_block_tokens").is_number_unsigned()) {
                    const std::uint32_t bt = cfg_j.at("dflash2_block_tokens").get<std::uint32_t>();
                    if (bt >= 2u && bt <= 16u) glimmer15_dual_cfg.dflash2_block_tokens = bt;
                }
                if (cfg_j.contains("dflash2_p_min") && cfg_j.at("dflash2_p_min").is_number()) {
                    const float pm = cfg_j.at("dflash2_p_min").get<float>();
                    if (pm >= 0.0f && pm <= 0.95f) glimmer15_dual_cfg.dflash2_p_min = pm;
                }
                if (cfg_j.contains("dflash2_bundle_path") && cfg_j.at("dflash2_bundle_path").is_string()) {
                    glimmer15_dual_cfg.dflash2_bundle_path = cfg_j.at("dflash2_bundle_path").get<std::string>();
                }
                if (cfg_j.contains("kv_vault_max_mib") && cfg_j.at("kv_vault_max_mib").is_number_unsigned()) {
                    const std::uint64_t vmib = cfg_j.at("kv_vault_max_mib").get<std::uint64_t>();
                    if (vmib >= 64ull && vmib <= 7168ull) {
                        glimmer15_dual_cfg.kv_vault_max_bytes = (vmib << 20);
                    }
                }
                if (cfg_j.contains("kv_vault_min_free_flex_mib") && cfg_j.at("kv_vault_min_free_flex_mib").is_number_unsigned()) {
                    const std::uint64_t fmib = cfg_j.at("kv_vault_min_free_flex_mib").get<std::uint64_t>();
                    if (fmib >= 512ull && fmib <= 4096ull) {
                        glimmer15_dual_cfg.kv_vault_min_free_flex_bytes = (fmib << 20);
                    }
                }
                qwen_api_opt::g_glim_local_dflash2_enabled.store(
                    glimmer15_dual_cfg.dflash2_enabled, std::memory_order_relaxed);
                qwen_api_opt::g_glim_local_dflash2_block_tokens.store(
                    glimmer15_dual_cfg.dflash2_block_tokens, std::memory_order_relaxed);
                qwen_api_opt::g_glim_local_dflash2_p_min.store(
                    glimmer15_dual_cfg.dflash2_p_min, std::memory_order_relaxed);
#endif
            }
        } catch (...) {}

#if defined(QWEN4_NATIVE_TITLE)
        struct Qwen4DirectBundleFdOwner {
            std::array<int, 41> fds;
            std::array<int, 41> shadow_fds;
            std::uint32_t opened_count = 0;
            std::uint32_t shadow_opened_count = 0;
            Qwen4DirectBundleFdOwner() noexcept {
                fds.fill(-1);
                shadow_fds.fill(-1);
            }
            ~Qwen4DirectBundleFdOwner() {
                for (unsigned il = 0; il < 41u; ++il) {
                    if (shadow_fds[il] >= 0) {
                        qwen_register_shadow_bundle_fd(il, -1);
                        (void)close(shadow_fds[il]);
                        shadow_fds[il] = -1;
                    }
                    if (fds[il] >= 0) {
                        (void)close(fds[il]);
                        fds[il] = -1;
                    }
                }
            }
            void open_from_candidates(const std::vector<std::string> & dirs) noexcept {
                for (const auto & dir : dirs) {
                    if (dir.empty()) continue;
                    std::uint32_t got = 0;
                    std::uint32_t sgot = 0;
                    for (unsigned il = 0; il < 41u; ++il) {
                        char rel[32];
                        std::snprintf(rel, sizeof(rel), "/part-%03u.bin", il);
                        const std::string p = dir + rel;
                        if (fds[il] >= 0) {
                            ++got;
                        } else {
                            int fd = open(p.c_str(), O_RDONLY | O_DIRECT);
                            if (fd >= 0) {
                                fds[il] = fd;
                                ++got;
                            }
                        }
                        if (fds[il] >= 0) {
                            if (shadow_fds[il] >= 0) {
                                ++sgot;
                            } else {
                                int sfd = open(p.c_str(), O_RDONLY | O_DIRECT);
                                if (sfd >= 0) {
                                    shadow_fds[il] = sfd;
                                    qwen_register_shadow_bundle_fd(il, sfd);
                                    ++sgot;
                                }
                            }
                        }
                    }
                    if (got > opened_count) opened_count = got;
                    if (sgot > shadow_opened_count) shadow_opened_count = sgot;
                    if (opened_count >= 40u) break;
                }
            }
        } qwen4_bundle_fds;
        {
            std::vector<std::string> bundle_candidates;
            if (!qwen4_custom_bundles_dir.empty()) bundle_candidates.push_back(qwen4_custom_bundles_dir);
            bundle_candidates.push_back(model_directory + "/expert-bundles");
            bundle_candidates.push_back(model_directory + "/qwen4-expert-bundles");
            bundle_candidates.push_back(qwen_active_runtime_dir + "/expert-bundles");
            bundle_candidates.push_back(qwen_active_runtime_dir + "/qwen4-expert-bundles");
            qwen4_bundle_fds.open_from_candidates(bundle_candidates);
        }
#endif

        const std::uint32_t n_ctx_live = llama_n_ctx(context);
        std::uint64_t req_ordinal = 0;
        bool engine_initialized = false;
        bool first_request_pending = true;
        qwen_app::PrefixCacheHelper prefix_cache;
        qwen_api_opt::MtpSpeculativeDecoder mtp_decoder;
#if defined(GLIMMER15_NATIVE_TITLE)
        const std::int32_t glimmer15_n_layers_live = model ? llama_model_n_layer(model) : 52;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Standalone) {
            if (glimmer15_n_layers_live >= 4 && glimmer15_n_layers_live <= 48) {
                glimmer15_dual_cfg.role = !glimmer15_dual_cfg.peer_host.empty()
                    ? glimmer15_dual::PipelineRole::Head
                    : glimmer15_dual::PipelineRole::Tail;
            }
        }
        glimmer15_dual::DualPipelineClient glimmer15_dual_client;
        glimmer15_dual::RemoteKvVaultClient glimmer15_kv_vault_client;
        glimmer15_dual::AsyncLookaheadClient glimmer15_lookahead_client;
        std::atomic<std::uint64_t> tail_rpc_prefill_chunks{0};
        std::atomic<std::uint64_t> tail_rpc_decode_steps{0};
        std::atomic<std::uint64_t> tail_rpc_bytes_rx{0};
        std::atomic<std::uint64_t> tail_rpc_bytes_tx{0};
#endif
        const bool glimmer15_enable_prefix_ssd =
            qwen_p3_ssd_prefix_enabled
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            && (glimmer15_dual_cfg.role != glimmer15_dual::PipelineRole::Tail)
#endif
            ;
        prefix_cache.configure_ssd_store(
            qwen_p3_ssd_prefix_dir, glimmer15_enable_prefix_ssd, n_ctx_live, configured_prefill_tokens, true, qwen4_kv_q8_0, false, qwen4_kv_v_q4_0);
#if defined(__ELF__)
        if (qwen_context_kv_base_get_geometry != nullptr &&
            qwen_context_kv_base_scan_frames != nullptr &&
            qwen_context_kv_base_read_frame != nullptr &&
            qwen_context_kv_base_write_frame != nullptr &&
            qwen_context_kv_base_evict_frame != nullptr) {
            std::uint32_t phys_cells = 0u, glob_layers = 0u, k_row_b = 0u, v_row_b = 0u;
            if (qwen_context_kv_base_get_geometry(context, &phys_cells, &glob_layers, &k_row_b, &v_row_b)) {
                glimmer15::Glimmer1mKvBackendOps kv1m_ops{};
                kv1m_ops.read_frame            = qwen_context_kv_base_read_frame;
                kv1m_ops.write_frame           = qwen_context_kv_base_write_frame;
                kv1m_ops.evict_frame           = qwen_context_kv_base_evict_frame;
                kv1m_ops.scan_frames           = qwen_context_kv_base_scan_frames;
                kv1m_ops.compact_frontier_tail = qwen_context_kv_base_compact_frontier_tail;
                if (qwen_context_swa_seq_get_size != nullptr &&
                    qwen_context_swa_seq_get_data != nullptr &&
                    qwen_context_swa_seq_restore_and_trim != nullptr) {
                    kv1m_ops.get_swa_size = +[](void * vctx) -> std::size_t {
                        return qwen_context_swa_seq_get_size(static_cast<llama_context *>(vctx), 0);
                    };
                    kv1m_ops.read_swa_state = +[](void * vctx, void * dst, std::size_t cap) -> std::size_t {
                        return qwen_context_swa_seq_get_data(
                            static_cast<llama_context *>(vctx), static_cast<std::uint8_t *>(dst), cap, 0);
                    };
                    kv1m_ops.write_swa_state = +[](void * vctx, const void * src, std::size_t nbytes, std::int32_t trim_pos) -> bool {
                        qwen_api_opt::BatchedDeviceCopyGuard bcg;
                        return qwen_context_swa_seq_restore_and_trim(
                            static_cast<llama_context *>(vctx),
                            static_cast<const std::uint8_t *>(src),
                            nbytes,
                            0,
                            static_cast<llama_pos>(trim_pos));
                    };
                }
                const std::string role_tag =
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    glimmer15_dual::pipeline_role_name(glimmer15_dual_cfg.role);
#else
                    std::string("standalone");
#endif
                // Store 1M NVMe KV page file inside `prefix-cache` / `prefix-cache-tail`, which `glimmer15_mgr --normalize-perms`
                // permanently maintains at mode `0777` across redeployments so sandboxed `PPSA99195` always has R/W/unlink access.
                const std::string kv1m_base_dir =
                    !qwen_p3_ssd_prefix_dir.empty()
                        ? qwen_p3_ssd_prefix_dir
                        : ((!qwen_active_runtime_dir.empty() ? qwen_active_runtime_dir : std::string("/app0/glimmer15-runtime")) + "/prefix-cache");
                const std::string kv1m_dir = (role_tag == "tail") ? (kv1m_base_dir + "-tail") : kv1m_base_dir;
                const std::uint32_t kv1m_hot_ram_pages =
                    (role_tag == "head")
                        ? glimmer15::Glimmer1mTieredKvPager::kHeadHotRamPages
                        : glimmer15::Glimmer1mTieredKvPager::kDefaultHotRamPages;
                glimmer15::glimmer15_tiered_kv_1m().configure(
                    n_ctx_live, phys_cells, glob_layers, k_row_b, v_row_b, kv1m_dir, role_tag, kv1m_ops, kv1m_hot_ram_pages);
            }
        }
#endif
#elif defined(QWEN4_NATIVE_TITLE)
        prefix_cache.configure_ssd_store(
            qwen_p3_ssd_prefix_dir, qwen_p3_ssd_prefix_enabled, n_ctx_live, configured_prefill_tokens, false, qwen4_kv_q8_0, qwen4_multi_slot_32k);
#else
        prefix_cache.configure_ssd_store(
            qwen_p3_ssd_prefix_dir, qwen_p3_ssd_prefix_enabled, n_ctx_live, configured_prefill_tokens, false);
#endif

        {
            qwen_app_select_Q2_reader(1);
#if defined(QWEN4_NATIVE_TITLE) || defined(GLIMMER15_NATIVE_TITLE)
            qwen_app_select_Q2_bundle(false);
            qwen_app_select_Q2_normal_IO(0);
#else
            qwen_app_select_Q2_bundle(true);
            qwen_app_select_Q2_normal_IO(5);
            qwen_app_select_current_bundle(true);
            qwen_app_io_trial_select(true);
#endif
            qwen_app_complete_predictive_expert();

            qwen_native_driver_begin();
            engine.reset();
            qwen_native_driver_complete();
            qwen_app_configure_predictive_cache(false);

            qwen_native_driver_begin();
#if !defined(GLIMMER15_NATIVE_TITLE)
            qwen_app_select_Q2_probation(true);
            qwen_app_select_Q2_temporal(0);
#endif
            if (qwen_app_small_rows_select) qwen_app_small_rows_select(true);
            qwen_app_row_cache_select(true, true);
            qwen_app_protection_begin(true, true);
#if !defined(GLIMMER15_NATIVE_TITLE)
#if defined(QWEN4_NATIVE_TITLE)
            qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3456u);
#else
            qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3712u);
#endif
#endif
            llama_memory_clear(llama_get_memory(context), true);
#if !defined(GLIMMER15_NATIVE_TITLE)
            qwen_resident_cache_reset_stats reset_st{};
            qwen_app_reset_resident_expert_cache(&reset_st);
#endif
#if defined(GLIMMER15_NATIVE_TITLE)
            qwen_app_route_begin(0u);
#elif defined(QWEN4_NATIVE_TITLE)
            qwen_app_route_begin(5u);
#else
            qwen_app_route_begin(14);
#endif
            engine = std::make_unique<qwen_app::LlamaEngine>(model, context, prefill_tokens);
#if defined(GLIMMER15_NATIVE_TITLE)
            qwen_app::PrefixCacheHelper::set_engine_prefill_tokens(
                *engine,
                std::max<std::uint32_t>(
                    configured_prefill_tokens,
                    std::min<std::uint32_t>(512u, static_cast<std::uint32_t>(llama_n_batch(context)))));
#else
            qwen_app::PrefixCacheHelper::set_engine_prefill_tokens(
                *engine, std::max<std::uint32_t>(configured_prefill_tokens, 256u));
#endif
            // Omit per-token stage observer and coalesce driver idle/epoch-retire/journal-fsync boundaries
            // to once per HTTP request while preserving immediate fault retention on any inference exception.
            constexpr auto noop_gpu_boundary = +[]() noexcept {};
            engine->set_gpu_boundaries(noop_gpu_boundary, noop_gpu_boundary,
                                       qwen_native_driver_retain, nullptr);
            if (qwen_p4_prewarm_enabled && qwen_app_moe_prewarm_residency) {
                (void)qwen_app_moe_prewarm_residency(qwen_p4_residency_path.c_str());
            }
#if defined(QWEN4_NATIVE_TITLE)
            if (qwen_p4_prewarm_enabled && qwen_shadow_load_coact) {
                (void)qwen_shadow_load_coact(qwen_p4_coact_path.c_str());
            }
#endif
#if defined(GLIMMER15_NATIVE_TITLE)
            if (qwen_context_get_vk_backend) {
                if (ggml_backend_t vk_be = qwen_context_get_vk_backend(context)) {
                    if (qwen_register_vk_backend_for_uma_read) {
                        qwen_register_vk_backend_for_uma_read(vk_be);
                    }
                    qwen_app::try_bind_vk_serialize_flag(vk_be);
                }
            }
#endif
            if (qwen_vk_prewarm_persistent_descriptors) {
                qwen_vk_prewarm_persistent_descriptors();
            }
#if defined(GLIMMER15_NATIVE_TITLE)
            if (qwen_context_transpose_glimmer15_soa4) {
                qwen_context_transpose_glimmer15_soa4(context);
            }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) {
                if (qwen_glim_head_tap_init && qwen_context_get_vk_backend) {
                    ggml_backend_t vk_be = qwen_context_get_vk_backend(context);
                    const std::uint64_t avail_dir = qwen_api_opt::query_total_available_direct_bytes();
                    const std::uint32_t head_layers = static_cast<std::uint32_t>(glimmer15_n_layers_live);
                    if (!qwen_glim_head_tap_init(vk_be, avail_dir, head_layers)) {
                        throw std::runtime_error("Failed to allocate Dual-PS5 Head 52 MiB UMA tap capture buffer");
                    }
                    // Wave 3 Plan E: Optional Head-side parallel 1-Layer GlimmerEagle1L + Full 202K LMH lookahead drafter (opt-in via app.json)
                    if (glimmer15_dual_cfg.head_eagle1l_enabled &&
                        qwen4_mtp_speculative_enabled &&
                        glimmer15_dual_cfg.dflash2_enabled &&
                        qwen_glim_head_eagle1l_init &&
                        qwen_context_get_glimmer15_tok_embd_tensor) {
                        const ggml_tensor * t_embd = qwen_context_get_glimmer15_tok_embd_tensor(context);
                        const std::uint64_t free_dir = qwen_api_opt::query_available_direct_bytes();
                        (void)qwen_glim_head_eagle1l_init(vk_be, t_embd, qwen_active_runtime_dir.c_str(), free_dir);
                    }
                }
            } else if (qwen4_mtp_speculative_enabled &&
                       glimmer15_dual_cfg.dflash2_enabled &&
                       qwen_glim_dflash2_init &&
                       qwen_context_get_vk_backend &&
                       qwen_context_get_glimmer15_output_tensor &&
                       qwen_context_get_glimmer15_tok_embd_tensor) {
                ggml_backend_t vk_be = qwen_context_get_vk_backend(context);
                const ggml_tensor * t_out  = qwen_context_get_glimmer15_output_tensor(context);
                const ggml_tensor * t_embd = qwen_context_get_glimmer15_tok_embd_tensor(context);
                const std::uint64_t avail_dir = qwen_api_opt::query_total_available_direct_bytes();
                const std::uint32_t tgt_layers = static_cast<std::uint32_t>(glimmer15_n_layers_live);
                std::vector<std::string> df_cands;
                if (!glimmer15_dual_cfg.dflash2_bundle_path.empty()) {
                    df_cands.push_back(glimmer15_dual_cfg.dflash2_bundle_path);
                }
                df_cands.push_back(qwen_active_runtime_dir + "/glimmer15-dflash2-5l.bin");
                df_cands.push_back(model_directory + "/glimmer15-dflash2-5l.bin");
                df_cands.push_back("/data/ai/glimmer15-dflash2-5l.bin");
                for (const auto & cp : df_cands) {
                    if (qwen_glim_dflash2_init(vk_be, t_out, t_embd, tgt_layers, cp.c_str(), avail_dir)) {
                        break;
                    }
                }
            }
            const bool allow_local_eagle1l =
                (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Standalone) &&
                !(qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready());
#else
            const bool allow_local_eagle1l = true;
#endif
            if (allow_local_eagle1l &&
                qwen4_mtp_speculative_enabled &&
                qwen_glim_eagle1l_init &&
                qwen_context_get_vk_backend &&
                qwen_context_get_glimmer15_output_tensor &&
                qwen_context_get_glimmer15_tok_embd_tensor) {
                ggml_backend_t vk_be = qwen_context_get_vk_backend(context);
                const ggml_tensor * t_out  = qwen_context_get_glimmer15_output_tensor(context);
                const ggml_tensor * t_embd = qwen_context_get_glimmer15_tok_embd_tensor(context);
                const std::uint64_t avail_dir = qwen_api_opt::query_available_direct_bytes();
                const std::string cand1 = qwen_active_runtime_dir + "/glimmer15-eagle1l.bin";
                const std::string cand2 = model_directory + "/glimmer15-eagle1l.bin";
                if (!qwen_glim_eagle1l_init(vk_be, t_out, t_embd, cand1.c_str(), avail_dir)) {
                    (void)qwen_glim_eagle1l_init(vk_be, t_out, t_embd, cand2.c_str(), avail_dir);
                }
            }
            if (qwen_glim_fp16_prefill_ring_init && qwen_context_get_vk_backend) {
                if (ggml_backend_t vk_be = qwen_context_get_vk_backend(context)) {
                    (void)qwen_glim_fp16_prefill_ring_init(vk_be, qwen_api_opt::query_available_direct_bytes());
                }
            }
#endif
#if defined(QWEN4_NATIVE_TITLE) || defined(GLIMMER15_NATIVE_TITLE)
            if (mtp_decoder.init(model, context, configured_n_ctx, configured_prefill_tokens, qwen4_mtp_speculative_enabled, qwen4_kv_q8_0)) {
                prefix_cache.bind_mtp(&mtp_decoder);
            }
#endif
            qwen_api_opt::enable_single_submit_decode_tail();
            qwen_native_driver_complete();
            qwen_app::configure_native_six_bank_refill(false);
            engine_initialized = true;
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) {
                if (!glimmer15_dual_client.init(glimmer15_dual_cfg)) {
                    throw std::runtime_error("Dual-PS5 Head requires non-empty pipeline_peer_host in app.json");
                }
                if (glimmer15_dual_cfg.head_eagle1l_enabled &&
                    qwen_glim_eagle1l_is_ready && qwen_glim_eagle1l_is_ready()) {
                    glimmer15_dual_client.set_want_h51(true);
                }
                prefix_cache.bind_dual_head(&glimmer15_dual_client);
            } else if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Standalone &&
                       !glimmer15_dual_cfg.peer_host.empty()) {
                if (glimmer15_kv_vault_client.init(glimmer15_dual_cfg.peer_host, glimmer15_dual_cfg.peer_port)) {
                    prefix_cache.bind_kv_vault(&glimmer15_kv_vault_client);
                }
                if (glimmer15_lookahead_client.init(glimmer15_dual_cfg.peer_host, glimmer15_dual_cfg.peer_port)) {
                    prefix_cache.bind_lookahead(&glimmer15_lookahead_client);
                }
            }
#endif
        }
        const double qwen_d2_startup_to_ready_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qwen_d2_t_main_entry).count();

        auto build_runtime_status_unlocked = [&]() -> Json {
            Json ex = {
                {"requests_served", req_ordinal},
                {"n_ctx", n_ctx_live},
                {"arm", QWEN_API_ARM_NAME},
                {"configured_prefill_tokens", configured_prefill_tokens},
                {"llama_n_batch", llama_n_batch(context)},
                {"llama_n_ubatch", llama_n_ubatch(context)}
            };
#if defined(GLIMMER15_NATIVE_TITLE)
            ex["title_id"] = "PPSA99195";
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            ex["profile"] = (glimmer15_n_layers_live < 52)
                ? ((glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head)
                    ? "profile_dual_head_iq4xs"
                    : "profile_dual_tail_iq4xs")
                : "profile_b_resident";
#else
            ex["profile"] = "profile_b_resident";
#endif
            ex["kv_type"] = qwen4_kv_q8_0 ? (qwen4_kv_v_q4_0 ? "q8_0_q4_0" : "q8_0") : "f16";
            ex["embd_shard_magic"] = "MGEMQ801";
            ex["prefix_ssd_magic"] = "MGPXSSD1";
            ex["resident_trunk_layers"] = glimmer15_n_layers_live;
            ex["swa_window_tokens"] = 2048;
            ex["runtime_ssd_stream_bytes_per_token"] = 0;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            ex["pipeline_role"] = glimmer15_dual::pipeline_role_name(glimmer15_dual_cfg.role);
#endif
#elif defined(QWEN4_NATIVE_TITLE)
            ex["title_id"] = "PPSA99194";
            ex["kv_type"] = qwen4_kv_q8_0 ? "q8_0" : "f16";
            ex["moe_residency_magic"] = "Q4MOER01";
            ex["prefix_ssd_magic"] = "Q4PXSSD1";
            ex["qwen4_bundle_parts_opened"] = qwen4_bundle_fds.opened_count;
            ex["qwen4_shadow_bundle_parts_opened"] = qwen4_bundle_fds.shadow_opened_count;
            ex["prefix_multi_slot_32k"] = qwen4_multi_slot_32k;
#endif
            ex["prefix_cache"] = {
                {"exact_hits", prefix_cache.stats.exact_hits},
                {"partial_hits", prefix_cache.stats.partial_hits},
                {"misses", prefix_cache.stats.misses},
                {"captures", prefix_cache.stats.captures},
                {"turn_end_captures", prefix_cache.stats.turn_end_captures},
                {"turn_end_hits", prefix_cache.stats.turn_end_hits},
                {"total_reused_tokens", prefix_cache.stats.total_reused_tokens},
                {"last_reused_tokens", prefix_cache.stats.last_reused_tokens},
                {"last_hit_kind", prefix_cache.stats.last_hit_kind},
                {"last_restore_ms", prefix_cache.stats.last_restore_ms},
                {"last_capture_ms", prefix_cache.stats.last_capture_ms},
                {"ssd_enabled", prefix_cache.ssd_enabled_},
                {"ssd_hits", prefix_cache.stats.ssd_hits},
                {"ssd_saves", prefix_cache.stats.ssd_saves},
                {"ssd_indexed_entries", prefix_cache.stats.ssd_indexed_entries},
                {"last_ssd_load_ms", prefix_cache.stats.last_ssd_load_ms},
                {"last_ssd_save_ms", prefix_cache.stats.last_ssd_save_ms},
                {"vault_hits", prefix_cache.stats.vault_hits},
                {"vault_saves", prefix_cache.stats.vault_saves},
                {"last_vault_load_ms", prefix_cache.stats.last_vault_load_ms},
                {"last_vault_save_ms", prefix_cache.stats.last_vault_save_ms},
                {"slot_count_valid", prefix_cache.valid_slot_count()},
                {"prefix_slot_tokens", prefix_cache.latest_slot_tokens_of_kind(1)},
                {"full_slot_tokens", prefix_cache.latest_slot_tokens_of_kind(2)},
                {"turn_slot_tokens", prefix_cache.latest_slot_tokens_of_kind(3)},
                {"direct_mapped_bytes", prefix_cache.direct_mapped_bytes()},
                {"flexible_mapped_bytes", prefix_cache.flexible_mapped_bytes()},
                {"live_kv_hits", prefix_cache.stats.live_kv_hits},
                {"live_kv_reused_tokens", prefix_cache.stats.live_kv_reused_tokens},
                {"live_swa_restores", prefix_cache.stats.live_swa_restores},
                {"live_kv_cached_tokens", prefix_cache.live_kv_token_count()},
                {"bpe_prefix_hits", prefix_cache.stats.bpe_prefix_hits},
                {"bpe_reused_tokens", prefix_cache.stats.bpe_reused_tokens},
                {"available_direct_bytes", qwen_api_opt::query_available_direct_bytes()},
                {"total_available_direct_bytes", qwen_api_opt::query_total_available_direct_bytes()},
                {"available_flexible_bytes", qwen_api_opt::query_available_flexible_bytes()}
            };
            {
                std::uint64_t gdnc[3]{};
                if (qwen_gdn_fused_stats) {
                    qwen_gdn_fused_stats(gdnc);
                }
                std::uint64_t glimc[3]{};
                if (qwen_glim_fused_stats) {
                    qwen_glim_fused_stats(glimc);
                }
                std::uint64_t glima[4]{};
                if (qwen_glim_stage_a_stats) {
                    qwen_glim_stage_a_stats(glima);
                }
                std::uint64_t glimb[5]{};
                if (qwen_glim_stage_b_stats) {
                    qwen_glim_stage_b_stats(glimb);
                }
                ex["gdn_wave64_fusion"] = {
                    {"gdn_gates_dispatches", gdnc[0]},
                    {"gdn_inplace_dispatches", gdnc[1]},
                    {"rms_norm_gated128_dispatches", gdnc[2]},
                    {"gdn_conv_silu_l2_dec1_dispatches", (qwen_gdn_conv_l2_stats ? ([&](){ std::uint64_t c2[2]{}; qwen_gdn_conv_l2_stats(c2); return c2[0]; })() : 0ull)},
                    {"gdn_conv_silu_l2_batch_dispatches", (qwen_gdn_conv_l2_stats ? ([&](){ std::uint64_t c2[2]{}; qwen_gdn_conv_l2_stats(c2); return c2[1]; })() : 0ull)},
                    {"gpu_argmax_margin_dispatches", (qwen_argmax_margin_dispatch_count ? qwen_argmax_margin_dispatch_count() : 0ull)},
                    {"gpu_q4sk_dispatches", (qwen_q4sk_gpu_dispatch_count ? qwen_q4sk_gpu_dispatch_count() : 0ull)},
                    {"mtp_shortlist_dispatches", (qwen_mtp_shortlist_dispatch_count ? qwen_mtp_shortlist_dispatch_count() : 0ull)},
                    {"glim_qkvg_fused_dispatches", glimc[0]},
                    {"glim_ffn_gu_fused_dispatches", glimc[1]},
                    {"glim_mmv_4wave64_dispatches", glimc[2]},
                    {"glim_pnp_3way_dispatches", glima[0]},
                    {"glim_qknorm_rope_dispatches", glima[1]},
                    {"glim_wo_gated_dispatches", glima[2]},
                    {"glim_coalesced_fence_waits", glima[3]},
                    {"glim_soa4_transposed_tensors", glimb[0]},
                    {"glim_soa4_transposed_bytes", glimb[1]},
                    {"glim_soa4_transpose_us", glimb[2]},
                    {"glim_gemm_pkf16_dispatches", glimb[3]},
                    {"glim_fgu_gemm_pkf16_dispatches", glimb[4]},
                    {"glim_c3_dispatches", (qwen_glim_c3_dispatch_count ? qwen_glim_c3_dispatch_count() : 0ull)}
                };
            }
            ex["vk_prefill_pipeline"] = {
                {"bound", qwen_app::g_vk_serialize_submissions_ptr.load(std::memory_order_relaxed) != nullptr},
                {"pipelined_batches", qwen_app::g_vk_prefill_pipelined_batches.load(std::memory_order_relaxed)},
                {"decode_async_overlap", true}
            };
            {
                std::uint64_t dc_en = 0, dc_hits = 0, dc_misses = 0, dc_pq = 0, dc_pd = 0;
                char dc_scoped[33] = {0};
                if (radv_ps5_disk_cache_get_stats) {
                    radv_ps5_disk_cache_get_stats(&dc_en, &dc_hits, &dc_misses, &dc_pq, &dc_pd, dc_scoped);
                }
                ex["shader_cache"] = {
                    {"configured_enabled", qwen_d2_shader_cache_enabled},
                    {"profile_cache_id", qwen_d2_profile_cache_id},
                    {"scoped_driver_id", std::string(dc_scoped)},
                    {"cache_dir", qwen_d2_shader_cache_dir},
                    {"enabled_instances", dc_en},
                    {"hits", dc_hits},
                    {"misses", dc_misses},
                    {"puts_queued", dc_pq},
                    {"puts_done", dc_pd}
                };
                ex["startup_timings"] = {
                    {"backend_init_ms", qwen_d2_backend_init_ms},
                    {"model_load_ms", qwen_d2_model_load_ms},
                    {"context_init_ms", qwen_d2_context_init_ms},
                    {"startup_to_ready_ms", qwen_d2_startup_to_ready_ms}
                };
            }
            {
                std::uint64_t ps5_sh[38]{};
                if (qwen_ps5_shader_counts) {
                    qwen_ps5_shader_counts(ps5_sh, 38);
                }
                std::uint64_t ps5_sh_total = 0;
                for (auto v : ps5_sh) ps5_sh_total += v;
                ex["ps5_compute_shaders"] = {
                    {"matmul_id_quant_f32_f16acc", ps5_sh[2]},
                    {"mul_mat_vec_q8_0_f32_f32_subgroup_no_shmem", ps5_sh[10]},
                    {"topk_moe_f32", ps5_sh[13]},
                    {"rms_norm_f32", ps5_sh[14]},
                    {"rms_norm_mul_add_f32", ps5_sh[15]},
                    {"l2_norm_f32", ps5_sh[16]},
                    {"sum_rows_f32", ps5_sh[17]},
                    {"mul_mat_vec_q8_0_f32_f32_subgroup", ps5_sh[18]},
                    {"mul_mat_vec_q4_0_f32_f32_subgroup_no_shmem", ps5_sh[19]},
                    {"mul_mat_vec_q4_0_f32_f32_subgroup", ps5_sh[20]},
                    {"mul_mat_vec_f32_f32_f32_subgroup_no_shmem", ps5_sh[23]},
                    {"mul_mat_vec_f32_f32_f32_subgroup", ps5_sh[24]},
                    {"mul_mat_vec_iq4_xs_f32_f32_subgroup_no_shmem", ps5_sh[30]},
                    {"mul_mat_vec_iq4_xs_f32_f32_subgroup", ps5_sh[31]},
                    {"mul_mat_vec_iq3_xxs_f32_f32_subgroup_no_shmem", ps5_sh[32]},
                    {"mul_mat_vec_iq3_xxs_f32_f32_subgroup", ps5_sh[33]},
                    {"mul_mat_vec_iq2_s_f32_f32_subgroup_no_shmem", ps5_sh[34]},
                    {"mul_mat_vec_iq2_s_f32_f32_subgroup", ps5_sh[35]},
                    {"mul_mat_vec_iq2_xs_f32_f32_subgroup_no_shmem", ps5_sh[36]},
                    {"mul_mat_vec_iq2_xs_f32_f32_subgroup", ps5_sh[37]},
                    {"total_preparations", ps5_sh_total}
                };
            }
            {
                std::uint64_t ps[22]{};
                if (qwen_post_submit_stats) {
                    qwen_post_submit_stats(ps);
                }
                ex["m2b_fused_rank"] = {
                    {"fused_router_graph_layers", qwen_m2b_fused_router_layer_count ? qwen_m2b_fused_router_layer_count() : 0u},
                    {"gpu_cache_rank_dispatches", qwen_gpu_cache_rank_dispatch_count ? qwen_gpu_cache_rank_dispatch_count() : 0u},
                    {"flops_cap_resets", qwen_vk_flops_cap_reset_count ? qwen_vk_flops_cap_reset_count() : 0u},
                    {"vk_graph_calls", ps[0] + ps[1]},
                    {"vk_flop_splits", ps[6] + ps[7]},
                    {"vk_node_cap_splits", ps[8] + ps[9]},
                    {"vk_submit_batches", ps[10] + ps[11]},
                    {"vk_max_batch_nodes", std::max(ps[12], ps[13])},
                    {"vk_sync_calls", ps[20] + ps[21]}
                };
            }
            {
                std::uint64_t uf_calls = 0, uf_bytes = 0, ufb_calls = 0;
                if (qwen_uma_read_stats) {
                    qwen_uma_read_stats(&uf_calls, &uf_bytes, &ufb_calls);
                }
                ex["m2a_uma_sync"] = {
                    {"fast_uma_reads", uf_calls},
                    {"fast_uma_bytes", uf_bytes},
                    {"fallback_staged_reads", ufb_calls},
                    {"slot_map_uploads", qwen_app::scheduler_slot_map_counts[1]},
                    {"slot_map_reuses", qwen_app::scheduler_slot_map_counts[2]}
                };
            }
            {
                std::uint64_t ple_precast = 0, ple_joined = 0;
                qwen_ple_fusion_stats(&ple_precast, &ple_joined);
                std::uint64_t rc_st[2]{};
                std::uint64_t sr_st[5]{};
                if (qwen_app_row_cache_stats) qwen_app_row_cache_stats(rc_st);
                if (qwen_app_small_rows_stats) qwen_app_small_rows_stats(sr_st);
                ex["ple_fusion"] = {
                    {"precast_graph_hits", ple_precast},
                    {"joined_kv_graph_hits", ple_joined},
                    {"row_cache_hits", rc_st[0]},
                    {"row_cache_misses", rc_st[1]},
                    {"small_row_batches", sr_st[0]},
                    {"small_row_logical_rows", sr_st[1]},
                    {"small_row_physical_groups", sr_st[2]}
                };
            }
            {
                std::uint32_t act_s = 0, occ_s = 0, pw_s = 0, pw_prim = 0, pw_part = 0;
                double pw_ms = 0.0;
                std::uint64_t pw_saves = 0;
                if (qwen_app_moe_prewarm_stats) {
                    qwen_app_moe_prewarm_stats(&act_s, &occ_s, &pw_s, &pw_prim, &pw_part, &pw_ms, &pw_saves);
                }
                ex["moe_prewarm"] = {
                    {"active_slots", act_s},
                    {"occupied_slots", occ_s},
                    {"prewarm_enabled", qwen_p4_prewarm_enabled},
                    {"prewarmed_slots", pw_s},
                    {"prewarmed_primary_slots", pw_prim},
                    {"prewarmed_part_preadv_slots", pw_part},
                    {"prewarm_ms", pw_ms},
                    {"residency_saves", pw_saves},
                    {"topic_handoff_prewarmed", (qwen_app_moe_topic_handoff_count ? qwen_app_moe_topic_handoff_count() : 0ull)}
                };
            }
            {
                QwenDirectBundleIoStats dios{};
                qwen_direct_bundle_io_stats(&dios);
                ex["direct_bundle_io"] = {
                    {"batches", dios.batches},
                    {"preadv_zero_copy_bundles", dios.preadv_zero_copy_bundles},
                    {"worker_parallel_bundles", dios.worker_parallel_bundles},
                    {"fallback_bundles", dios.fallback_bundles},
                    {"first_preadv_errno", dios.first_preadv_errno},
                    {"captured_fds", dios.captured_fds},
                    {"has_shared_window", dios.has_shared_window},
                    {"bank_ptrs_verified", dios.bank_ptrs_verified},
                    {"shadow_prefetch_submitted", dios.shadow_prefetch_submitted},
                    {"shadow_prefetch_hits", dios.shadow_prefetch_hits},
                    {"prefill_prefetch_submitted", dios.prefill_prefetch_submitted},
                    {"prefill_prefetch_hits", dios.prefill_prefetch_hits},
                    {"shadow_ring_flex_backed", dios.shadow_ring_flex_backed}
                };
            }
            {
                std::uint64_t vkd[4]{};
                if (qwen_vk_desc_cache_stats) {
                    qwen_vk_desc_cache_stats(vkd);
                }
                ex["vk_desc_cache"] = {
                    {"prefill_batches", vkd[0]},
                    {"decode_passes", vkd[1]},
                    {"prewarmed_sets", vkd[2]},
                    {"preserved_cleanups", vkd[3]}
                };
            }
            {
                std::uint64_t cont_st[5]{};
                if (qwen_vk_continuous_decode_stats) {
                    qwen_vk_continuous_decode_stats(cont_st);
                }
                ex["gpu_continuous_decode"] = {
                    {"all_hit_windows", cont_st[0]},
                    {"elided_layer_syncs", cont_st[1]},
                    {"window_replays", cont_st[2]},
                    {"zero_replay_rescues", (qwen_vk_continuous_zero_replay_count ? qwen_vk_continuous_zero_replay_count() : 0ull)},
                    {"ext_ckpt_reuses", (qwen_vk_continuous_ext_ckpt_reuse_count ? qwen_vk_continuous_ext_ckpt_reuse_count() : 0ull)},
                    {"single_splits", cont_st[3]},
                    {"window_width", cont_st[4]}
                };
            }
            {
                const double mtp_acc_rate = mtp_decoder.stats_.drafts > 0
                    ? (double(mtp_decoder.stats_.accepted) / double(mtp_decoder.stats_.drafts))
                    : 0.0;
                std::uint64_t ckpt_st[5]{};
                if (qwen_checkpoint_trial_stats) {
                    qwen_checkpoint_trial_stats(ckpt_st);
                }
                ex["mtp_speculative"] = {
                    {"configured", mtp_decoder.stats_.configured},
#if defined(GLIMMER15_NATIVE_TITLE)
                    {"active", mtp_decoder.stats_.configured},
                    {"mode",
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                             (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head && glimmer15_dual_cfg.dflash2_enabled)
                                 ? (std::string("dual_ps5_") + std::to_string(glimmer15_n_layers_live) + "l_" +
                                    std::to_string(std::max(0, 52 - glimmer15_n_layers_live)) + "l_iq4xs_dflash2_5l")
                                 : ((glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Standalone &&
                                     glimmer15_dual_cfg.dflash2_enabled &&
                                     qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready())
                                        ? (glimmer15_lookahead_client.remote_has_dflash2()
                                               ? std::string("standalone_52l_dual_bigapp_dflash2_5l_lookahead")
                                               : (glimmer15_lookahead_client.is_running()
                                                      ? std::string("standalone_52l_dflash2_tree8_pkf16_plus_remote_gpu_lookahead")
                                                      : std::string("standalone_52l_dflash2_tree8_pkf16_full202k_suffix_hybrid")))
                                        :
#endif
                             ((qwen_glim_eagle1l_is_ready && qwen_glim_eagle1l_is_ready())
                                  ? std::string("hybrid_suffix_plus_eagle1l_gpu_c3_tree")
                                  : std::string("session_suffix_automaton_tree5_3seq_0vram"))
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                                   )
#endif
                             },
                    {"session_corpus_tokens", qwen_api_opt::glimmer15_session_drafter().corpus_size()},
                    {"eagle1l_loaded", (qwen_glim_eagle1l_is_ready ? qwen_glim_eagle1l_is_ready() : false)},
                    {"eagle_drafts", mtp_decoder.stats_.eagle_drafts},
                    {"eagle_accepted", mtp_decoder.stats_.eagle_accepted},
                    {"dflash2_drafts", mtp_decoder.stats_.dflash2_drafts},
                    {"dflash2_accepted", mtp_decoder.stats_.dflash2_accepted},
                    {"lookahead_drafts", mtp_decoder.stats_.lookahead_drafts},
                    {"lookahead_accepted", mtp_decoder.stats_.lookahead_accepted},
                    {"loop_escapes", mtp_decoder.stats_.loop_escapes},
                    {"thought_loop_closures", mtp_decoder.stats_.thought_loop_closures},
                    {"cross_turn_escapes", mtp_decoder.stats_.cross_turn_escapes},
                    {"prior_reasoning_pruned", mtp_decoder.stats_.prior_reasoning_pruned},
                    {"duplicate_turns_collapsed", mtp_decoder.stats_.duplicate_turns_collapsed},
                    {"lazy_gbnf_activations", mtp_decoder.stats_.lazy_gbnf_activations},
#else
                    {"active", mtp_decoder.active()},
#endif
                    {"model_nextn_layers", model ? llama_model_n_layer_nextn(model) : 0},
                    {"drafts", mtp_decoder.stats_.drafts},
                    {"accepted", mtp_decoder.stats_.accepted},
                    {"rejected", mtp_decoder.stats_.rejected},
                    {"acceptance_rate", mtp_acc_rate},
                    {"gpu_rollbacks", mtp_decoder.stats_.gpu_rollbacks},
                    {"recovery_batches", mtp_decoder.stats_.recovery_batches},
                    {"fallback_requests", mtp_decoder.stats_.fallback_requests},
                    {"mtp2_drafts", mtp_decoder.stats_.mtp2_drafts},
                    {"mtp2_accepted", mtp_decoder.stats_.mtp2_accepted},
                    {"mtp3_drafts", mtp_decoder.stats_.mtp3_drafts},
                    {"mtp3_accepted", mtp_decoder.stats_.mtp3_accepted},
                    {"ngram_drafts", mtp_decoder.stats_.ngram_drafts},
                    {"ngram_accepted", mtp_decoder.stats_.ngram_accepted},
                    {"multi_accept_steps", mtp_decoder.stats_.multi_accept_steps},
                    {"width4_accept_steps", mtp_decoder.stats_.width4_accept_steps},
                    {"tree_branch_steps", mtp_decoder.stats_.tree_branch_steps},
                    {"tree_branch_rescues", mtp_decoder.stats_.tree_branch_rescues},
                    {"ckpt_vk_batches", ckpt_st[2]},
                    {"ckpt_vk_tensors", ckpt_st[3]},
                    {"ckpt_individual_fallbacks", ckpt_st[4]}
                };
            }
            if (engine) {
                if (const auto c = engine->expert_cache_metrics()) {
                    ex["expert_cache"] = {{"hits", c->hits}, {"misses", c->misses},
                        {"uploaded_bytes", c->uploaded_bytes}};
                }
            }
#if defined(GLIMMER15_NATIVE_TITLE)
            {
                std::uint64_t p1234[4]{};
                if (qwen_glim_plan1234_stats) {
                    qwen_glim_plan1234_stats(p1234);
                }
                std::uint64_t fp16_disp = 0ull, fp16_x_bytes = 0ull;
                if (qwen_glim_fp16_gemm_stats) {
                    qwen_glim_fp16_gemm_stats(&fp16_disp, &fp16_x_bytes);
                }
                ex["glim_plan1234"] = {
                    {"fa_subchunks", p1234[0]},
                    {"gemm_med_64x32", p1234[1]},
                    {"lut_decode_dispatches", p1234[2]},
                    {"lut_ready", p1234[3]},
                    {"fp16_gemm_128x128_dispatches", fp16_disp},
                    {"fp16_x_ring_bytes", fp16_x_bytes},
                    {"xfp16_elided_packs", (qwen_glim_xfp16_elided_packs_count ? qwen_glim_xfp16_elided_packs_count() : 0ull)}
                };
                std::uint64_t eg_st[6]{};
                if (qwen_glim_eagle1l_stats) {
                    qwen_glim_eagle1l_stats(eg_st);
                }
                std::uint64_t eg_la_st[4]{};
#if defined(__ELF__) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (qwen_glim_vault_drafter_stats) {
                    qwen_glim_vault_drafter_stats(eg_la_st);
                }
#endif
                ex["glim_eagle1l"] = {
                    {"loaded", eg_st[0] != 0ull},
                    {"direct_ram_bytes", eg_st[1]},
                    {"step0_calls", eg_st[2]},
                    {"step1_calls", eg_st[3]},
                    {"step2_calls", eg_st[4]},
                    {"total_us", eg_st[5]},
                    {"lookahead_calls", eg_la_st[1]},
                    {"lookahead_entries", eg_la_st[2]},
                    {"lookahead_us", eg_la_st[3]}
                };
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                std::uint64_t df_st[9]{};
                if (qwen_glim_dflash2_stats) {
                    qwen_glim_dflash2_stats(df_st);
                }
                glimmer15_dual::DualTailStatusPayload remote_tail{};
                bool have_remote_tail = false;
                if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) {
                    have_remote_tail = glimmer15_dual_client.get_cached_tail_status(&remote_tail);
                    if (have_remote_tail) {
                        for (std::size_t k = 0u; k < 9u; ++k) df_st[k] = remote_tail.dflash2_stats[k];
                    }
                }
                std::uint64_t df_la_st[5]{};
                if (qwen_glim_dflash2_idle_la_stats) {
                    qwen_glim_dflash2_idle_la_stats(df_la_st);
                }
                ex["glim_dflash2"] = {
                    {"enabled", glimmer15_dual_cfg.dflash2_enabled},
                    {"loaded", df_st[0] != 0ull},
                    {"block_tokens", glimmer15_dual_cfg.dflash2_block_tokens},
                    {"p_min", glimmer15_dual_cfg.dflash2_p_min},
                    {"direct_ram_bytes", df_st[1]},
                    {"flexible_ram_bytes", df_st[2]},
                    {"inject_calls", df_st[3]},
                    {"inject_tokens", df_st[4]},
                    {"inject_us", df_st[5]},
                    {"draft_calls", df_st[6]},
                    {"drafted_tokens", df_st[7]},
                    {"draft_us", df_st[8]},
                    {"idle_la_runs", df_la_st[0]},
                    {"idle_la_tries", df_la_st[1]},
                    {"idle_la_hits_a", df_la_st[2]},
                    {"idle_la_hits_b", df_la_st[3]},
                    {"idle_la_us", df_la_st[4]}
                };
                if (glimmer15_kv_vault_client.is_configured()) {
                    glimmer15_dual::DualKvVaultStatusPayload vst{};
                    const bool have_vst = glimmer15_kv_vault_client.get_cached_status(&vst);
                    Json vj = {
                        {"configured", true},
                        {"peer_port", glimmer15_dual_cfg.peer_port},
                        {"client_put_calls", glimmer15_kv_vault_client.put_calls.load(std::memory_order_relaxed)},
                        {"client_put_ok", glimmer15_kv_vault_client.put_ok.load(std::memory_order_relaxed)},
                        {"client_get_hits", glimmer15_kv_vault_client.get_hits.load(std::memory_order_relaxed)},
                        {"client_get_misses", glimmer15_kv_vault_client.get_misses.load(std::memory_order_relaxed)},
                        {"client_bytes_tx", glimmer15_kv_vault_client.bytes_tx.load(std::memory_order_relaxed)},
                        {"client_bytes_rx", glimmer15_kv_vault_client.bytes_rx.load(std::memory_order_relaxed)},
                        {"remote_status_cached", have_vst}
                    };
                    if (have_vst) {
                        vj["remote_max_bytes"] = vst.max_bytes;
                        vj["remote_used_bytes"] = vst.used_bytes;
                        vj["remote_available_flexible_bytes"] = vst.avail_flex_bytes;
                        vj["remote_active_slots"] = vst.active_slots;
                        vj["remote_max_slots"] = vst.max_slots;
                        vj["remote_put_calls"] = vst.put_calls;
                        vj["remote_get_hits"] = vst.get_hits;
                        vj["remote_evictions"] = vst.evictions;
                    }
                    ex["remote_kv_vault"] = std::move(vj);
                }
                if (glimmer15_lookahead_client.is_running() || glimmer15_lookahead_client.sent_jobs.load(std::memory_order_relaxed) > 0ull) {
                    ex["remote_gpu_lookahead"] = {
                        {"running", glimmer15_lookahead_client.is_running()},
                        {"remote_engine", glimmer15_lookahead_client.remote_has_dflash2() ? "dflash2_5l" : "eagle1l"},
                        {"peer_port", glimmer15_dual_cfg.peer_port},
                        {"sent_jobs", glimmer15_lookahead_client.sent_jobs.load(std::memory_order_relaxed)},
                        {"ready_hits", glimmer15_lookahead_client.ready_hits.load(std::memory_order_relaxed)},
                        {"table_matches", glimmer15_lookahead_client.table_matches.load(std::memory_order_relaxed)},
                        {"drafted_tokens", glimmer15_lookahead_client.drafted_tokens.load(std::memory_order_relaxed)}
                    };
                }
                if (glimmer15_dual_cfg.role != glimmer15_dual::PipelineRole::Standalone) {
                    const std::uint64_t dec_steps = glimmer15_dual_client.decode_steps.load(std::memory_order_relaxed);
                    const std::uint64_t dec_tot_us = glimmer15_dual_client.total_decode_rpc_us.load(std::memory_order_relaxed);
                    Json dp = {
                        {"role", glimmer15_dual::pipeline_role_name(glimmer15_dual_cfg.role)},
                        {"rpc_port", glimmer15_dual_cfg.rpc_port},
                        {"peer_port", glimmer15_dual_cfg.peer_port},
                        {"dflash2_block_tokens", glimmer15_dual_cfg.dflash2_block_tokens},
                        {"dflash2_p_min", glimmer15_dual_cfg.dflash2_p_min}
                    };
                    if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) {
                        dp["prefill_chunks_sent"]      = glimmer15_dual_client.prefill_chunks_sent.load(std::memory_order_relaxed);
                        dp["prefill_pipelined_chunks"] = glimmer15_dual_client.prefill_pipelined_chunks.load(std::memory_order_relaxed);
                        dp["decode_steps"]             = dec_steps;
                        dp["dflash2_steps"]            = glimmer15_dual_client.dflash2_steps.load(std::memory_order_relaxed);
                        dp["idle_la_hit_steps"]        = glimmer15_dual_client.idle_la_hit_steps.load(std::memory_order_relaxed);
                        dp["bytes_tx"]                 = glimmer15_dual_client.bytes_tx.load(std::memory_order_relaxed);
                        dp["bytes_rx"]                 = glimmer15_dual_client.bytes_rx.load(std::memory_order_relaxed);
                        const std::uint64_t dtw_steps = glimmer15_dual_client.dtail_wait_steps.load(std::memory_order_relaxed);
                        const std::uint64_t dtw_us    = glimmer15_dual_client.total_dtail_wait_us.load(std::memory_order_relaxed);
                        dp["last_decode_rpc_us"]       = glimmer15_dual_client.last_decode_rpc_us.load(std::memory_order_relaxed);
                        dp["avg_decode_rpc_us"]        = (dec_steps > 0u) ? (double(dec_tot_us) / double(dec_steps)) : 0.0;
                        dp["dtail_wait_steps"]         = dtw_steps;
                        dp["total_dtail_wait_us"]      = dtw_us;
                        dp["avg_dtail_wait_us"]        = (dtw_steps > 0u) ? (double(dtw_us) / double(dtw_steps)) : 0.0;
                        dp["head_pf_runs"]             = glimmer15_dual_client.head_pf_runs.load(std::memory_order_relaxed);
                        dp["head_pf_hits"]             = glimmer15_dual_client.head_pf_hits.load(std::memory_order_relaxed);
                        dp["head_pf_chain_runs"]       = glimmer15_dual_client.head_pf_chain_runs.load(std::memory_order_relaxed);
                        dp["head_pf_chain_hits"]       = glimmer15_dual_client.head_pf_chain_hits.load(std::memory_order_relaxed);
                        dp["head_pf_branch2_hits"]     = glimmer15_dual_client.head_pf_branch2_hits.load(std::memory_order_relaxed);
                        dp["head_pf_suffix_runs"]      = glimmer15_dual_client.head_pf_suffix_runs.load(std::memory_order_relaxed);
                        dp["interleaved_pairs"]        = glimmer15_dual_client.interleaved_pairs.load(std::memory_order_relaxed);
                        dp["interleaved_steps"]        = glimmer15_dual_client.interleaved_steps.load(std::memory_order_relaxed);
                        dp["tail_status_cached"]       = have_remote_tail;
                        if (have_remote_tail) {
                            dp["tail_n_ctx"]                    = remote_tail.n_ctx;
                            dp["tail_trunk_layers"]             = remote_tail.trunk_layers;
                            dp["tail_seq_pos_min"]              = remote_tail.seq_pos_min;
                            dp["tail_seq_pos_max"]              = remote_tail.seq_pos_max;
                            dp["tail_available_direct_bytes"]   = remote_tail.available_direct_bytes;
                            dp["tail_available_flexible_bytes"] = remote_tail.available_flexible_bytes;
                            dp["tail_live_swa_bytes"]           = remote_tail.tail_live_swa_bytes;
                            dp["tail_slot_bytes"]               = remote_tail.tail_slot_bytes;
                        }
                    } else {
                        dp["tail_prefill_chunks"] = tail_rpc_prefill_chunks.load(std::memory_order_relaxed);
                        dp["tail_decode_steps"]   = tail_rpc_decode_steps.load(std::memory_order_relaxed);
                        dp["bytes_rx"]            = tail_rpc_bytes_rx.load(std::memory_order_relaxed);
                        dp["bytes_tx"]            = tail_rpc_bytes_tx.load(std::memory_order_relaxed);
                    }
                    ex["dual_pipeline"] = std::move(dp);
                }
#endif
                {
                    const auto kv1m_st = glimmer15::glimmer15_tiered_kv_1m().get_stats();
                    ex["tiered_kv_1m"] = {
                        {"enabled", kv1m_st.enabled},
                        {"paging_active", kv1m_st.paging_active},
                        {"logical_n_ctx", kv1m_st.logical_n_ctx},
                        {"physical_gpu_cells", kv1m_st.physical_gpu_cells},
                        {"global_layers", kv1m_st.global_layers},
                        {"page_tokens", kv1m_st.page_tokens},
                        {"hot_ram_ring_pages", kv1m_st.hot_ram_ring_pages},
                        {"hot_ram_direct_bytes", kv1m_st.hot_ram_direct_bytes},
                        {"active_archived_pages", kv1m_st.active_archived_pages},
                        {"active_ssd_pages", kv1m_st.active_ssd_pages},
                        {"max_logical_pos_seen", kv1m_st.max_logical_pos_seen},
                        {"pages_archived_total", kv1m_st.pages_archived_total},
                        {"pages_evicted_total", kv1m_st.pages_evicted_total},
                        {"pages_swapped_in", kv1m_st.pages_swapped_in},
                        {"ram_tier_hits", kv1m_st.ram_tier_hits},
                        {"ssd_tier_writes", kv1m_st.ssd_tier_writes},
                        {"ssd_tier_reads", kv1m_st.ssd_tier_reads},
                        {"quest_queries", kv1m_st.quest_queries},
                        {"quest_total_us", kv1m_st.quest_total_us},
                        {"async_io_jobs", kv1m_st.async_io_jobs},
                        {"async_io_wait_us", kv1m_st.async_io_wait_us},
                        {"vault_indexed_pages", kv1m_st.vault_indexed_pages},
                        {"vault_checkpoints", kv1m_st.vault_checkpoints},
                        {"vault_page_saves", kv1m_st.vault_page_saves},
                        {"vault_page_hits", kv1m_st.vault_page_hits},
                        {"vault_ckpt_saves", kv1m_st.vault_ckpt_saves},
                        {"vault_ckpt_hits", kv1m_st.vault_ckpt_hits},
                        {"vault_last_restored_tokens", kv1m_st.vault_last_restored_tokens},
                        {"vault_last_restore_us", kv1m_st.vault_last_restore_us}
                    };
                }
            }
#endif
            return ex;
        };
        std::mutex runtime_status_mutex;
        Json cached_runtime_status = build_runtime_status_unlocked();
        auto publish_runtime_status = [&]() {
            Json snap = build_runtime_status_unlocked();
            std::lock_guard<std::mutex> lk(runtime_status_mutex);
            cached_runtime_status = std::move(snap);
        };

        auto execute_api_job = [&](const std::shared_ptr<qwen_api::ApiJob> & job,
                                   const std::function<void(const std::string &)> & on_piece) {
            struct StatusPublishGuard {
                std::function<void()> publish;
                ~StatusPublishGuard() {
                    try { if (publish) publish(); } catch (...) {}
                }
            } status_guard{publish_runtime_status};
            if (job->cancelled.load() || job->disconnected.load()) {
                job->finish_reason = "stop";
                job->ok = true;
                return;
            }
            qwen_app_select_Q2_reader(1);
#if defined(QWEN4_NATIVE_TITLE) || defined(GLIMMER15_NATIVE_TITLE)
            qwen_app_select_Q2_bundle(false);
            qwen_app_select_Q2_normal_IO(0);
#else
            qwen_app_select_Q2_bundle(true);
            qwen_app_select_Q2_normal_IO(5);
            qwen_app_select_current_bundle(true);
            qwen_app_io_trial_select(first_request_pending);
#endif
            qwen_app_complete_predictive_expert();

            if (!engine_initialized || (engine && engine->failed() && !qwen_native_faulted())) {
                qwen_native_driver_begin();
                engine.reset();
                qwen_native_driver_complete();
                qwen_app_configure_predictive_cache(false);

                qwen_native_driver_begin();
#if !defined(GLIMMER15_NATIVE_TITLE)
                qwen_app_select_Q2_probation(true);
                qwen_app_select_Q2_temporal(0);
#endif
                if (qwen_app_small_rows_select) qwen_app_small_rows_select(true);
                qwen_app_row_cache_select(true, true);
                qwen_app_protection_begin(true, true);
#if !defined(GLIMMER15_NATIVE_TITLE)
#if defined(QWEN4_NATIVE_TITLE)
                qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3456u);
#else
                qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3712u);
#endif
#endif
                prefix_cache.invalidate_live_kv();
                llama_memory_clear(llama_get_memory(context), true);
#if !defined(GLIMMER15_NATIVE_TITLE)
                qwen_resident_cache_reset_stats reset_st{};
                qwen_app_reset_resident_expert_cache(&reset_st);
#endif
#if defined(GLIMMER15_NATIVE_TITLE)
                qwen_app_route_begin(0u);
#elif defined(QWEN4_NATIVE_TITLE)
                qwen_app_route_begin(5u);
#else
                qwen_app_route_begin(14);
#endif
                engine = std::make_unique<qwen_app::LlamaEngine>(model, context, prefill_tokens);
                qwen_app::PrefixCacheHelper::set_engine_prefill_tokens(
                    *engine, std::max<std::uint32_t>(configured_prefill_tokens, 256u));
                constexpr auto noop_gpu_boundary = +[]() noexcept {};
                engine->set_gpu_boundaries(noop_gpu_boundary, noop_gpu_boundary,
                                           qwen_native_driver_retain, nullptr);
                qwen_native_driver_complete();
                qwen_app::configure_native_six_bank_refill(false);
                engine_initialized = true;
                publish_runtime_status();
            }

            const auto t0 = qwen_app::ProfileClock::now();
#if defined(GLIMMER15_NATIVE_TITLE)
            const auto prompt_tokens = prefix_cache.tokenize_cached(
                *engine,
                job->req.rendered_prompt,
                job->req.rendered_prefix,
                job->req.rendered_system_prefix);
#else
            const auto prompt_tokens = engine->tokenize(job->req.rendered_prompt);
#endif
            job->metrics.prompt_tokens = prompt_tokens;
            job->metrics.tokenize_ms = double(qwen_app::profile_elapsed_ns(t0)) / 1e6;

            if (prompt_tokens == 0 || std::uint64_t(job->req.ps5_test_pos_base) + prompt_tokens >= n_ctx_live) {
                job->ok = false;
                job->http_status = 400;
                job->error_type = "invalid_request_error";
                job->error_code = "context_length_exceeded";
                job->error_message = "Prompt length " + std::to_string(prompt_tokens) +
                    " exceeds available context window " + std::to_string(n_ctx_live);
                return;
            }

            struct RequestGpuBoundary {
                bool completed = false;
                RequestGpuBoundary() { qwen_native_driver_begin(); }
                void complete() {
                    qwen_native_driver_complete();
                    completed = true;
                }
                ~RequestGpuBoundary() {
                    if (!completed) qwen_native_driver_retain();
                }
            } request_gpu_boundary;

            if (!first_request_pending) {
                qwen_app_row_cache_select(true, false);
                qwen_app_protection_begin(true, false);
                qwen_app_route_phase(false);
            }
            first_request_pending = false;

            const std::uint32_t max_out = std::min<std::uint32_t>(
                job->req.max_tokens > 0 ? job->req.max_tokens : 1u,
                n_ctx_live - static_cast<std::uint32_t>(job->req.ps5_test_pos_base + prompt_tokens));

            const auto t_pre = qwen_app::ProfileClock::now();
            bool force_cold_prefill = false;
#if defined(GLIMMER15_NATIVE_TITLE)
            struct StrictDeterminismReqGuard {
                glimmer15_dual::DualPipelineClient * dual_cli = nullptr;
                StrictDeterminismReqGuard(bool en, glimmer15_dual::DualPipelineClient * cli) noexcept : dual_cli(cli) {
                    if (qwen_vk_set_strict_fp16_determinism) qwen_vk_set_strict_fp16_determinism(en);
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    if (dual_cli) dual_cli->set_strict_fp16_determinism(en);
#endif
                }
                ~StrictDeterminismReqGuard() {
                    if (qwen_vk_set_strict_fp16_determinism) qwen_vk_set_strict_fp16_determinism(false);
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    if (dual_cli) dual_cli->set_strict_fp16_determinism(false);
#endif
                }
            } strict_det_guard(
                job->req.ps5_strict_determinism,
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) ? &glimmer15_dual_client : nullptr
#else
                nullptr
#endif
            );
            mtp_decoder.stats_.prior_reasoning_pruned += job->req.stripped_reasoning_turns;
            mtp_decoder.stats_.duplicate_turns_collapsed += job->req.collapsed_duplicate_turns;
            if (qwen_context_set_full_logits_mode) {
                bool need_full_prefill_logits =
                    !job->req.gbnf_grammar.empty() ||
                    !job->req.sampling.is_pure_greedy() ||
                    job->req.prior_rut_detected;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) {
                    const bool pf_q4sk =
                        !job->req.sampling.is_pure_greedy() &&
                        !job->req.prior_rut_detected &&
                        job->req.gbnf_grammar.empty();
                    glimmer15_dual_client.set_prefill_compact_sample(pf_q4sk);
                    if (pf_q4sk) {
                        need_full_prefill_logits = false;
                    }
                }
#endif
                qwen_context_set_full_logits_mode(context, need_full_prefill_logits);
            }
            if (job->req.ps5_reset_session) {
                force_cold_prefill = true;
                prefix_cache.invalidate_live_kv();
                llama_memory_clear(llama_get_memory(context), true);
                glimmer15::glimmer15_tiered_kv_1m().reset();
                qwen_api_opt::glimmer15_session_drafter().reset_session();
                if (qwen_glim_eagle1l_reset_kv) {
                    qwen_glim_eagle1l_reset_kv();
                }
                if (qwen_glim_dflash2_reset_kv) {
                    qwen_glim_dflash2_reset_kv();
                }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) {
                    (void)glimmer15_dual_client.kv_clear(true);
                }
#endif
            }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head &&
                glimmer15_dual_client.consume_reconnected_flag()) {
                prefix_cache.invalidate_live_kv();
            }
#endif
#endif
            const std::uint32_t req_df_override =
                (job->req.ps5_dflash2_block_tokens & 0xFFu) | ((job->req.ps5_dflash2_max_verify & 0xFFu) << 8u);
            prefix_cache.prefill_cached(
                *engine, n_ctx_live, job->req.rendered_prefix, max_out, job->req.rendered_system_prefix,
                force_cold_prefill, job->req.ps5_spec_mode, req_df_override, job->req.ps5_dflash2_p_min,
                job->req.ps5_test_pos_base);
            job->metrics.prefill_ms = double(qwen_app::profile_elapsed_ns(t_pre)) / 1e6;
            qwen_app_route_phase(true);
            publish_runtime_status();

            auto t_first_token = t0;
            bool have_first_token = false;
            bool stopped_eos = false;
            bool stopped_cancel = false;
            std::vector<llama_token> generated_ids;
            generated_ids.reserve(max_out);
            {
                qwen_api_opt::DecodeAsyncGuard decode_async_guard;
                auto on_emitted_token = [&](llama_token tok_id, const std::string & piece) {
                    generated_ids.push_back(tok_id);
                    ++job->metrics.generated_tokens;
                    if (!have_first_token) {
                        t_first_token = qwen_app::ProfileClock::now();
                        have_first_token = true;
                        job->metrics.ttft_ms = double(qwen_app::profile_elapsed_ns(t0)) / 1e6;
                    } else {
                        job->metrics.decode_ms = double(qwen_app::profile_elapsed_ns(t_first_token)) / 1e6;
                        if (job->metrics.decode_ms > 0.0) {
                            job->metrics.decode_tokens_per_second =
                                (1000.0 * double(job->metrics.generated_tokens - 1)) / job->metrics.decode_ms;
                        }
                    }
                    on_piece(piece);
                };

                bool ran_mtp = false;
                if (job->req.gbnf_grammar.empty() && job->req.sampling.is_pure_greedy() && mtp_decoder.is_synced_at(llama_pos(prompt_tokens))) {
                    ran_mtp = qwen_app::PrefixCacheHelper::generate_with_mtp(
                        *engine,
                        mtp_decoder,
                        max_out,
                        n_ctx_live,
                        [&]() { return job->cancelled.load() || job->disconnected.load(); },
                        on_emitted_token,
                        stopped_eos,
                        stopped_cancel);
                } else if (mtp_decoder.active()) {
                    ++mtp_decoder.stats_.fallback_requests;
                }

                if (!ran_mtp) {
                    std::function<void(std::int32_t, float, std::uint8_t, std::uint8_t)> trace_cb = nullptr;
                    if (job->req.ps5_return_token_trace) {
                        job->ps5_token_trace.clear();
                        job->ps5_token_trace.reserve(std::min<std::uint32_t>(max_out, 2048u));
                        trace_cb = [&job](std::int32_t tid, float mg, std::uint8_t cols, std::uint8_t src) {
                            job->ps5_token_trace.push_back(qwen_api::Ps5TokenTraceEntry{ tid, mg, cols, src });
                        };
                    }
                    qwen_app::PrefixCacheHelper::DualAdoptedSlot0 adopted_s0{};
                    qwen_api::ContinuousJoinContext * active_jc = qwen_api::active_join_context();
                    const bool can_mid_join =
                        (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) &&
                        active_jc != nullptr &&
                        active_jc->pending_ready != nullptr &&
                        active_jc->pop_next_job &&
                        active_jc->begin_job_ctrl &&
                        active_jc->finish_job_ctrl &&
                        !job->req.ps5_reset_session &&
                        !job->req.ps5_strict_determinism &&
                        !job->req.ps5_return_token_trace &&
                        (job->req.ps5_test_pos_base == 0u) &&
                        job->req.gbnf_grammar.empty() &&
                        job->req.lazy_tool_gbnf_grammar.empty() &&
                        !job->req.prior_rut_detected;
                    std::function<bool()> should_join_cb;
                    if (can_mid_join) {
                        std::atomic<bool> * jflag = active_jc->pending_ready;
                        should_join_cb = [jflag]() noexcept { return jflag->load(std::memory_order_acquire); };
                    }
                    const bool ran_target_greedy = qwen_app::PrefixCacheHelper::generate_target_only(
                        *engine,
                        max_out,
                        n_ctx_live,
                        [&]() { return job->cancelled.load() || job->disconnected.load(); },
                        on_emitted_token,
                        [&]() {
                            if (qwen_reset_vk_serialized_flops_cap) {
                                qwen_reset_vk_serialized_flops_cap();
                            }
                        },
                        stopped_eos,
                        stopped_cancel,
                        job->req.gbnf_grammar,
                        &mtp_decoder.stats_,
                        job->req.ps5_spec_mode,
                        std::move(trace_cb),
                        job->req.sampling,
                        job->req.seq_num,
                        job->req.prior_assistant_replies,
                        job->req.prior_rut_detected,
                        job->req.latest_user_content,
                        job->req.atem_direct_user_prefill,
                        job->req.lazy_tool_gbnf_grammar
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                        , (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head)
                              ? &glimmer15_dual_client
                              : nullptr
                        , (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Standalone &&
                           glimmer15_lookahead_client.is_running())
                              ? &glimmer15_lookahead_client
                              : nullptr
#endif
                        , (job->req.ps5_dflash2_block_tokens & 0xFFu) | ((job->req.ps5_dflash2_max_verify & 0xFFu) << 8u)
                        , job->req.ps5_dflash2_p_min
                        , should_join_cb
                        , can_mid_join ? &adopted_s0 : nullptr
                        );
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                    if (adopted_s0.active && active_jc != nullptr) {
                        auto job1 = active_jc->pop_next_job();
                        if (job1) {
                            adopted_s0.tokenize_ms   = job->metrics.tokenize_ms;
                            adopted_s0.prefill_ms    = job->metrics.prefill_ms;
                            adopted_s0.ttft_ms       = job->metrics.ttft_ms.value_or(0.0);
                            adopted_s0.t_start       = t0;
                            adopted_s0.t_first_tok   = t_first_token;
                            adopted_s0.generated_ids = generated_ids;

                            auto make_slot_spec_j = [&](const std::shared_ptr<qwen_api::ApiJob> & j,
                                                        const std::function<void(const std::string &)> & cb) {
                                qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec s{};
                                s.rendered_prompt          = j->req.rendered_prompt;
                                s.rendered_prefix          = j->req.rendered_prefix;
                                s.rendered_system_prefix   = j->req.rendered_system_prefix;
                                s.max_tokens               = j->req.max_tokens;
                                s.spec_mode                = j->req.ps5_spec_mode;
                                s.dflash2_block_tokens     = j->req.ps5_dflash2_block_tokens;
                                s.dflash2_max_verify       = j->req.ps5_dflash2_max_verify;
                                s.dflash2_p_min            = j->req.ps5_dflash2_p_min;
                                s.seq_num                  = j->req.seq_num;
                                s.sampling                 = j->req.sampling;
                                s.prior_assistant_replies  = j->req.prior_assistant_replies;
                                s.latest_user_content      = j->req.latest_user_content;
                                s.atem_direct_user_prefill = j->req.atem_direct_user_prefill;
                                s.is_cancelled             = [j]() { return j->cancelled.load() || j->disconnected.load(); };
                                s.on_piece                 = cb;
                                return s;
                            };
                            auto store_metrics_j = [](const std::shared_ptr<qwen_api::ApiJob> & j,
                                                      const qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec & s) {
                                j->metrics.prompt_tokens            = s.prompt_tokens;
                                j->metrics.generated_tokens         = s.generated_tokens;
                                j->metrics.tokenize_ms              = s.tokenize_ms;
                                j->metrics.prefill_ms               = s.prefill_ms;
                                j->metrics.ttft_ms                  = s.ttft_ms;
                                j->metrics.decode_ms                = s.decode_ms;
                                j->metrics.decode_tokens_per_second = s.decode_tps;
                                j->metrics.total_ms                 = s.total_ms;
                                j->finish_reason                    = (s.stopped_eos || s.stopped_cancel) ? "stop" : "length";
                                j->ok                               = true;
                            };

                            auto piece_cb1 = active_jc->begin_job_ctrl(job1);
                            std::shared_ptr<qwen_api::ApiJob> active_jobs_j[2] = { job, job1 };
                            std::shared_ptr<qwen_api::ApiJob> pending_jobs_j[2]{};
                            auto sj0 = make_slot_spec_j(job, on_piece);
                            auto sj1 = make_slot_spec_j(job1, piece_cb1);
                            std::uint32_t joined_cnt = 1u;

                            auto refill_j = [&](int si, qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec & out_sp) -> bool {
                                auto nj = active_jc->pop_next_job();
                                if (!nj) return false;
                                auto pcb = active_jc->begin_job_ctrl(nj);
                                out_sp = make_slot_spec_j(nj, pcb);
                                pending_jobs_j[si] = nj;
                                mtp_decoder.stats_.prior_reasoning_pruned += nj->req.stripped_reasoning_turns;
                                mtp_decoder.stats_.duplicate_turns_collapsed += nj->req.collapsed_duplicate_turns;
                                ++joined_cnt;
                                return true;
                            };
                            auto finish_j = [&](int si, const qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec & done_sp) {
                                if (active_jobs_j[si]) {
                                    store_metrics_j(active_jobs_j[si], done_sp);
                                    active_jc->finish_job_ctrl(active_jobs_j[si]);
                                }
                                if (pending_jobs_j[si]) {
                                    active_jobs_j[si] = std::move(pending_jobs_j[si]);
                                } else {
                                    active_jobs_j[si].reset();
                                }
                            };

                            const bool joined_ok = qwen_app::PrefixCacheHelper::generate_dual_interleaved_pair(
                                prefix_cache, *engine, n_ctx_live, glimmer15_dual_client, &mtp_decoder.stats_,
                                sj0, sj1, refill_j, finish_j, &adopted_s0);
                            if (joined_ok) {
                                mtp_decoder.stats_.prior_reasoning_pruned += job1->req.stripped_reasoning_turns;
                                mtp_decoder.stats_.duplicate_turns_collapsed += job1->req.collapsed_duplicate_turns;
                                (void)glimmer15_dual_client.ping_tail_status();
                                qwen_app_complete_predictive_expert();
                                request_gpu_boundary.complete();
                                req_ordinal += joined_cnt + 1u;
                                return;
                            }
                            // Safe fallback if capacity exceeded (>14,336 combined): fail job1 explicitly so client never sees empty 200
                            job1->ok = false;
                            job1->http_status = 409;
                            job1->error_type = "server_error";
                            job1->error_message = "Continuous 2-slot join capacity exceeded; retry request";
                            active_jc->finish_job_ctrl(job1);
                            stopped_cancel = true;
                        }
                    }
#endif
                    if (!ran_target_greedy) {
                        for (std::uint32_t step = 0; step < max_out; ++step) {
                            if (job->cancelled.load() || job->disconnected.load()) {
                                stopped_cancel = true;
                                break;
                            }
                            if (qwen_reset_vk_serialized_flops_cap) {
                                qwen_reset_vk_serialized_flops_cap();
                            }
                            const auto tok = engine->next();
                            qwen_app_protection_commit();
                            if (tok.end_of_generation) {
                                stopped_eos = true;
                                break;
                            }
                            on_emitted_token(tok.id, tok.piece);
                            if (job->cancelled.load() || job->disconnected.load()) {
                                stopped_cancel = true;
                                break;
                            }
                        }
                    }
                }
            }
#if defined(GLIMMER15_NATIVE_TITLE)
            if (!stopped_cancel && !generated_ids.empty() && n_ctx_live <= 4096u) {
                (void)prefix_cache.capture_turn_end(*engine, generated_ids, n_ctx_live);
            }
            if (job->req.ps5_test_pos_base > 0u) {
                engine->finish();
            }
            prefix_cache.finish_request(*engine, generated_ids, stopped_cancel);
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Head) {
                (void)glimmer15_dual_client.ping_tail_status();
            } else if (glimmer15_kv_vault_client.is_configured()) {
                (void)glimmer15_kv_vault_client.ping_status();
            }
#endif
#else
            if (!stopped_cancel && !generated_ids.empty()) {
                (void)prefix_cache.capture_turn_end(*engine, generated_ids, n_ctx_live);
            }
            engine->finish();
#endif
            qwen_app_complete_predictive_expert();
            request_gpu_boundary.complete();
            if (qwen_p4_prewarm_enabled && qwen_app_moe_save_residency) {
                std::uint32_t act_s = 0, occ_s = 0, pw_s = 0, pw_prim = 0, pw_part = 0;
                double pw_ms = 0.0;
                std::uint64_t pw_saves = 0;
                if (qwen_app_moe_prewarm_stats) {
                    qwen_app_moe_prewarm_stats(&act_s, &occ_s, &pw_s, &pw_prim, &pw_part, &pw_ms, &pw_saves);
                }
                if (act_s > 0 && occ_s >= (act_s * 3u) / 4u && (pw_saves == 0 || ((req_ordinal + 1u) % 8u) == 0u)) {
                    (void)qwen_app_moe_save_residency(qwen_p4_residency_path.c_str());
                }
            }

            job->metrics.total_ms = double(qwen_app::profile_elapsed_ns(t0)) / 1e6;
            job->finish_reason = (stopped_eos || stopped_cancel) ? "stop" : "length";
            job->ok = true;
            ++req_ordinal;
        };

        auto execute_api_job_pair_continuous = [&](const std::shared_ptr<qwen_api::ApiJob> & job0,
                                                   const std::function<void(const std::string &)> & on_piece0,
                                                   const std::shared_ptr<qwen_api::ApiJob> & job1,
                                                   const std::function<void(const std::string &)> & on_piece1,
                                                   const qwen_api::PopNextJobFn & pop_next_job,
                                                   const std::function<std::function<void(const std::string &)>(const std::shared_ptr<qwen_api::ApiJob> &)> & begin_job_ctrl,
                                                   const qwen_api::FinishJobFn & finish_job_ctrl) -> bool {
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
            if (glimmer15_dual_cfg.role != glimmer15_dual::PipelineRole::Head) {
                return false;
            }
            if (!job0 || !job1 ||
                job0->cancelled.load() || job0->disconnected.load() ||
                job1->cancelled.load() || job1->disconnected.load() ||
                !engine_initialized || !engine || engine->failed() || qwen_native_faulted()) {
                return false;
            }
            struct PairStatusPublishGuard {
                std::function<void()> publish;
                ~PairStatusPublishGuard() {
                    try { if (publish) publish(); } catch (...) {}
                }
            } status_guard{publish_runtime_status};

            qwen_app_select_Q2_reader(1);
            qwen_app_select_Q2_bundle(false);
            qwen_app_select_Q2_normal_IO(0);
            qwen_app_complete_predictive_expert();

            struct PairGpuBoundary {
                bool completed = false;
                PairGpuBoundary() { qwen_native_driver_begin(); }
                void complete() {
                    qwen_native_driver_complete();
                    completed = true;
                }
                ~PairGpuBoundary() {
                    if (!completed) qwen_native_driver_retain();
                }
            } pair_gpu_boundary;

            if (!first_request_pending) {
                qwen_app_row_cache_select(true, false);
                qwen_app_protection_begin(true, false);
                qwen_app_route_phase(false);
            }
            first_request_pending = false;

            auto make_slot_spec = [&](const std::shared_ptr<qwen_api::ApiJob> & j,
                                      const std::function<void(const std::string &)> & cb) {
                qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec s{};
                s.rendered_prompt          = j->req.rendered_prompt;
                s.rendered_prefix          = j->req.rendered_prefix;
                s.rendered_system_prefix   = j->req.rendered_system_prefix;
                s.max_tokens               = j->req.max_tokens;
                s.spec_mode                = j->req.ps5_spec_mode;
                s.dflash2_block_tokens     = j->req.ps5_dflash2_block_tokens;
                s.dflash2_max_verify       = j->req.ps5_dflash2_max_verify;
                s.dflash2_p_min            = j->req.ps5_dflash2_p_min;
                s.seq_num                  = j->req.seq_num;
                s.sampling                 = j->req.sampling;
                s.prior_assistant_replies  = j->req.prior_assistant_replies;
                s.latest_user_content      = j->req.latest_user_content;
                s.atem_direct_user_prefill = j->req.atem_direct_user_prefill;
                s.is_cancelled             = [j]() { return j->cancelled.load() || j->disconnected.load(); };
                s.on_piece                 = cb;
                return s;
            };
            auto store_slot_metrics = [](const std::shared_ptr<qwen_api::ApiJob> & j,
                                         const qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec & s) {
                j->metrics.prompt_tokens            = s.prompt_tokens;
                j->metrics.generated_tokens         = s.generated_tokens;
                j->metrics.tokenize_ms              = s.tokenize_ms;
                j->metrics.prefill_ms               = s.prefill_ms;
                j->metrics.ttft_ms                  = s.ttft_ms;
                j->metrics.decode_ms                = s.decode_ms;
                j->metrics.decode_tokens_per_second = s.decode_tps;
                j->metrics.total_ms                 = s.total_ms;
                j->finish_reason                    = (s.stopped_eos || s.stopped_cancel) ? "stop" : "length";
                j->ok                               = true;
            };

            std::shared_ptr<qwen_api::ApiJob> active_jobs[2] = { job0, job1 };
            std::shared_ptr<qwen_api::ApiJob> pending_jobs[2]{};
            auto s0 = make_slot_spec(job0, on_piece0);
            auto s1 = make_slot_spec(job1, on_piece1);
            std::uint32_t served_cnt = 2u;

            std::function<bool(int, qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec &)> refill_cb;
            std::function<void(int, const qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec &)> finish_cb;
            if (pop_next_job && begin_job_ctrl && finish_job_ctrl) {
                refill_cb = [&](int si, qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec & out_sp) -> bool {
                    auto nj = pop_next_job();
                    if (!nj) return false;
                    auto piece_cb = begin_job_ctrl(nj);
                    out_sp = make_slot_spec(nj, piece_cb);
                    pending_jobs[si] = nj;
                    mtp_decoder.stats_.prior_reasoning_pruned += nj->req.stripped_reasoning_turns;
                    mtp_decoder.stats_.duplicate_turns_collapsed += nj->req.collapsed_duplicate_turns;
                    ++served_cnt;
                    return true;
                };
                finish_cb = [&](int si, const qwen_app::PrefixCacheHelper::DualInterleavedSlotSpec & done_sp) {
                    if (active_jobs[si]) {
                        store_slot_metrics(active_jobs[si], done_sp);
                        finish_job_ctrl(active_jobs[si]);
                    }
                    if (pending_jobs[si]) {
                        active_jobs[si] = std::move(pending_jobs[si]);
                    } else {
                        active_jobs[si].reset();
                    }
                };
            }

            if (!qwen_app::PrefixCacheHelper::generate_dual_interleaved_pair(
                    prefix_cache, *engine, n_ctx_live, glimmer15_dual_client, &mtp_decoder.stats_, s0, s1,
                    refill_cb, finish_cb)) {
                pair_gpu_boundary.complete();
                return false;
            }

            mtp_decoder.stats_.prior_reasoning_pruned += job0->req.stripped_reasoning_turns + job1->req.stripped_reasoning_turns;
            mtp_decoder.stats_.duplicate_turns_collapsed += job0->req.collapsed_duplicate_turns + job1->req.collapsed_duplicate_turns;
            if (!finish_cb) {
                store_slot_metrics(active_jobs[0], s0);
                store_slot_metrics(active_jobs[1], s1);
            }

            (void)glimmer15_dual_client.ping_tail_status();
            qwen_app_complete_predictive_expert();
            pair_gpu_boundary.complete();
            req_ordinal += served_cnt;
            return true;
#else
            (void)job0; (void)on_piece0; (void)job1; (void)on_piece1;
            (void)pop_next_job; (void)begin_job_ctrl; (void)finish_job_ctrl;
            return false;
#endif
        };

        auto execute_api_job_pair = [&](const std::shared_ptr<qwen_api::ApiJob> & job0,
                                        const std::function<void(const std::string &)> & on_piece0,
                                        const std::shared_ptr<qwen_api::ApiJob> & job1,
                                        const std::function<void(const std::string &)> & on_piece1) -> bool {
            return execute_api_job_pair_continuous(job0, on_piece0, job1, on_piece1, {}, {}, {});
        };

        auto on_api_ready = [&](const Json & info) {
            try {
                write_fresh_report(qwen_active_runtime_dir + "/openai-api-ready.json", info);
            } catch (...) {}
        };

        auto status_extra = [&]() -> Json {
            Json ex;
            {
                std::lock_guard<std::mutex> lk(runtime_status_mutex);
                ex = cached_runtime_status;
            }
            if (ex.contains("prefix_cache") && ex["prefix_cache"].is_object()) {
                ex["prefix_cache"]["available_direct_bytes"] = qwen_api_opt::query_available_direct_bytes();
                ex["prefix_cache"]["available_flexible_bytes"] = qwen_api_opt::query_available_flexible_bytes();
            }
#if defined(GLIMMER15_NATIVE_TITLE)
            if (ex.contains("mtp_speculative") && ex["mtp_speculative"].is_object()) {
                ex["mtp_speculative"]["session_corpus_tokens"] = qwen_api_opt::glimmer15_session_drafter().corpus_size();
            }
#endif
            return ex;
        };

        auto on_server_idle = [&]() {
            bool changed = false;
            if (prefix_cache.persist_one_dirty_slot_if_any()) {
                changed = true;
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (glimmer15_kv_vault_client.is_configured()) {
                    (void)glimmer15_kv_vault_client.ping_status();
                }
#endif
            }
            if (qwen_p4_prewarm_enabled && qwen_app_moe_save_residency) {
                std::uint32_t act_s = 0, occ_s = 0, pw_s = 0, pw_prim = 0, pw_part = 0;
                double pw_ms = 0.0;
                std::uint64_t pw_saves = 0;
                if (qwen_app_moe_prewarm_stats) {
                    qwen_app_moe_prewarm_stats(&act_s, &occ_s, &pw_s, &pw_prim, &pw_part, &pw_ms, &pw_saves);
                }
                if (act_s > 0 && occ_s >= (act_s * 3u) / 4u && pw_saves == 0) {
                    if (qwen_app_moe_save_residency(qwen_p4_residency_path.c_str())) {
                        changed = true;
                    }
#if defined(QWEN4_NATIVE_TITLE)
                    if (qwen_shadow_save_coact) {
                        (void)qwen_shadow_save_coact(qwen_p4_coact_path.c_str());
                    }
#endif
                }
            }
            if (changed) {
                publish_runtime_status();
            }
        };

#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && !defined(_WIN32)
        if (glimmer15_dual_cfg.role == glimmer15_dual::PipelineRole::Tail) {
            glimmer15_dual::ignore_sigpipe_once();
            ggml_set_abort_callback([](const char * msg) {
                char buf[640];
                std::snprintf(buf, sizeof(buf), "ggml_abort_cb %s", msg ? msg : "null");
                qwen_native_stage(buf);
                glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
            });
            std::set_terminate([]() {
                const char * what_str = "unknown";
                char buf[640];
                if (auto ep = std::current_exception()) {
                    try {
                        std::rethrow_exception(ep);
                    } catch (const std::exception & e) {
                        what_str = e.what();
                    } catch (...) {
                        what_str = "non_std_exception";
                    }
                } else {
                    what_str = "no_active_exception";
                }
                std::snprintf(buf, sizeof(buf), "tail_std_terminate %s", what_str);
                qwen_native_stage(buf);
                glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
                qwen_native_halt("backend_abort");
            });

            // Background HTTP telemetry server on :8088 (/health, /v1/models, /api/status)
            httplib::Server tail_http;
            tail_http.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
                Json body = {
                    {"status", qwen_native_faulted() ? "faulted" : "ok"},
                    {"pipeline_role", "tail"},
                    {"model", api_model_id},
                    {"n_ctx", n_ctx_live},
                    {"resident_trunk_layers", glimmer15_n_layers_live},
                    {"dflash2_loaded", (qwen_glim_dflash2_is_ready ? qwen_glim_dflash2_is_ready() : false)},
                    {"rpc_port", glimmer15_dual_cfg.rpc_port},
                    {"pid", qwen_api::current_process_id()}
                };
                res.set_content(qwen_api::safe_json_dump(body) + "\n", "application/json");
            });
            tail_http.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
                Json body = {
                    {"object", "list"},
                    {"data", Json::array({
                        {{"id", api_model_id}, {"object", "model"}, {"owned_by", "ps5-dual-tail"}}
                    })}
                };
                res.set_content(qwen_api::safe_json_dump(body) + "\n", "application/json");
            });
            tail_http.Get("/api/status", [&](const httplib::Request &, httplib::Response & res) {
                Json rt;
                {
                    std::lock_guard<std::mutex> lk(runtime_status_mutex);
                    rt = cached_runtime_status;
                }
                Json body = {
                    {"status", qwen_native_faulted() ? "faulted" : "ok"},
                    {"pipeline_role", "tail"},
                    {"model", api_model_id},
                    {"n_ctx", n_ctx_live},
                    {"rpc_port", glimmer15_dual_cfg.rpc_port},
                    {"runtime", std::move(rt)},
                    {"extra", status_extra()}
                };
                res.set_content(qwen_api::safe_json_dump(body) + "\n", "application/json");
            });
            std::thread tail_http_thread([&]() {
                (void)tail_http.listen(api_bind.c_str(), api_port);
            });
            tail_http_thread.detach();

            // Main-thread persistent TCP_NODELAY binary RPC server on :8089 (preserves DeviceBufferBudget owner thread!)
            const int listen_fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            if (listen_fd < 0) {
                throw std::runtime_error("Dual-PS5 Tail failed to create RPC listen socket");
            }
            int one = 1;
            (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            struct sockaddr_in bind_addr{};
            bind_addr.sin_family = AF_INET;
            bind_addr.sin_port   = htons(static_cast<std::uint16_t>(glimmer15_dual_cfg.rpc_port));
            if (::inet_pton(AF_INET, api_bind.c_str(), &bind_addr.sin_addr) <= 0) {
                bind_addr.sin_addr.s_addr = htonl(INADDR_ANY);
            }
            if (::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&bind_addr), sizeof(bind_addr)) != 0 ||
                ::listen(listen_fd, 8) != 0) {
                ::close(listen_fd);
                throw std::runtime_error("Dual-PS5 Tail failed to bind/listen on pipeline_rpc_port");
            }

            on_api_ready(Json{
                {"status", "ready"},
                {"pipeline_role", "tail"},
                {"model", api_model_id},
                {"http_port", api_port},
                {"rpc_port", glimmer15_dual_cfg.rpc_port},
                {"n_ctx", n_ctx_live},
                {"resident_trunk_layers", glimmer15_n_layers_live},
                {"dflash2_loaded", (qwen_glim_dflash2_is_ready ? qwen_glim_dflash2_is_ready() : false)},
                {"pid", qwen_api::current_process_id()}
            });
            qwen_native_stage("dual_tail_rpc_ready");

            const llama_vocab * tail_vocab = llama_model_get_vocab(model);
            const std::uint32_t tail_n_vocab = static_cast<std::uint32_t>(
                std::max(1028, tail_vocab ? llama_vocab_n_tokens(tail_vocab) : 202048));
            llama_memory_t tail_mem = llama_get_memory(context);
            llama_batch_ext * tail_batch = llama_batch_ext_init(context);
            if (!tail_batch) {
                ::close(listen_fd);
                throw std::runtime_error("Dual-PS5 Tail llama_batch_ext_init failed");
            }

            // Pre-allocate reusable Tail RPC workspaces once (0 heap allocations per chunk / decode step)
            static constexpr std::uint32_t kTailTapDeqSubCols         = 32u;
            static constexpr std::uint32_t kTailTapStageMaxCols       = 512u; // 38.99 MiB async dequant stage (matches kDualMaxPrefill)
            static constexpr std::size_t   kTailMaxPrefixSlots        = 1u;   // 1 hot RAM staging slot + 32 NVMe SSD slots (maximizes Tail Direct RAM headroom)
            static constexpr std::size_t   kTailMaxSsdPrefixSlots     = 32u;  // Wave 2 Plan 8: symmetric 32-workspace Tail NVMe SSD cache
            static constexpr std::size_t   kTailMinDirectReserveBytes = (1408u << 20); // >= 1,408 MiB free Direct RAM floor (+384 MiB above OS floor)
            static constexpr std::uint64_t kTailMaxSsdTotalBytes      = (8192ull << 20); // <= 8 GiB bounded NVMe SSD cache
            struct TailPrefillRxSlot {
                std::vector<float>        x27_f32;
                std::vector<std::uint8_t> x27_q16;
                std::vector<std::uint8_t> tap_raw;
            };
            TailPrefillRxSlot pf_rx_slots[2];
            for (int si = 0; si < 2; ++si) {
                pf_rx_slots[si].x27_f32.resize(std::size_t(glimmer15_dual::kDualMaxPrefill) * glimmer15_dual::kDualEmbdDim);
                pf_rx_slots[si].x27_q16.resize(std::size_t(glimmer15_dual::kDualMaxPrefill) * glimmer15_dual::kDualX27Q16Bytes);
                pf_rx_slots[si].tap_raw.resize(std::size_t(glimmer15_dual::kDualMaxPrefill) * glimmer15_dual::kDualTapQ4Bytes);
            }
            auto & x27_buf     = pf_rx_slots[0].x27_f32;
            auto & x27_q16_buf = pf_rx_slots[0].x27_q16;
            auto & tap_q8_buf  = pf_rx_slots[0].tap_raw;
            std::vector<float> tap_f32_buf(std::size_t(kTailTapDeqSubCols) * glimmer15_dual::kDualTapFloats);
            std::vector<float> tap_f32_stage(std::size_t(kTailTapStageMaxCols) * glimmer15_dual::kDualTapFloats);
            std::vector<float> tx_logits_buf(std::size_t(glimmer15_dual::kDualMaxVerifyCols) * tail_n_vocab);

            struct TailPrefillPrefetchedMsg {
                bool                              has_header            = false;
                bool                              prefill_payload_ready = false;
                bool                              eof_or_err            = false;
                int                               slot_idx              = 0;
                std::size_t                       rx_bytes_added        = 0u;
                glimmer15_dual::DualRpcReqHeader  req{};
            };

            // Item 1B: Double-Buffered Background 1GbE Prefill Receiver + AVX2 Q16_0 Dequantizer!
            // Overlaps Chunk `k+1`'s 65-125 ms 1GbE receive + Q16_0 dequantization 100% behind Main Tail Thread's
            // Chunk `k` Vulkan GPU execution while keeping 100% of `llama_context` / RADV calls on Main Tail Thread.
            struct TailPrefillRxPrefetcher {
                std::mutex               mtx;
                std::condition_variable  cv;
                std::condition_variable  done_cv;
                int                      cfd      = -1;
                int                      slot_idx = 0;
                TailPrefillRxSlot *      slot     = nullptr;
                TailPrefillPrefetchedMsg result{};
                bool                     armed    = false;
                bool                     ready    = false;
                bool                     stop     = false;
                std::thread              th;

                TailPrefillRxPrefetcher() {
                    th = std::thread([this]() {
                        for (;;) {
                            int local_fd = -1;
                            int local_slot_idx = 0;
                            TailPrefillRxSlot * local_slot = nullptr;
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv.wait(lk, [&]() { return stop || armed; });
                                if (stop && !armed) return;
                                local_fd       = cfd;
                                local_slot_idx = slot_idx;
                                local_slot     = slot;
                            }

                            TailPrefillPrefetchedMsg out{};
                            out.slot_idx = local_slot_idx;
                            if (local_fd < 0 || !local_slot ||
                                !glimmer15_dual::recv_all_exact(local_fd, &out.req, sizeof(out.req)) ||
                                out.req.magic != glimmer15_dual::kDualReqMagic) {
                                out.eof_or_err = true;
                            } else {
                                out.has_header     = true;
                                out.rx_bytes_added = sizeof(out.req) + out.req.payload_bytes;
                                if (out.req.cmd == glimmer15_dual::kDualCmdPrefillChunk) {
                                    const std::int32_t  pbase   = out.req.arg0;
                                    const std::uint32_t cnt     = static_cast<std::uint32_t>(out.req.arg1);
                                    const std::uint32_t t_off   = out.req.arg2 & 0xFFFu;
                                    const std::uint32_t t_cnt   = (out.req.arg2 >> 12u) & 0xFFFu;
                                    const bool          x27_q16 = (out.req.flags & glimmer15_dual::kDualPrefillFlagX27Q16) != 0u;
                                    const bool          taps_q4 = (out.req.flags & glimmer15_dual::kDualPrefillFlagTapsQ4) != 0u;
                                    const std::size_t   x27_wb  = x27_q16
                                        ? (std::size_t(cnt) * glimmer15_dual::kDualX27Q16Bytes)
                                        : (std::size_t(cnt) * glimmer15_dual::kDualEmbdDim * sizeof(float));
                                    const std::size_t   tap_sb  = taps_q4
                                        ? glimmer15_dual::kDualTapQ4Bytes
                                        : glimmer15_dual::kDualTapQ8Bytes;
                                    const std::size_t   tap_wb  = std::size_t(t_cnt) * tap_sb;
                                    if (pbase < 0 || cnt == 0u || cnt > glimmer15_dual::kDualMaxPrefill ||
                                        t_off + t_cnt > cnt || out.req.payload_bytes != x27_wb + tap_wb) {
                                        out.eof_or_err = true;
                                    } else {
                                        if (tap_wb > local_slot->tap_raw.size()) {
                                            try { local_slot->tap_raw.resize(tap_wb); } catch (...) { out.eof_or_err = true; }
                                        }
                                        if (!out.eof_or_err && x27_q16) {
                                            if (!glimmer15_dual::recv_all_exact(local_fd, local_slot->x27_q16.data(), x27_wb) ||
                                                (tap_wb > 0u && !glimmer15_dual::recv_all_exact(local_fd, local_slot->tap_raw.data(), tap_wb))) {
                                                out.eof_or_err = true;
                                            } else {
                                                glimmer15_dual::dequantize_q16_0_span_f32(
                                                    local_slot->x27_q16.data(),
                                                    cnt * glimmer15_dual::kDualEmbdDim,
                                                    local_slot->x27_f32.data());
                                                out.prefill_payload_ready = true;
                                            }
                                        } else if (!out.eof_or_err) {
                                            if (!glimmer15_dual::recv_all_exact(local_fd, local_slot->x27_f32.data(), x27_wb) ||
                                                (tap_wb > 0u && !glimmer15_dual::recv_all_exact(local_fd, local_slot->tap_raw.data(), tap_wb))) {
                                                out.eof_or_err = true;
                                            } else {
                                                out.prefill_payload_ready = true;
                                            }
                                        }
                                    }
                                }
                            }

                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                result = out;
                                armed  = false;
                                ready  = true;
                            }
                            done_cv.notify_one();
                        }
                    });
                }
                ~TailPrefillRxPrefetcher() {
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        stop = true;
                    }
                    cv.notify_one();
                    if (th.joinable()) th.join();
                }
                void start_prefetch(int fd, int next_slot_idx, TailPrefillRxSlot * dst_slot) {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        done_cv.wait(lk, [&]() { return !armed; });
                        cfd      = fd;
                        slot_idx = next_slot_idx;
                        slot     = dst_slot;
                        result   = {};
                        ready    = false;
                        armed    = true;
                    }
                    cv.notify_one();
                }
                bool consume_if_active(TailPrefillPrefetchedMsg & out) {
                    std::unique_lock<std::mutex> lk(mtx);
                    if (!armed && !ready) return false;
                    done_cv.wait(lk, [&]() { return !armed; });
                    out    = result;
                    result = {};
                    ready  = false;
                    return true;
                }
                void wait_and_reset() noexcept {
                    std::unique_lock<std::mutex> lk(mtx);
                    done_cv.wait(lk, [&]() { return !armed; });
                    result = {};
                    ready  = false;
                    cfd    = -1;
                    slot   = nullptr;
                }
            } tail_rx_prefetcher;

            struct TailPrefillDeqWorker {
                std::mutex              mtx;
                std::condition_variable cv;
                std::condition_variable done_cv;
                std::function<void()>   job;
                bool                    busy = false;
                bool                    stop = false;
                std::thread             th;

                TailPrefillDeqWorker() {
                    th = std::thread([this]() {
                        for (;;) {
                            std::function<void()> fn;
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv.wait(lk, [&]() { return stop || busy; });
                                if (stop && !busy) return;
                                fn = std::move(job);
                            }
                            if (fn) fn();
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                busy = false;
                            }
                            done_cv.notify_one();
                        }
                    });
                }
                ~TailPrefillDeqWorker() {
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        stop = true;
                    }
                    cv.notify_one();
                    if (th.joinable()) th.join();
                }
                void run_async(std::function<void()> fn) {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        done_cv.wait(lk, [&]() { return !busy; });
                        job  = std::move(fn);
                        busy = true;
                    }
                    cv.notify_one();
                }
                void wait() {
                    std::unique_lock<std::mutex> lk(mtx);
                    done_cv.wait(lk, [&]() { return !busy; });
                }
            } tail_deq_worker;

            struct TailBatchExtHdrView {
                std::size_t  n_tokens_max;
                std::size_t  n_embd_inp;
                std::size_t  n_embd_inp_enc;
                std::size_t  n_embd_state;
                llama_seq_id n_seq_max;
                void *       mem;
                llama_token  n_vocab_hdr;
                std::size_t  n_pos_per_embd;
            };
            auto * tail_bhdr = reinterpret_cast<TailBatchExtHdrView *>(tail_batch);
            const bool can_tail_tree =
                (tail_bhdr != nullptr) &&
                (tail_mem != nullptr) &&
                (tail_bhdr->n_tokens_max == llama_n_batch(context)) &&
                (tail_bhdr->n_embd_inp == 6656u) &&
                (tail_bhdr->n_embd_state == 0u) &&
                (tail_bhdr->n_seq_max >= 1 && tail_bhdr->n_seq_max <= 64) &&
                (tail_bhdr->mem == static_cast<void *>(tail_mem)) &&
                (tail_bhdr->n_vocab_hdr == static_cast<llama_token>(tail_n_vocab));
            if (can_tail_tree && tail_bhdr->n_seq_max < 4) {
                tail_bhdr->n_seq_max = 4;
            }

            qwen_api_opt::DirectBuffer tail_live_swa_buf;
            tail_live_swa_buf.set_large_sizing(64u << 20, 2u << 20);
            std::size_t tail_live_swa_bytes = 0u;
            std::size_t tail_live_swa_len   = 0u;
            llama_pos   tail_live_swa_pmin  = -1;

            struct TailKeyedPrefixSlot {
                bool                       valid = false;
                std::uint64_t              token_hash = 0u;
                std::uint32_t              token_count = 0u;
                std::uint64_t              last_used = 0u;
                llama_pos                  min_pos = -1;
                llama_pos                  max_pos = -1;
                std::size_t                state_size = 0u;
                qwen_api_opt::DirectBuffer state_buf;
                std::vector<std::uint8_t>  df2_kv_snap; // Stage 3B (Plan 10): 5-layer DFlash-2 Q8_0/Q4_0 KV + shortlist snapshot
            };
            std::array<TailKeyedPrefixSlot, kTailMaxPrefixSlots> tail_slots{};
            for (std::size_t si = 0u; si < kTailMaxPrefixSlots; ++si) {
                tail_slots[si].state_buf.set_large_sizing((si == 0u) ? (640u << 20) : (256u << 20), 2u << 20);
            }
            std::uint64_t tail_slot_lru = 0u;
            std::vector<std::uint8_t> tail_df2_io_scratch;

            // Stage 3B (Plan 10 + Plan 11 + Plan 12A): 16-Slot Tail NVMe SSD Prefix + DFlash-2 KV Store!
            // Synchronizes Head's 16-slot NVMe SSD prefix store with Tail's 24L KV + 5L DFlash-2 KV across
            // 5..16 workspaces while maintaining >= 1,472 MiB free Direct RAM on Tail at all times.
            #pragma pack(push, 1)
            struct TailSsdFileHeader {
                char          magic[8];       // "MG2TLKV1"
                std::uint32_t version;        // 1
                std::uint32_t n_ctx;
                std::uint64_t token_hash;
                std::uint32_t token_count;
                std::int32_t  min_pos;
                std::int32_t  max_pos;
                std::uint32_t reserved;
                std::uint64_t state_size;
                std::uint64_t df2_snap_size;
                std::uint64_t checksum;
            };
            #pragma pack(pop)
            struct TailSsdIndexEntry {
                bool          valid = false;
                std::uint64_t token_hash = 0u;
                std::uint32_t token_count = 0u;
                llama_pos     min_pos = -1;
                llama_pos     max_pos = -1;
                std::size_t   state_size = 0u;
                std::size_t   df2_snap_size = 0u;
                std::uint64_t checksum = 0u;
                std::uint32_t use_count = 1u;
                std::uint64_t last_used = 0u;
            };
            std::array<TailSsdIndexEntry, kTailMaxSsdPrefixSlots> tail_ssd_index{};
            std::uint64_t tail_ssd_age_tick = 0u;
            auto touch_tail_ssd_aged_lfu = [&](TailSsdIndexEntry & ie, std::uint64_t tick) noexcept {
                ie.last_used = tick;
                if (ie.use_count < 65535u) ++ie.use_count;
                if ((++tail_ssd_age_tick & 31ull) == 0ull) {
                    for (auto & te : tail_ssd_index) {
                        if (te.valid && te.use_count > 1u) {
                            te.use_count = (te.use_count + 1u) >> 1u;
                        }
                    }
                }
            };
            std::string tail_ssd_dir;
            if (qwen_p3_ssd_prefix_enabled) {
                // Note: On PS5 PPSA99195, `/app0/glimmer15-runtime` is a writable nullfs mount (`rdonly=0`) backed
                // directly by `/data/ai/ps5-muse-glimmer-1.5/glimmer15-runtime` on the PCIe 4.0 NVMe SSD!
                if (!qwen_p3_ssd_prefix_dir.empty()) {
                    tail_ssd_dir = qwen_p3_ssd_prefix_dir + "-tail";
                } else if (!qwen_active_runtime_dir.empty()) {
                    tail_ssd_dir = qwen_active_runtime_dir + "/tail-prefix-ssd";
                }
            }
            auto tail_ssd_slot_path = [&](std::size_t idx) -> std::string {
                char fn[32];
                std::snprintf(fn, sizeof(fn), "/slot_%02zu.bin", idx);
                return tail_ssd_dir + fn;
            };
            auto tail_ssd_fast_checksum = [](const std::uint8_t * st_p, std::size_t st_n,
                                             const std::uint8_t * df_p, std::size_t df_n) noexcept -> std::uint64_t {
                std::uint64_t h = 0xCBF29CE484222325ull ^ st_n ^ (df_n << 16u);
                if (st_p && st_n > 0u) {
                    const std::size_t step = std::max<std::size_t>(1u, st_n / 4096u);
                    for (std::size_t i = 0u; i < st_n; i += step) {
                        h ^= st_p[i];
                        h *= 0x100000001B3ull;
                    }
                    h ^= st_p[st_n - 1u];
                    h *= 0x100000001B3ull;
                }
                if (df_p && df_n > 0u) {
                    const std::size_t step = std::max<std::size_t>(1u, df_n / 1024u);
                    for (std::size_t i = 0u; i < df_n; i += step) {
                        h ^= df_p[i];
                        h *= 0x100000001B3ull;
                    }
                }
                return h;
            };
            auto tail_write_all_fd = [](int fd, const void * src, std::size_t total) noexcept -> bool {
                const auto * p = static_cast<const std::uint8_t *>(src);
                std::size_t done = 0u;
                while (done < total) {
                    const std::size_t chunk = std::min<std::size_t>(total - done, 16u << 20);
                    const ssize_t w = ::write(fd, p + done, chunk);
                    if (w <= 0) return false;
                    done += static_cast<std::size_t>(w);
                }
                return true;
            };
            auto tail_read_all_fd = [](int fd, void * dst, std::size_t total) noexcept -> bool {
                auto * p = static_cast<std::uint8_t *>(dst);
                std::size_t done = 0u;
                while (done < total) {
                    const std::size_t chunk = std::min<std::size_t>(total - done, 16u << 20);
                    const ssize_t r = ::read(fd, p + done, chunk);
                    if (r <= 0) return false;
                    done += static_cast<std::size_t>(r);
                }
                return true;
            };
            if (!tail_ssd_dir.empty()) {
                (void)::mkdir(tail_ssd_dir.c_str(), 0755);
                for (std::size_t si = 0u; si < kTailMaxSsdPrefixSlots; ++si) {
                    const std::string sp = tail_ssd_slot_path(si);
                    const int sfd = ::open(sp.c_str(), O_RDONLY, 0);
                    if (sfd < 0) continue;
                    TailSsdFileHeader sh{};
                    const bool hdr_ok = tail_read_all_fd(sfd, &sh, sizeof(sh));
                    const off_t fsz = ::lseek(sfd, 0, SEEK_END);
                    ::close(sfd);
                    if (!hdr_ok || std::memcmp(sh.magic, "MG2TLKV1", 8u) != 0 ||
                        sh.version != 1u || sh.n_ctx != n_ctx_live ||
                        sh.token_count == 0u || sh.token_count > n_ctx_live ||
                        sh.state_size == 0u || sh.state_size > (640ull << 20) ||
                        sh.df2_snap_size > (24ull << 20) ||
                        fsz < 0 || static_cast<std::uint64_t>(fsz) < sizeof(sh) + sh.state_size + sh.df2_snap_size) {
                        continue;
                    }
                    auto & ie = tail_ssd_index[si];
                    ie.valid         = true;
                    ie.token_hash    = sh.token_hash;
                    ie.token_count   = sh.token_count;
                    ie.min_pos       = sh.min_pos;
                    ie.max_pos       = sh.max_pos;
                    ie.state_size    = static_cast<std::size_t>(sh.state_size);
                    ie.df2_snap_size = static_cast<std::size_t>(sh.df2_snap_size);
                    ie.checksum      = sh.checksum;
                    ie.last_used     = ++tail_slot_lru;
                }
            }
            auto ensure_tail_hot_slot_buf = [&](std::size_t target_si, std::size_t needed) noexcept -> bool {
                auto & dst_sl = tail_slots[target_si];
                const std::size_t aligned = ((needed + (2u << 20) - 1u) / (2u << 20)) * (2u << 20);
                // Proactively evict the other hot RAM slot BEFORE DirectBuffer::ensure spills into Flexible RAM
                // whenever free Direct RAM would drop below `kTailMinDirectReserveBytes` (1,536 MiB)!
                while (qwen_api_opt::query_available_direct_bytes() + dst_sl.state_buf.direct_capacity() <
                       aligned + kTailMinDirectReserveBytes) {
                    int ev = -1;
                    for (std::size_t si = 0u; si < kTailMaxPrefixSlots; ++si) {
                        if (si == target_si || tail_slots[si].state_buf.direct_capacity() == 0u) continue;
                        if (ev < 0 || tail_slots[si].last_used < tail_slots[std::size_t(ev)].last_used) {
                            ev = static_cast<int>(si);
                        }
                    }
                    if (ev < 0) break;
                    tail_slots[std::size_t(ev)].valid = false;
                    tail_slots[std::size_t(ev)].state_size = 0u;
                    tail_slots[std::size_t(ev)].df2_kv_snap.clear();
                    tail_slots[std::size_t(ev)].state_buf.reset();
                }
                return dst_sl.state_buf.ensure(needed, kTailMinDirectReserveBytes);
            };
            auto save_tail_slot_to_ssd = [&](const TailKeyedPrefixSlot & sl) noexcept {
                if (tail_ssd_dir.empty() || !sl.valid || sl.state_size == 0u || !sl.state_buf.data()) return;
                const std::uint64_t entry_bytes = sizeof(TailSsdFileHeader) + sl.state_size + sl.df2_kv_snap.size();
                if (entry_bytes > kTailMaxSsdTotalBytes) return;
                int s_idx = -1;
                for (std::size_t si = 0u; si < kTailMaxSsdPrefixSlots; ++si) {
                    if (tail_ssd_index[si].valid &&
                        tail_ssd_index[si].token_hash == sl.token_hash &&
                        tail_ssd_index[si].token_count == sl.token_count) {
                        s_idx = static_cast<int>(si);
                        break;
                    }
                }
                auto calc_total_ssd = [&](int ignore_i) noexcept -> std::uint64_t {
                    std::uint64_t tot = 0u;
                    for (std::size_t si = 0u; si < kTailMaxSsdPrefixSlots; ++si) {
                        if (static_cast<int>(si) == ignore_i || !tail_ssd_index[si].valid) continue;
                        tot += sizeof(TailSsdFileHeader) + tail_ssd_index[si].state_size + tail_ssd_index[si].df2_snap_size;
                    }
                    return tot;
                };
                while (calc_total_ssd(s_idx) + entry_bytes > kTailMaxSsdTotalBytes) {
                    int ev = -1;
                    for (std::size_t si = 0u; si < kTailMaxSsdPrefixSlots; ++si) {
                        if (static_cast<int>(si) == s_idx || !tail_ssd_index[si].valid) continue;
                        if (ev < 0 ||
                            tail_ssd_index[si].use_count < tail_ssd_index[std::size_t(ev)].use_count ||
                            (tail_ssd_index[si].use_count == tail_ssd_index[std::size_t(ev)].use_count &&
                             tail_ssd_index[si].last_used < tail_ssd_index[std::size_t(ev)].last_used)) {
                            ev = static_cast<int>(si);
                        }
                    }
                    if (ev < 0) break;
                    (void)::unlink(tail_ssd_slot_path(std::size_t(ev)).c_str());
                    tail_ssd_index[std::size_t(ev)] = {};
                }
                if (s_idx < 0) {
                    for (std::size_t si = 0u; si < kTailMaxSsdPrefixSlots; ++si) {
                        if (!tail_ssd_index[si].valid) { s_idx = static_cast<int>(si); break; }
                    }
                }
                if (s_idx < 0) {
                    s_idx = 0;
                    for (std::size_t si = 1u; si < kTailMaxSsdPrefixSlots; ++si) {
                        if (tail_ssd_index[si].use_count < tail_ssd_index[std::size_t(s_idx)].use_count ||
                            (tail_ssd_index[si].use_count == tail_ssd_index[std::size_t(s_idx)].use_count &&
                             tail_ssd_index[si].last_used < tail_ssd_index[std::size_t(s_idx)].last_used)) {
                            s_idx = static_cast<int>(si);
                        }
                    }
                }
                TailSsdFileHeader sh{};
                std::memcpy(sh.magic, "MG2TLKV1", 8u);
                sh.version       = 1u;
                sh.n_ctx         = n_ctx_live;
                sh.token_hash    = sl.token_hash;
                sh.token_count   = sl.token_count;
                sh.min_pos       = sl.min_pos;
                sh.max_pos       = sl.max_pos;
                sh.reserved      = 0u;
                sh.state_size    = sl.state_size;
                sh.df2_snap_size = sl.df2_kv_snap.size();
                sh.checksum      = tail_ssd_fast_checksum(
                    sl.state_buf.data(), sl.state_size,
                    sl.df2_kv_snap.empty() ? nullptr : sl.df2_kv_snap.data(), sl.df2_kv_snap.size());
                const std::string sp = tail_ssd_slot_path(std::size_t(s_idx));
                const int wfd = ::open(sp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (wfd < 0) return;
                const bool wok =
                    tail_write_all_fd(wfd, &sh, sizeof(sh)) &&
                    tail_write_all_fd(wfd, sl.state_buf.data(), sl.state_size) &&
                    (sl.df2_kv_snap.empty() || tail_write_all_fd(wfd, sl.df2_kv_snap.data(), sl.df2_kv_snap.size()));
                ::close(wfd);
                if (!wok) {
                    (void)::unlink(sp.c_str());
                    tail_ssd_index[std::size_t(s_idx)] = {};
                    return;
                }
                auto & ie = tail_ssd_index[std::size_t(s_idx)];
                const bool same_key = (ie.valid && ie.token_hash == sl.token_hash && ie.token_count == sl.token_count);
                ie.valid         = true;
                ie.token_hash    = sl.token_hash;
                ie.token_count   = sl.token_count;
                ie.min_pos       = sl.min_pos;
                ie.max_pos       = sl.max_pos;
                ie.state_size    = sl.state_size;
                ie.df2_snap_size = sl.df2_kv_snap.size();
                ie.checksum      = sh.checksum;
                ie.use_count     = same_key ? std::min<std::uint32_t>(65535u, ie.use_count + 1u) : 1u;
                ie.last_used     = sl.last_used;
            };
            float         tail_sl_cov_ema = 0.990f;
            std::uint32_t tail_req_df_steps = 0u;

            struct TailDriverEpoch {
                bool active = false;
                void begin() {
                    if (!active) {
                        qwen_native_driver_begin();
                        active = true;
                    }
                }
                void complete() {
                    if (active) {
                        qwen_native_driver_complete();
                        active = false;
                    }
                }
                void retain() noexcept {
                    if (active) {
                        qwen_native_driver_retain();
                        active = false;
                    }
                }
            } drv_epoch;

            publish_runtime_status();

            for (;;) {
                struct sockaddr_in peer_addr{};
                socklen_t peer_len = sizeof(peer_addr);
                const int cfd = ::accept(listen_fd, reinterpret_cast<struct sockaddr *>(&peer_addr), &peer_len);
                if (cfd < 0) {
                    if (errno == EINTR) continue;
                    ::usleep(50000);
                    continue;
                }
                glimmer15_dual::configure_pipeline_socket(cfd);
                glimmer15_dual::active_tail_rpc_cfd().store(cfd, std::memory_order_release);
                struct TailConnPrefetchCleanup {
                    int                       fd;
                    TailPrefillRxPrefetcher & pf;
                    void abort_and_wait() noexcept {
                        if (fd >= 0) {
                            (void)::shutdown(fd, SHUT_RDWR);
                        }
                        pf.wait_and_reset();
                    }
                    ~TailConnPrefetchCleanup() {
                        abort_and_wait();
                    }
                } conn_pf_cleanup{ cfd, tail_rx_prefetcher };

                for (;;) {
                    TailPrefillPrefetchedMsg prefetched_msg{};
                    glimmer15_dual::DualRpcReqHeader req{};
                    if (tail_rx_prefetcher.consume_if_active(prefetched_msg)) {
                        if (prefetched_msg.eof_or_err || !prefetched_msg.has_header) {
                            break;
                        }
                        req = prefetched_msg.req;
                        tail_rpc_bytes_rx.fetch_add(prefetched_msg.rx_bytes_added, std::memory_order_relaxed);
                    } else {
                        if (!glimmer15_dual::recv_all_exact(cfd, &req, sizeof(req)) ||
                            req.magic != glimmer15_dual::kDualReqMagic) {
                            break;
                        }
                        tail_rpc_bytes_rx.fetch_add(sizeof(req) + req.payload_bytes, std::memory_order_relaxed);
                    }

                    try {
                        const bool          rpc_dual_slot = (req.flags & glimmer15_dual::kDualRpcFlagDualSlotMode) != 0u;
                        const std::uint32_t rpc_slot_idx  = (rpc_dual_slot && ((req.flags & glimmer15_dual::kDualRpcFlagSlot1) != 0u)) ? 1u : 0u;
                        const llama_seq_id  rpc_seq_id    = (rpc_slot_idx == 1u) ? 3 : 0;

                        if (req.cmd == glimmer15_dual::kDualCmdPingStatus) {
                            if (req.payload_bytes != 0u) break;
                            glimmer15_dual::DualTailStatusPayload st{};
                            st.n_ctx                    = n_ctx_live;
                            st.trunk_layers             = static_cast<std::uint32_t>(glimmer15_n_layers_live);
                            st.seq_pos_min              = llama_memory_seq_pos_min(tail_mem, 0);
                            st.seq_pos_max              = llama_memory_seq_pos_max(tail_mem, 0);
                            st.available_direct_bytes   = qwen_api_opt::query_available_direct_bytes();
                            st.available_flexible_bytes = qwen_api_opt::query_available_flexible_bytes();
                            st.tail_prefill_chunks      = tail_rpc_prefill_chunks.load(std::memory_order_relaxed);
                            st.tail_decode_steps        = tail_rpc_decode_steps.load(std::memory_order_relaxed);
                            st.tail_live_swa_bytes      = tail_live_swa_bytes;
                            st.tail_slot_bytes          = 0u;
                            for (const auto & tsl : tail_slots) {
                                if (tsl.valid) st.tail_slot_bytes += tsl.state_size;
                            }
                            if (qwen_glim_dflash2_stats) {
                                qwen_glim_dflash2_stats(st.dflash2_stats);
                            }

                            glimmer15_dual::DualRpcRespHeader resp{};
                            resp.magic         = glimmer15_dual::kDualRespMagic;
                            resp.cmd           = req.cmd;
                            resp.status        = glimmer15_dual::kDualStatusOk;
                            resp.seq_no        = req.seq_no;
                            resp.payload_bytes = sizeof(st);
                            struct iovec iov[2] = { { &resp, sizeof(resp) }, { &st, sizeof(st) } };
                            if (!glimmer15_dual::send_iov_exact(cfd, iov, 2)) break;
                            tail_rpc_bytes_tx.fetch_add(sizeof(resp) + sizeof(st), std::memory_order_relaxed);
                            continue;
                        }

                        if (req.cmd == glimmer15_dual::kDualCmdKvOp) {
                            const std::int32_t subop = req.arg0;
                            std::uint16_t status = glimmer15_dual::kDualStatusOk;

                            if (subop == glimmer15_dual::kDualKvSlotSave ||
                                subop == glimmer15_dual::kDualKvSlotRestore) {
                                if (req.payload_bytes != sizeof(glimmer15_dual::DualKvSlotKeyPayload)) break;
                                glimmer15_dual::DualKvSlotKeyPayload key{};
                                if (!glimmer15_dual::recv_all_exact(cfd, &key, sizeof(key))) break;
                                drv_epoch.begin();

                                if (subop == glimmer15_dual::kDualKvSlotSave) {
                                    const llama_pos pmin = llama_memory_seq_pos_min(tail_mem, 0);
                                    const llama_pos pmax = llama_memory_seq_pos_max(tail_mem, 0);
                                    const std::size_t sz = llama_state_seq_get_size_ext(context, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
                                    int dst_s = -1;
                                    for (std::size_t si = 0u; si < kTailMaxPrefixSlots; ++si) {
                                        if (tail_slots[si].valid &&
                                            tail_slots[si].token_hash == key.token_hash &&
                                            tail_slots[si].token_count == key.token_count) {
                                            dst_s = static_cast<int>(si);
                                            break;
                                        }
                                    }
                                    if (dst_s < 0) {
                                        for (std::size_t si = 0u; si < kTailMaxPrefixSlots; ++si) {
                                            if (!tail_slots[si].valid) {
                                                dst_s = static_cast<int>(si);
                                                break;
                                            }
                                        }
                                    }
                                    if (dst_s < 0) {
                                        dst_s = 0;
                                        for (std::size_t si = 1u; si < kTailMaxPrefixSlots; ++si) {
                                            if (tail_slots[si].last_used < tail_slots[std::size_t(dst_s)].last_used) {
                                                dst_s = static_cast<int>(si);
                                            }
                                        }
                                    }
                                    auto & sl = tail_slots[std::size_t(dst_s)];
                                    if (key.token_count == 0u || pmin < 0 ||
                                        (glimmer15::glimmer15_tiered_kv_1m().is_enabled() &&
                                         key.token_count > glimmer15::Glimmer1mTieredKvPager::kResidentPoolFrames * glimmer15::Glimmer1mTieredKvPager::kPageTokens) ||
                                        pmax != static_cast<llama_pos>(key.token_count) - 1 ||
                                        sz == 0u || !ensure_tail_hot_slot_buf(std::size_t(dst_s), sz)) {
                                        status = glimmer15_dual::kDualStatusMiss;
                                    } else {
                                        const std::size_t got = llama_state_seq_get_data_ext(
                                            context, sl.state_buf.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
                                        llama_synchronize(context);
                                        if (got != sz) {
                                            sl.valid = false;
                                            status = glimmer15_dual::kDualStatusMiss;
                                        } else {
                                            sl.df2_kv_snap.clear();
                                            if (qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                                                qwen_glim_dflash2_export_kv_snapshot != nullptr) {
                                                const std::size_t df_cap = qwen_glim_dflash2_export_kv_snapshot(nullptr, 0u);
                                                if (df_cap > 0u && df_cap <= (24ull << 20)) {
                                                    try {
                                                        if (tail_df2_io_scratch.size() < df_cap) {
                                                            tail_df2_io_scratch.resize(df_cap);
                                                        }
                                                        const std::size_t df_got = qwen_glim_dflash2_export_kv_snapshot(
                                                            tail_df2_io_scratch.data(), tail_df2_io_scratch.size());
                                                        if (df_got > 0u) {
                                                            sl.df2_kv_snap.assign(
                                                                tail_df2_io_scratch.data(),
                                                                tail_df2_io_scratch.data() + df_got);
                                                        }
                                                    } catch (...) {
                                                        sl.df2_kv_snap.clear();
                                                    }
                                                }
                                            }
                                            sl.valid       = true;
                                            sl.token_hash  = key.token_hash;
                                            sl.token_count = key.token_count;
                                            sl.min_pos     = pmin;
                                            sl.max_pos     = pmax;
                                            sl.state_size  = sz;
                                            sl.last_used   = ++tail_slot_lru;
                                            save_tail_slot_to_ssd(sl);
                                        }
                                    }
                                } else {
                                    int hit_s = -1;
                                    for (std::size_t si = 0u; si < kTailMaxPrefixSlots; ++si) {
                                        if (tail_slots[si].valid &&
                                            tail_slots[si].token_hash == key.token_hash &&
                                            tail_slots[si].token_count == key.token_count &&
                                            tail_slots[si].state_size > 0u &&
                                            tail_slots[si].state_buf.data() != nullptr) {
                                            hit_s = static_cast<int>(si);
                                            break;
                                        }
                                    }
                                    if (hit_s < 0 && !tail_ssd_dir.empty()) {
                                        // Stage 3B (Plan 11): Promote matching workspace prefix + DFlash-2 KV from Tail NVMe SSD!
                                        int ssd_hit = -1;
                                        for (std::size_t si = 0u; si < kTailMaxSsdPrefixSlots; ++si) {
                                            if (tail_ssd_index[si].valid &&
                                                tail_ssd_index[si].token_hash == key.token_hash &&
                                                tail_ssd_index[si].token_count == key.token_count &&
                                                tail_ssd_index[si].state_size > 0u) {
                                                ssd_hit = static_cast<int>(si);
                                                break;
                                            }
                                        }
                                        if (ssd_hit >= 0) {
                                            int dst_s = -1;
                                            for (std::size_t si = 0u; si < kTailMaxPrefixSlots; ++si) {
                                                if (!tail_slots[si].valid) { dst_s = static_cast<int>(si); break; }
                                            }
                                            if (dst_s < 0) {
                                                dst_s = 0;
                                                for (std::size_t si = 1u; si < kTailMaxPrefixSlots; ++si) {
                                                    if (tail_slots[si].last_used < tail_slots[std::size_t(dst_s)].last_used) {
                                                        dst_s = static_cast<int>(si);
                                                    }
                                                }
                                            }
                                            auto & ie = tail_ssd_index[std::size_t(ssd_hit)];
                                            auto & dst_sl = tail_slots[std::size_t(dst_s)];
                                            dst_sl.valid = false;
                                            dst_sl.df2_kv_snap.clear();
                                            if (ensure_tail_hot_slot_buf(std::size_t(dst_s), ie.state_size)) {
                                                const std::string sp = tail_ssd_slot_path(std::size_t(ssd_hit));
                                                const int rfd = ::open(sp.c_str(), O_RDONLY, 0);
                                                if (rfd >= 0) {
                                                    TailSsdFileHeader sh{};
                                                    bool rok =
                                                        tail_read_all_fd(rfd, &sh, sizeof(sh)) &&
                                                        std::memcmp(sh.magic, "MG2TLKV1", 8u) == 0 &&
                                                        sh.state_size == ie.state_size &&
                                                        sh.df2_snap_size == ie.df2_snap_size &&
                                                        tail_read_all_fd(rfd, dst_sl.state_buf.data(), ie.state_size);
                                                    std::vector<std::uint8_t> tmp_df;
                                                    if (rok && ie.df2_snap_size > 0u) {
                                                        try {
                                                            tmp_df.resize(ie.df2_snap_size);
                                                            rok = tail_read_all_fd(rfd, tmp_df.data(), tmp_df.size());
                                                        } catch (...) {
                                                            rok = false;
                                                        }
                                                    }
                                                    ::close(rfd);
                                                    if (rok &&
                                                        tail_ssd_fast_checksum(
                                                            dst_sl.state_buf.data(), ie.state_size,
                                                            tmp_df.empty() ? nullptr : tmp_df.data(), tmp_df.size()) == ie.checksum) {
                                                        dst_sl.valid       = true;
                                                        dst_sl.token_hash  = ie.token_hash;
                                                        dst_sl.token_count = ie.token_count;
                                                        dst_sl.min_pos     = ie.min_pos;
                                                        dst_sl.max_pos     = ie.max_pos;
                                                        dst_sl.state_size  = ie.state_size;
                                                        dst_sl.df2_kv_snap = std::move(tmp_df);
                                                        dst_sl.last_used   = ++tail_slot_lru;
                                                        touch_tail_ssd_aged_lfu(ie, dst_sl.last_used);
                                                        hit_s = dst_s;
                                                    } else {
                                                        (void)::unlink(sp.c_str());
                                                        ie = {};
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (hit_s < 0) {
                                        status = glimmer15_dual::kDualStatusMiss;
                                    } else {
                                        auto & sl = tail_slots[std::size_t(hit_s)];
                                        tail_live_swa_bytes = 0u;
                                        tail_live_swa_len   = 0u;
                                        tail_live_swa_pmin  = -1;
                                        llama_memory_clear(tail_mem, true);
                                        glimmer15::glimmer15_tiered_kv_1m().reset();
                                        if (qwen_glim_dflash2_reset_kv) qwen_glim_dflash2_reset_kv();
                                        std::size_t got = 0u;
                                        {
                                            qwen_api_opt::BatchedDeviceCopyGuard bcg;
                                            got = llama_state_seq_set_data_ext(
                                                context, sl.state_buf.data(), sl.state_size, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
                                        }
                                        llama_synchronize(context);
                                        if (got != sl.state_size ||
                                            llama_memory_seq_pos_max(tail_mem, 0) != sl.max_pos) {
                                            sl.valid = false;
                                            llama_memory_clear(tail_mem, true);
                                            status = glimmer15_dual::kDualStatusMiss;
                                        } else {
                                            if (!sl.df2_kv_snap.empty() &&
                                                qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                                                qwen_glim_dflash2_import_kv_snapshot != nullptr) {
                                                (void)qwen_glim_dflash2_import_kv_snapshot(
                                                    sl.df2_kv_snap.data(), sl.df2_kv_snap.size());
                                            }
                                            sl.last_used = ++tail_slot_lru;
                                            tail_sl_cov_ema = 0.990f;
                                            tail_req_df_steps = 0u;
                                        }
                                    }
                                }
                            } else if (subop == glimmer15_dual::kDualKvObserveTokens) {
                                const std::uint32_t n_obs = (req.arg1 > 0) ? static_cast<std::uint32_t>(req.arg1) : 0u;
                                if (n_obs == 0u || n_obs > glimmer15_dual::kDualMaxObserveBatch ||
                                    req.payload_bytes != n_obs * sizeof(std::int32_t)) {
                                    break;
                                }
                                std::vector<std::int32_t> obs_ids(n_obs);
                                if (!glimmer15_dual::recv_all_exact(cfd, obs_ids.data(), req.payload_bytes)) break;
                                if (qwen_glim_dflash2_observe_tokens) {
                                    qwen_glim_dflash2_observe_tokens(obs_ids.data(), n_obs);
                                }
                            } else if (subop == glimmer15_dual::kDualKvSyncRetrievedPages) {
                                const std::uint32_t n_pg = (req.arg1 > 0) ? static_cast<std::uint32_t>(req.arg1) : 0u;
                                const std::int32_t limit_pos = static_cast<std::int32_t>(req.arg2);
                                if (n_pg == 0u || n_pg > glimmer15_dual::kDualMaxSyncPages ||
                                    req.payload_bytes != n_pg * sizeof(std::uint16_t)) {
                                    break;
                                }
                                std::vector<std::uint16_t> sync_pgs(n_pg);
                                if (!glimmer15_dual::recv_all_exact(cfd, sync_pgs.data(), req.payload_bytes)) break;
                                drv_epoch.begin();
                                if (glimmer15::glimmer15_tiered_kv_1m().is_enabled()) {
                                    (void)glimmer15::glimmer15_tiered_kv_1m().force_swap_in_pages(
                                        context, limit_pos, sync_pgs.data(), n_pg);
                                }
                            } else if (subop == glimmer15_dual::kDualKvVaultPreparePrompt) {
                                const std::uint32_t n_h = (req.arg1 >= 0) ? static_cast<std::uint32_t>(req.arg1) : 0u;
                                const std::uint32_t max_usable = req.arg2;
                                if (n_h > glimmer15_dual::kDualMaxVaultPages ||
                                    req.payload_bytes != std::size_t(n_h) * sizeof(glimmer15::PageHash128)) {
                                    break;
                                }
                                std::vector<glimmer15::PageHash128> rx_hashes(n_h);
                                if (req.payload_bytes > 0u &&
                                    !glimmer15_dual::recv_all_exact(cfd, rx_hashes.data(), req.payload_bytes)) {
                                    break;
                                }
                                std::vector<std::uint32_t> tail_ckpts;
                                auto & tkv = glimmer15::glimmer15_tiered_kv_1m();
                                if (tkv.is_enabled()) {
                                    tkv.set_prompt_page_hashes(n_h > 0u ? rx_hashes.data() : nullptr, n_h);
                                    tkv.query_vault_restorable_checkpoints(max_usable, tail_ckpts);
                                    if (tail_ckpts.size() > glimmer15_dual::kDualMaxVaultCkptCandidates) {
                                        tail_ckpts.resize(glimmer15_dual::kDualMaxVaultCkptCandidates);
                                    }
                                }
                                const std::uint32_t out_b = static_cast<std::uint32_t>(tail_ckpts.size() * sizeof(std::uint32_t));
                                glimmer15_dual::DualRpcRespHeader resp{};
                                resp.magic         = glimmer15_dual::kDualRespMagic;
                                resp.cmd           = req.cmd;
                                resp.status        = glimmer15_dual::kDualStatusOk;
                                resp.seq_no        = req.seq_no;
                                resp.payload_bytes = out_b;
                                resp.res0          = static_cast<std::int32_t>(tail_ckpts.size());
                                if (out_b > 0u) {
                                    struct iovec iov[2] = {
                                        { &resp, sizeof(resp) },
                                        { tail_ckpts.data(), out_b }
                                    };
                                    if (!glimmer15_dual::send_iov_exact(cfd, iov, 2)) break;
                                } else {
                                    if (!glimmer15_dual::send_all_exact(cfd, &resp, sizeof(resp))) break;
                                }
                                tail_rpc_bytes_tx.fetch_add(sizeof(resp) + out_b, std::memory_order_relaxed);
                                continue;
                            } else {
                                if (req.payload_bytes != 0u) break;
                                if (subop == glimmer15_dual::kDualKvClear) {
                                    drv_epoch.begin();
                                    if (rpc_dual_slot && req.arg2 == 1u) {
                                        // Continuous batching: reset ONLY one slot (0 -> seq 0, 1 -> seq 3)
                                        (void)llama_memory_seq_rm(tail_mem, rpc_seq_id, -1, -1);
                                        if (qwen_glim_dflash2_set_slot_mode) {
                                            qwen_glim_dflash2_set_slot_mode(rpc_slot_idx, true, true);
                                        }
                                    } else if (rpc_dual_slot && req.arg2 == 2u) {
                                        // Continuous batching: adopt active seq 0 -> half-ring 0 without clearing KV
                                        if (qwen_glim_dflash2_migrate_to_half_ring0) {
                                            qwen_glim_dflash2_migrate_to_half_ring0();
                                        }
                                        if (qwen_glim_dflash2_set_slot_mode) {
                                            qwen_glim_dflash2_set_slot_mode(1u, true, true);
                                        }
                                    } else {
                                        llama_memory_clear(tail_mem, true);
                                        glimmer15::glimmer15_tiered_kv_1m().reset();
                                        tail_live_swa_bytes = 0u;
                                        tail_live_swa_len   = 0u;
                                        tail_live_swa_pmin  = -1;
                                        tail_req_df_steps   = 0u;
                                        if (rpc_dual_slot) {
                                            tail_sl_cov_ema = 0.990f;
                                            if (qwen_glim_dflash2_set_slot_mode) {
                                                qwen_glim_dflash2_set_slot_mode(0u, true, req.arg1 != 0);
                                                qwen_glim_dflash2_set_slot_mode(1u, true, req.arg1 != 0);
                                            }
                                        } else {
                                            if (qwen_glim_dflash2_set_slot_mode) {
                                                qwen_glim_dflash2_set_slot_mode(0u, false, false);
                                            }
                                            if (req.arg1 != 0) {
                                                tail_sl_cov_ema = 0.990f;
                                                if (qwen_glim_dflash2_reset_kv) {
                                                    qwen_glim_dflash2_reset_kv();
                                                }
                                            }
                                        }
                                    }
                                } else if (subop == glimmer15_dual::kDualKvTrim) {
                                    drv_epoch.begin();
                                    const llama_pos new_len = static_cast<llama_pos>(req.arg1);
                                    const llama_pos req_swa_min = static_cast<llama_pos>(req.arg2);
                                    const llama_pos pmax = llama_memory_seq_pos_max(tail_mem, 0);
                                    const llama_pos pmin = llama_memory_seq_pos_min(tail_mem, 0);
                                    if (new_len <= 0 || pmin < 0 || pmax < new_len - 1 || pmin > req_swa_min) {
                                        status = glimmer15_dual::kDualStatusMiss;
                                    } else {
                                        if (new_len <= pmax) {
                                            (void)llama_memory_seq_rm(tail_mem, 0, new_len, -1);
                                        }
                                        (void)glimmer15::glimmer15_tiered_kv_1m().trim_from_pos(context, static_cast<std::int32_t>(new_len));
                                        if (qwen_glim_dflash2_trim_kv) {
                                            qwen_glim_dflash2_trim_kv(static_cast<std::int32_t>(new_len));
                                        }
                                        (void)glimmer15::glimmer15_tiered_kv_1m().trim_from_pos(context, static_cast<std::int32_t>(new_len));
                                        if (tail_live_swa_len > static_cast<std::size_t>(new_len)) {
                                            tail_live_swa_bytes = 0u;
                                            tail_live_swa_len   = 0u;
                                        }
                                        if (llama_memory_seq_pos_max(tail_mem, 0) != new_len - 1 ||
                                            llama_memory_seq_pos_min(tail_mem, 0) > req_swa_min) {
                                            status = glimmer15_dual::kDualStatusMiss;
                                        }
                                    }
                                } else if (subop == glimmer15_dual::kDualKvRestoreLiveSwaAndTrim) {
                                    drv_epoch.begin();
                                    const llama_pos new_len = static_cast<llama_pos>(req.arg1);
                                    const llama_pos req_swa_min = static_cast<llama_pos>(req.arg2);
                                    if (new_len <= 0 ||
                                        tail_live_swa_bytes == 0u ||
                                        tail_live_swa_buf.data() == nullptr ||
                                        static_cast<std::size_t>(new_len) > tail_live_swa_len ||
                                        tail_live_swa_pmin < 0 ||
                                        tail_live_swa_pmin > req_swa_min ||
                                        qwen_context_swa_seq_restore_and_trim == nullptr) {
                                        status = glimmer15_dual::kDualStatusMiss;
                                    } else {
                                        bool swa_ok = false;
                                        {
                                            qwen_api_opt::BatchedDeviceCopyGuard bcg;
                                            swa_ok = qwen_context_swa_seq_restore_and_trim(
                                                context, tail_live_swa_buf.data(), tail_live_swa_bytes, 0, new_len);
                                        }
                                        if (qwen_glim_dflash2_trim_kv) {
                                            qwen_glim_dflash2_trim_kv(static_cast<std::int32_t>(new_len));
                                        }
                                        (void)glimmer15::glimmer15_tiered_kv_1m().trim_from_pos(context, static_cast<std::int32_t>(new_len));
                                        if (tail_live_swa_len > static_cast<std::size_t>(new_len)) {
                                            tail_live_swa_bytes = 0u;
                                            tail_live_swa_len   = 0u;
                                        }
                                        if (!swa_ok ||
                                            llama_memory_seq_pos_max(tail_mem, 0) != new_len - 1 ||
                                            llama_memory_seq_pos_min(tail_mem, 0) > req_swa_min) {
                                            status = glimmer15_dual::kDualStatusMiss;
                                        }
                                    }
                                } else if (subop == glimmer15_dual::kDualKvFinishRequest) {
                                    const llama_pos final_len = static_cast<llama_pos>(req.arg1);
                                    const bool keep_live = (req.arg2 != 0u);
                                    if (!keep_live || final_len <= 0) {
                                        drv_epoch.begin();
                                        llama_memory_clear(tail_mem, true);
                                        glimmer15::glimmer15_tiered_kv_1m().reset();
                                        tail_live_swa_bytes = 0u;
                                        tail_live_swa_len   = 0u;
                                        tail_live_swa_pmin  = -1;
                                        if (qwen_glim_dflash2_reset_kv) qwen_glim_dflash2_reset_kv();
                                    } else if (drv_epoch.active) {
                                        const llama_pos pmax = llama_memory_seq_pos_max(tail_mem, 0);
                                        if (pmax >= final_len) {
                                            (void)llama_memory_seq_rm(tail_mem, 0, final_len, -1);
                                        }
                                        (void)glimmer15::glimmer15_tiered_kv_1m().trim_from_pos(context, static_cast<std::int32_t>(final_len));
                                        if (qwen_glim_dflash2_trim_kv) {
                                            qwen_glim_dflash2_trim_kv(static_cast<std::int32_t>(final_len));
                                        }
                                        if (llama_memory_seq_pos_max(tail_mem, 0) != final_len - 1) {
                                            status = glimmer15_dual::kDualStatusMiss;
                                        }
                                    }
                                    if (drv_epoch.active) {
                                        qwen_app_complete_predictive_expert();
                                        drv_epoch.complete();
                                    }
                                    tail_req_df_steps = 0u;
                                    ++req_ordinal;
                                    publish_runtime_status();
                                } else if (subop == glimmer15_dual::kDualKvVaultRestoreCheckpoint) {
                                    drv_epoch.begin();
                                    const std::uint32_t target_pages =
                                        (req.arg1 > 0) ? static_cast<std::uint32_t>(req.arg1) : 0u;
                                    tail_live_swa_bytes = 0u;
                                    tail_live_swa_len   = 0u;
                                    tail_live_swa_pmin  = -1;
                                    tail_req_df_steps   = 0u;
                                    llama_memory_clear(tail_mem, true);
                                    if (qwen_glim_dflash2_reset_kv) qwen_glim_dflash2_reset_kv();
                                    std::vector<std::uint8_t> restored_df2;
                                    if (!glimmer15::glimmer15_tiered_kv_1m().restore_vault_checkpoint(
                                            context, target_pages, &restored_df2)) {
                                        llama_memory_clear(tail_mem, true);
                                        glimmer15::glimmer15_tiered_kv_1m().reset();
                                        status = glimmer15_dual::kDualStatusMiss;
                                    } else {
                                        if (!restored_df2.empty() &&
                                            qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                                            qwen_glim_dflash2_import_kv_snapshot != nullptr) {
                                            (void)qwen_glim_dflash2_import_kv_snapshot(
                                                restored_df2.data(), restored_df2.size());
                                        }
                                        tail_sl_cov_ema = 0.990f;
                                    }
                                } else if (subop == glimmer15_dual::kDualKvVaultSaveCheckpoint) {
                                    drv_epoch.begin();
                                    const std::uint32_t ckpt_pages =
                                        (req.arg1 > 0) ? static_cast<std::uint32_t>(req.arg1) : 0u;
                                    const std::uint8_t * df_ptr = nullptr;
                                    std::size_t df_len = 0u;
                                    if (qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                                        qwen_glim_dflash2_export_kv_snapshot != nullptr) {
                                        const std::size_t df_cap = qwen_glim_dflash2_export_kv_snapshot(nullptr, 0u);
                                        if (df_cap > 0u && df_cap <= (24ull << 20)) {
                                            try {
                                                if (tail_df2_io_scratch.size() < df_cap) {
                                                    tail_df2_io_scratch.resize(df_cap);
                                                }
                                                df_len = qwen_glim_dflash2_export_kv_snapshot(
                                                    tail_df2_io_scratch.data(), tail_df2_io_scratch.size());
                                                if (df_len > 0u) df_ptr = tail_df2_io_scratch.data();
                                            } catch (...) {
                                                df_ptr = nullptr;
                                                df_len = 0u;
                                            }
                                        }
                                    }
                                    if (!glimmer15::glimmer15_tiered_kv_1m().save_vault_checkpoint(
                                            context, ckpt_pages, df_ptr, df_len, /*async_write=*/true)) {
                                        status = glimmer15_dual::kDualStatusMiss;
                                    }
                                } else {
                                    status = glimmer15_dual::kDualStatusErr;
                                }
                            }

                            glimmer15_dual::DualRpcRespHeader resp{};
                            resp.magic  = glimmer15_dual::kDualRespMagic;
                            resp.cmd    = req.cmd;
                            resp.status = status;
                            resp.seq_no = req.seq_no;
                            if (!glimmer15_dual::send_all_exact(cfd, &resp, sizeof(resp))) break;
                            tail_rpc_bytes_tx.fetch_add(sizeof(resp), std::memory_order_relaxed);
                            continue;
                        }

                        if (req.cmd == glimmer15_dual::kDualCmdFetchLastLogits) {
                            if (req.payload_bytes != 0u || req.arg0 < -1 ||
                                req.arg0 >= static_cast<std::int32_t>(glimmer15_dual::kDualMaxVerifyCols)) {
                                break;
                            }
                            const float * lg = llama_get_logits_ith(context, req.arg0);
                            if (!lg && req.arg0 != 0) lg = llama_get_logits_ith(context, 0);
                            if (lg && glimmer15_dual::is_q4sk_packet(lg, tail_n_vocab) &&
                                qwen_vk_read_last_q4sk_full_logits_col != nullptr) {
                                if (qwen_vk_read_last_q4sk_full_logits_col(req.arg0, tx_logits_buf.data(), tail_n_vocab)) {
                                    lg = tx_logits_buf.data();
                                } else {
                                    lg = nullptr;
                                }
                            }
                            const std::size_t out_b = std::size_t(tail_n_vocab) * sizeof(float);
                            glimmer15_dual::DualRpcRespHeader resp{};
                            resp.magic         = glimmer15_dual::kDualRespMagic;
                            resp.cmd           = req.cmd;
                            resp.status        = lg ? glimmer15_dual::kDualStatusOk : glimmer15_dual::kDualStatusErr;
                            resp.seq_no        = req.seq_no;
                            resp.payload_bytes = lg ? static_cast<std::uint32_t>(out_b) : 0u;
                            if (lg) {
                                struct iovec iov[2] = {
                                    { &resp, sizeof(resp) },
                                    { const_cast<float *>(lg), out_b }
                                };
                                if (!glimmer15_dual::send_iov_exact(cfd, iov, 2)) break;
                            } else {
                                if (!glimmer15_dual::send_all_exact(cfd, &resp, sizeof(resp))) break;
                            }
                            tail_rpc_bytes_tx.fetch_add(sizeof(resp) + resp.payload_bytes, std::memory_order_relaxed);
                            continue;
                        }

                        if (req.cmd == glimmer15_dual::kDualCmdPrefillChunk) {
                            const std::int32_t  pos_base       = req.arg0;
                            const std::uint32_t count          = static_cast<std::uint32_t>(req.arg1);
                            const std::uint32_t tap_col_offset = req.arg2 & 0xFFFu;
                            const std::uint32_t tap_count      = (req.arg2 >> 12u) & 0xFFFu;
                            const std::uint32_t raw_pf_bt_wire = (req.arg2 >> 24u) & 0xFFu;
                            const std::uint32_t req_block_toks = raw_pf_bt_wire & 0x1Fu;
                            const bool pf_enable_idle_la       = (raw_pf_bt_wire & glimmer15_dual::kDualWireBtEnableIdleLa) != 0u;
                            const bool pf_force_sl_lmh         = (raw_pf_bt_wire & glimmer15_dual::kDualWireBtForceShortlist) != 0u;
                            const bool pf_force_full_lmh       = (raw_pf_bt_wire & glimmer15_dual::kDualWireBtForceFullLmh) != 0u;
                            float req_p_min = glimmer15_dual_cfg.dflash2_p_min;
                            if (req.arg3 != 0u) {
                                std::memcpy(&req_p_min, &req.arg3, sizeof(float));
                            }
                            if (pos_base < 0 || count == 0u || count > glimmer15_dual::kDualMaxPrefill ||
                                tap_col_offset + tap_count > count) {
                                break;
                            }
                            const bool pf_x27_q16   = (req.flags & glimmer15_dual::kDualPrefillFlagX27Q16) != 0u;
                            const bool pf_taps_q4   = (req.flags & glimmer15_dual::kDualPrefillFlagTapsQ4) != 0u;
                            const bool pf_tree_dft  = (req.flags & glimmer15_dual::kDualPrefillFlagTreeDraft) != 0u;
                            const std::size_t x27_wire_bytes = pf_x27_q16
                                ? (std::size_t(count) * glimmer15_dual::kDualX27Q16Bytes)
                                : (std::size_t(count) * glimmer15_dual::kDualEmbdDim * sizeof(float));
                            const std::size_t tap_stride_b = pf_taps_q4
                                ? glimmer15_dual::kDualTapQ4Bytes
                                : glimmer15_dual::kDualTapQ8Bytes;
                            const std::size_t tap_bytes = std::size_t(tap_count) * tap_stride_b;
                            if (req.payload_bytes != x27_wire_bytes + tap_bytes) break;
                            struct TailDeqJoinGuard {
                                TailPrefillDeqWorker & w;
                                ~TailDeqJoinGuard() { w.wait(); }
                            } deq_join_guard{ tail_deq_worker };

                            int cur_pf_slot = 0;
                            if (prefetched_msg.prefill_payload_ready) {
                                cur_pf_slot = prefetched_msg.slot_idx;
                            } else {
                                auto & s0 = pf_rx_slots[0];
                                if (tap_bytes > s0.tap_raw.size()) {
                                    s0.tap_raw.resize(tap_bytes);
                                }
                                if (pf_x27_q16) {
                                    if (!glimmer15_dual::recv_all_exact(cfd, s0.x27_q16.data(), x27_wire_bytes)) break;
                                    if (tap_bytes > 0u) {
                                        tail_deq_worker.run_async([&]() {
                                            glimmer15_dual::dequantize_q16_0_span_f32(
                                                s0.x27_q16.data(), count * glimmer15_dual::kDualEmbdDim, s0.x27_f32.data());
                                        });
                                        const bool rx_taps_ok = glimmer15_dual::recv_all_exact(cfd, s0.tap_raw.data(), tap_bytes);
                                        tail_deq_worker.wait();
                                        if (!rx_taps_ok) break;
                                    } else if (count >= 16u) {
                                        const std::uint32_t c_half = count >> 1u;
                                        tail_deq_worker.run_async([&, c_half]() {
                                            glimmer15_dual::dequantize_q16_0_span_f32(
                                                s0.x27_q16.data(), c_half * glimmer15_dual::kDualEmbdDim, s0.x27_f32.data());
                                        });
                                        glimmer15_dual::dequantize_q16_0_span_f32(
                                            s0.x27_q16.data() + std::size_t(c_half) * glimmer15_dual::kDualX27Q16Bytes,
                                            (count - c_half) * glimmer15_dual::kDualEmbdDim,
                                            s0.x27_f32.data() + std::size_t(c_half) * glimmer15_dual::kDualEmbdDim);
                                        tail_deq_worker.wait();
                                    } else {
                                        glimmer15_dual::dequantize_q16_0_span_f32(
                                            s0.x27_q16.data(), count * glimmer15_dual::kDualEmbdDim, s0.x27_f32.data());
                                    }
                                } else {
                                    if (!glimmer15_dual::recv_all_exact(cfd, s0.x27_f32.data(), x27_wire_bytes)) break;
                                    if (tap_bytes > 0u && !glimmer15_dual::recv_all_exact(cfd, s0.tap_raw.data(), tap_bytes)) break;
                                }
                            }
                            auto & cur_pf = pf_rx_slots[cur_pf_slot];

                            const bool is_final_chunk    = (req.flags & glimmer15_dual::kDualPrefillFlagFinalChunk) != 0u;
                            const bool need_full_logits  = (req.flags & glimmer15_dual::kDualPrefillFlagFullLogits) != 0u;
                            const bool pf_compact_sample = (!need_full_logits && ((req.flags & glimmer15_dual::kDualPrefillFlagCompactSample) != 0u));
                            const bool save_live_swa     = (req.flags & glimmer15_dual::kDualPrefillFlagSaveLiveSwa) != 0u;
                            const bool want_dflash       = (req.flags & glimmer15_dual::kDualPrefillFlagWantDflash) != 0u;

                            // Item 1B: On non-final chunks, immediately ACK Head (`16 B`) and arm `tail_rx_prefetcher`
                            // into `pf_rx_slots[cur_pf_slot ^ 1]` BEFORE starting Tail's 24-layer GPU pass so Head streams
                            // Chunk `k+1` over 1GbE + Tail CPU dequantizes Chunk `k+1` concurrently with Tail GPU Chunk `k`!
                            if (!is_final_chunk) {
                                glimmer15_dual::DualRpcRespHeader early_resp{};
                                early_resp.magic  = glimmer15_dual::kDualRespMagic;
                                early_resp.cmd    = req.cmd;
                                early_resp.status = glimmer15_dual::kDualStatusOk;
                                early_resp.seq_no = req.seq_no;
                                if (!glimmer15_dual::send_all_exact(cfd, &early_resp, sizeof(early_resp))) break;
                                tail_rpc_bytes_tx.fetch_add(sizeof(early_resp), std::memory_order_relaxed);
                                if (!rpc_dual_slot) {
                                    const int next_pf_slot = cur_pf_slot ^ 1;
                                    tail_rx_prefetcher.start_prefetch(cfd, next_pf_slot, &pf_rx_slots[next_pf_slot]);
                                }
                            }

                            if (is_final_chunk) {
                                tail_req_df_steps = 0u;
                                tail_sl_cov_ema   = 0.990f;
                            }

                            drv_epoch.begin();
                            qwen_app_select_Q2_reader(1);
                            qwen_app_select_Q2_bundle(false);
                            qwen_app_select_Q2_normal_IO(0);
                            if (!first_request_pending) {
                                qwen_app_row_cache_select(true, false);
                                qwen_app_protection_begin(true, false);
                            }
                            first_request_pending = false;
                            qwen_app_route_phase(false);
                            const bool use_gpu_pf_q4sk =
                                is_final_chunk && !need_full_logits && pf_compact_sample &&
                                (qwen_context_set_q4sk_logits_mode != nullptr) &&
                                (qwen_vk_set_q4sk_pen_ids != nullptr);
                            if (qwen_context_set_q4sk_logits_mode) {
                                if (use_gpu_pf_q4sk) {
                                    qwen_vk_set_q4sk_pen_ids(nullptr, 0u, tail_n_vocab);
                                }
                                qwen_context_set_q4sk_logits_mode(context, use_gpu_pf_q4sk);
                            }
                            if (qwen_context_set_full_logits_mode) {
                                qwen_context_set_full_logits_mode(context, need_full_logits || (pf_compact_sample && !use_gpu_pf_q4sk));
                            }
                            if (qwen_vk_set_strict_fp16_determinism) {
                                qwen_vk_set_strict_fp16_determinism((req.flags & glimmer15_dual::kDualPrefillFlagStrictFp16) != 0u);
                            }

                            if (qwen_glim_dflash2_set_slot_mode) {
                                qwen_glim_dflash2_set_slot_mode(rpc_slot_idx, rpc_dual_slot, false);
                            }
                            if (llama_memory_seq_pos_max(tail_mem, rpc_seq_id) >= static_cast<llama_pos>(pos_base)) {
                                (void)llama_memory_seq_rm(tail_mem, rpc_seq_id, static_cast<llama_pos>(pos_base), -1);
                                if (qwen_glim_dflash2_trim_kv) qwen_glim_dflash2_trim_kv(pos_base);
                            }
                            if (pos_base >= 2048 && qwen_context_iswa_prune_swa_before != nullptr) {
                                (void)qwen_context_iswa_prune_swa_before(context, rpc_seq_id, static_cast<llama_pos>(pos_base - 2048));
                            }
                            auto & tail_kv1m = glimmer15::glimmer15_tiered_kv_1m();
                            if (!rpc_dual_slot && tail_kv1m.is_enabled()) {
                                if (!tail_kv1m.before_batch(context, pos_base, count)) {
                                    throw std::runtime_error("Dual-PS5 Tail 1M Tiered KV before_batch failed on prefill");
                                }
                            }
                            const bool run_tail_quest_2pass =
                                !rpc_dual_slot &&
                                is_final_chunk &&
                                tail_kv1m.is_paging_active() &&
                                (qwen_glim_quest_q_arm != nullptr) &&
                                (qwen_glim_quest_q_read != nullptr);

                            const bool capture_tail_taps =
                                (tap_count > 0u) && qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready();
                            if (qwen_glim_tail_tap_arm) {
                                qwen_glim_tail_tap_arm(capture_tail_taps);
                            }
                            if (run_tail_quest_2pass) {
                                qwen_glim_quest_q_arm(true, std::min<std::uint32_t>(count, 64u));
                            }

                            llama_batch_ext_clear(tail_batch);
                            for (std::uint32_t i = 0u; i < count; ++i) {
                                const llama_embd embd_i{
                                    cur_pf.x27_f32.data() + std::size_t(i) * glimmer15_dual::kDualEmbdDim,
                                    1u,
                                    glimmer15_dual::kDualEmbdDim
                                };
                                const int32_t idx = llama_batch_ext_add_embd(tail_batch, rpc_seq_id, embd_i);
                                const llama_pos cpos = static_cast<llama_pos>(pos_base) + static_cast<llama_pos>(i);
                                const bool want_out = is_final_chunk && (i + 1u == count);
                                if (idx < 0 ||
                                    !llama_batch_ext_set_pos(tail_batch, idx, &cpos) ||
                                    !llama_batch_ext_set_output_logits(tail_batch, idx, want_out)) {
                                    if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                    throw std::runtime_error("Dual-PS5 Tail prefill batch setup failed");
                                }
                            }
                            const std::uint32_t async_tap_cols =
                                (capture_tail_taps && (qwen_glim_dflash2_inject_kv != nullptr) && (tap_count > 0u))
                                    ? std::min<std::uint32_t>(tap_count, kTailTapStageMaxCols)
                                    : 0u;
                            const bool async_deq_taps = (async_tap_cols > 0u);
                            if (async_deq_taps) {
                                // Stage 3A (Plan 9): Hide 3x6656 Q4_0/Q8_0 tap dequantization behind Tail's 24-layer GPU pass!
                                tail_deq_worker.run_async([&, async_tap_cols]() {
                                    if (pf_taps_q4) {
                                        glimmer15_dual::dequantize_taps_3x6656_q4_0(cur_pf.tap_raw.data(), async_tap_cols, tap_f32_stage.data());
                                    } else {
                                        glimmer15_dual::dequantize_taps_3x6656_q8_0(cur_pf.tap_raw.data(), async_tap_cols, tap_f32_stage.data());
                                    }
                                });
                            }
                            {
                                qwen_api_opt::PrefillGuard pg(count, is_final_chunk);
                                if (__real_llama_process(context, LLAMA_PROCESS_TYPE_DECODE, tail_batch) != 0) {
                                    if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                    tail_deq_worker.wait();
                                    throw std::runtime_error("Dual-PS5 Tail prefill llama_process failed");
                                }
                                llama_synchronize(context);
                            }
                            if (qwen_glim_tail_tap_arm) {
                                qwen_glim_tail_tap_arm(false);
                            }
                            if (qwen_glim_tail_tap_set_want_h51) {
                                qwen_glim_tail_tap_set_want_h51(false);
                            }
                            if (async_deq_taps) {
                                tail_deq_worker.wait();
                            }
                            if (run_tail_quest_2pass) {
                                qwen_glim_quest_q_arm(false, 0u);
                                static thread_local std::vector<float> tl_tail_quest_q;
                                constexpr std::size_t kTailQuestFloats = 8ull * 64ull * 4096ull;
                                if (tl_tail_quest_q.size() < kTailQuestFloats) {
                                    tl_tail_quest_q.resize(kTailQuestFloats);
                                }
                                std::uint32_t n_ql = 0u;
                                const std::uint32_t n_qt = qwen_glim_quest_q_read(tl_tail_quest_q.data(), 8u, &n_ql);
                                if (n_qt > 0u && n_ql > 0u) {
                                    // Preserve Head's 152 synced needle pages and add up to 20 Tail-specific 2-hop pages!
                                    const std::uint32_t swapped_t = tail_kv1m.retrieve_and_swap_topk(
                                        context, pos_base, tl_tail_quest_q.data(), n_ql, n_qt,
                                        /*max_swaps=*/20u,
                                        /*hysteresis_z=*/0.50f,
                                        /*preserve_existing_epoch=*/true);
                                    if (swapped_t > 0u) {
                                        // Tail Pass 2: Re-run final query chunk against Tail's exact Top-172 retrieved pages
                                        // (conditioned on Head's already needle-enriched `x27`) for full 52-layer multi-hop accuracy!
                                        (void)llama_memory_seq_rm(tail_mem, 0, static_cast<llama_pos>(pos_base), -1);
                                        if (qwen_glim_tail_tap_arm) {
                                            qwen_glim_tail_tap_arm(capture_tail_taps);
                                        }
                                        {
                                            qwen_api_opt::PrefillGuard pg_t2(count, true);
                                            if (__real_llama_process(context, LLAMA_PROCESS_TYPE_DECODE, tail_batch) != 0) {
                                                if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                                throw std::runtime_error("Dual-PS5 Tail Quest Pass 2 llama_process failed");
                                            }
                                            llama_synchronize(context);
                                        }
                                        if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                        if (qwen_glim_tail_tap_set_want_h51) qwen_glim_tail_tap_set_want_h51(false);
                                    }
                                }
                            }

                            if (capture_tail_taps && qwen_glim_dflash2_inject_kv) {
                                for (std::uint32_t toff = 0u; toff < async_tap_cols; toff += kTailTapDeqSubCols) {
                                    const std::uint32_t tm = std::min<std::uint32_t>(kTailTapDeqSubCols, async_tap_cols - toff);
                                    (void)qwen_glim_dflash2_inject_kv(
                                        pos_base + static_cast<std::int32_t>(tap_col_offset + toff),
                                        tm,
                                        tap_f32_stage.data() + std::size_t(toff) * glimmer15_dual::kDualTapFloats,
                                        tap_col_offset + toff);
                                }
                                for (std::uint32_t toff = async_tap_cols; toff < tap_count; toff += kTailTapDeqSubCols) {
                                    const std::uint32_t tm = std::min<std::uint32_t>(kTailTapDeqSubCols, tap_count - toff);
                                    if (pf_taps_q4) {
                                        glimmer15_dual::dequantize_taps_3x6656_q4_0(
                                            cur_pf.tap_raw.data() + std::size_t(toff) * glimmer15_dual::kDualTapQ4Bytes,
                                            tm,
                                            tap_f32_buf.data());
                                    } else {
                                        glimmer15_dual::dequantize_taps_3x6656_q8_0(
                                            cur_pf.tap_raw.data() + std::size_t(toff) * glimmer15_dual::kDualTapQ8Bytes,
                                            tm,
                                            tap_f32_buf.data());
                                    }
                                    (void)qwen_glim_dflash2_inject_kv(
                                        pos_base + static_cast<std::int32_t>(tap_col_offset + toff),
                                        tm,
                                        tap_f32_buf.data(),
                                        tap_col_offset + toff);
                                }
                            }
                            tail_rpc_prefill_chunks.fetch_add(1u, std::memory_order_relaxed);

                            if (!is_final_chunk) {
                                continue;
                            }

                            const std::size_t prompt_end_len = static_cast<std::size_t>(pos_base) + count;
                            tail_live_swa_bytes = 0u;
                            tail_live_swa_len   = 0u;
                            tail_live_swa_pmin  = -1;
                            if (!rpc_dual_slot && save_live_swa && qwen_context_swa_seq_get_size && qwen_context_swa_seq_get_data) {
                                const std::size_t swa_sz = qwen_context_swa_seq_get_size(context, 0);
                                if (swa_sz > 0u && swa_sz <= (64u << 20) &&
                                    tail_live_swa_buf.ensure(swa_sz, 768u << 20) &&
                                    tail_live_swa_buf.data() != nullptr) {
                                    const llama_pos spmin = llama_memory_seq_pos_min(tail_mem, 0);
                                    const llama_pos spmax = llama_memory_seq_pos_max(tail_mem, 0);
                                    const std::size_t got_swa = qwen_context_swa_seq_get_data(
                                        context, tail_live_swa_buf.data(), swa_sz, 0);
                                    if (got_swa == swa_sz && spmin >= 0 &&
                                        spmax == static_cast<llama_pos>(prompt_end_len) - 1) {
                                        tail_live_swa_bytes = got_swa;
                                        tail_live_swa_len   = prompt_end_len;
                                        tail_live_swa_pmin  = spmin;
                                    }
                                }
                            }

                            const float * raw_lg = llama_get_logits_ith(context, -1);
                            if (!raw_lg) raw_lg = llama_get_logits_ith(context, 0);
                            if (!raw_lg) {
                                throw std::runtime_error("Dual-PS5 Tail final prefill produced null logits");
                            }

                            const float * out_lg_ptr = raw_lg;
                            std::size_t out_lg_bytes = std::size_t(tail_n_vocab) * sizeof(float);
                            std::int32_t greedy_tok0 = -1;
                            if (pf_compact_sample) {
                                if (use_gpu_pf_q4sk && !glimmer15_dual::is_q4sk_packet(raw_lg, tail_n_vocab)) {
                                    throw std::runtime_error("Dual-PS5 Tail final prefill non-finite Q4SK logits");
                                }
                                if (!glimmer15_dual::encode_q4sk_packet_from_logits(
                                        raw_lg, tail_n_vocab, nullptr, 0u, tx_logits_buf.data())) {
                                    throw std::runtime_error("Dual-PS5 Tail final prefill non-finite Q4SK logits");
                                }
                                (void)glimmer15_dual::decode_q4am_greedy_id(tx_logits_buf.data(), tail_n_vocab, &greedy_tok0);
                                out_lg_ptr   = tx_logits_buf.data();
                                out_lg_bytes = glimmer15_dual::kDualQ4skBytes;
                            } else if (!need_full_logits) {
                                if (!glimmer15_dual::encode_q4am_packet_from_logits(
                                        raw_lg, tail_n_vocab, tx_logits_buf.data(), &greedy_tok0)) {
                                    throw std::runtime_error("Dual-PS5 Tail final prefill non-finite Q4AM logits");
                                }
                                out_lg_ptr   = tx_logits_buf.data();
                                out_lg_bytes = glimmer15_dual::kDualQ4amBytes;
                            }

                            glimmer15_dual::DualDraftBlockTail dtail{};
                            dtail.anchor_tok = -1;
                            dtail.n_draft    = 0u;
                            std::uint32_t pf_sent_na = 0u;
                            std::uint32_t pf_sent_tot = 0u;
                            if (!need_full_logits && want_dflash && glimmer15_dual_cfg.dflash2_enabled &&
                                qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                                greedy_tok0 >= 0) {
                                if (qwen_glim_dflash2_observe_and_count_hits) {
                                    const std::uint32_t h0 = qwen_glim_dflash2_observe_and_count_hits(&greedy_tok0, 1u);
                                    if (greedy_tok0 < 200000) {
                                        tail_sl_cov_ema = 0.975f * tail_sl_cov_ema + 0.025f * ((h0 > 0u) ? 1.0f : 0.0f);
                                    }
                                } else if (qwen_glim_dflash2_observe_tokens) {
                                    qwen_glim_dflash2_observe_tokens(&greedy_tok0, 1u);
                                }
                            }
                            // Plan 1A: Head has already seeded all prompt tokens via `kDualKvObserveTokens` prior to prefill;
                            // enable 49K Shortlist LM Head from Step 0 (prefill + decode) whenever coverage EMA >= 0.935!
                            const bool pf_use_sl_lmh = pf_force_sl_lmh
                                ? true
                                : (pf_force_full_lmh ? false : (tail_sl_cov_ema >= 0.800f));
                            const std::uint32_t pf_sl_flag    = pf_use_sl_lmh ? (1u << 20u) : 0u;
                            const std::uint32_t pf_cap_a_flag = pf_enable_idle_la ? (1u << 21u) : 0u;
                            const std::uint32_t pf_eff_bt = (req_block_toks >= 2u && req_block_toks <= 16u)
                                ? req_block_toks
                                : glimmer15_dual_cfg.dflash2_block_tokens;
                            if (!need_full_logits && want_dflash && glimmer15_dual_cfg.dflash2_enabled &&
                                qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                                greedy_tok0 >= 0 &&
                                (!tail_vocab || !llama_vocab_is_eog(tail_vocab, greedy_tok0))) {
                                dtail.anchor_tok = greedy_tok0;
                                const std::uint32_t pf_no_side = (!pf_tree_dft || !can_tail_tree) ? (1u << 15u) : 0u;
                                const std::uint32_t pf_stoch_flg = pf_compact_sample ? (1u << 19u) : 0u;
                                if (pf_no_side == 0u && qwen_glim_dflash2_draft_tree16 != nullptr && qwen_kv_arm_tree16 != nullptr) {
                                    const std::uint32_t pf_bt16 = pf_eff_bt;
                                    const std::uint32_t pf_mv16 = pf_compact_sample ? 5u : 4u;
                                    std::int32_t tree32[32]{};
                                    (void)qwen_glim_dflash2_draft_tree16(
                                        greedy_tok0,
                                        static_cast<std::int32_t>(prompt_end_len),
                                        pf_bt16 | (pf_mv16 << 8u) | pf_sl_flag | pf_cap_a_flag | pf_stoch_flg,
                                        req_p_min,
                                        tree32);
                                    if (tail_vocab && tree32[0] > 0) {
                                        const std::uint32_t raw_nd = std::min<std::uint32_t>(15u, static_cast<std::uint32_t>(tree32[0]));
                                        bool bad_col[16]{};
                                        for (std::uint32_t c = 1u; c <= raw_nd; ++c) {
                                            const std::int32_t t = tree32[2u + (c - 1u)];
                                            const std::int32_t p = (c == 1u) ? 0 : tree32[17u + (c - 1u)];
                                            if (t < 0 || p < 0 || p >= static_cast<std::int32_t>(c) || bad_col[p] || llama_vocab_is_eog(tail_vocab, t)) {
                                                bad_col[c] = true;
                                                tree32[2u + (c - 1u)] = -1;
                                            }
                                        }
                                    }
                                    glimmer15_dual::DualTree16Spec pf_t16{};
                                    if (pf_t16.init_from_tree32(tree32, pf_mv16)) {
                                        pf_t16.pack_into_dtail(greedy_tok0, false, dtail);
                                        pf_sent_na  = pf_t16.n_a;
                                        pf_sent_tot = pf_t16.n_draft;
                                    }
                                } else if (qwen_glim_dflash2_draft_tree8 != nullptr) {
                                    const std::uint32_t eff_mv =
                                        std::min<std::uint32_t>(7u, std::max<std::uint32_t>(1u, pf_eff_bt - 1u));
                                    std::int32_t tree24[24]{};
                                    (void)qwen_glim_dflash2_draft_tree8(
                                        greedy_tok0,
                                        static_cast<std::int32_t>(prompt_end_len),
                                        pf_eff_bt | (eff_mv << 8u) | pf_no_side | pf_sl_flag | pf_cap_a_flag | pf_stoch_flg,
                                        req_p_min,
                                        tree24);
                                    const std::uint32_t raw_na = (tree24[0] > 0 && tree24[0] <= 7) ? static_cast<std::uint32_t>(tree24[0]) : 0u;
                                    std::uint32_t na = 0u;
                                    while (na < raw_na && tree24[1u + na] >= 0 &&
                                           (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree24[1u + na]))) {
                                        ++na;
                                    }
                                    const std::uint32_t sb = (pf_no_side == 0u && tree24[8] >= 0 && static_cast<std::uint32_t>(tree24[8]) < na) ? static_cast<std::uint32_t>(tree24[8]) : 0u;
                                    std::uint32_t nb = 0u;
                                    if (pf_no_side == 0u && na > 0u && na < eff_mv && tree24[9] > 0 && tree24[8] >= 0 && static_cast<std::uint32_t>(tree24[8]) < na) {
                                        const std::uint32_t lim_nb = std::min<std::uint32_t>({ 2u, static_cast<std::uint32_t>(tree24[9]), eff_mv - na });
                                        while (nb < lim_nb && tree24[10u + nb] >= 0 &&
                                               (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree24[10u + nb]))) {
                                            ++nb;
                                        }
                                    }
                                    std::uint32_t sc = 0u;
                                    std::uint32_t nc = 0u;
                                    if (nb > 0u && (na + nb) < eff_mv && tree24[15] > 0 && tree24[14] >= 0 &&
                                        static_cast<std::uint32_t>(tree24[14]) < na && tree24[16] >= 0 &&
                                        (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree24[16]))) {
                                        sc = static_cast<std::uint32_t>(tree24[14]);
                                        nc = 1u;
                                    }
                                    for (std::uint32_t j = 0u; j < na; ++j) dtail.draft_ids[j] = tree24[1u + j];
                                    for (std::uint32_t jb = 0u; jb < nb; ++jb) dtail.draft_ids[na + jb] = tree24[10u + jb];
                                    if (nc > 0u) dtail.draft_ids[na + nb] = tree24[16];
                                    dtail.n_draft = na | (sb << 8u) | (nb << 16u) | ((sc & 0xFu) << 24u) | ((nc & 0xFu) << 28u);
                                    if (na > 0u && (static_cast<std::uint32_t>(tree24[18]) & glimmer15_dual::kDualPfMagicMask) == glimmer15_dual::kDualPfMagicTag) {
                                        const std::uint32_t pf_hdr  = static_cast<std::uint32_t>(tree24[18]);
                                        const std::uint32_t pf_acc  = (pf_hdr >> 8u) & 0x0Fu;
                                        const std::uint32_t pf_cols = pf_hdr & 0xFFu;
                                        if (pf_acc <= na && pf_cols >= 2u && pf_cols <= 4u) {
                                            std::uint32_t vpc = 0u;
                                            while (vpc < pf_cols && tree24[19u + vpc] >= 0 &&
                                                   static_cast<std::uint32_t>(tree24[19u + vpc]) < tail_n_vocab &&
                                                   (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree24[19u + vpc]))) {
                                                dtail.draft_ids[9u + vpc] = tree24[19u + vpc];
                                                ++vpc;
                                            }
                                            if (vpc >= 2u) {
                                                dtail.draft_ids[8] = static_cast<std::int32_t>(
                                                    glimmer15_dual::kDualPfMagicTag | ((pf_acc & 0x0Fu) << 8u) | (vpc & 0xFFu));
                                            }
                                        }
                                    }
                                    pf_sent_na  = na;
                                    pf_sent_tot = na + nb + nc;
                                } else if (qwen_glim_dflash2_draft_block) {
                                    dtail.n_draft = qwen_glim_dflash2_draft_block(
                                        greedy_tok0,
                                        static_cast<std::int32_t>(prompt_end_len),
                                        pf_eff_bt | pf_sl_flag | pf_cap_a_flag,
                                        req_p_min,
                                        dtail.draft_ids);
                                    pf_sent_na  = dtail.n_draft & 0xFFu;
                                    pf_sent_tot = pf_sent_na;
                                }
                            }

                            const bool pf_stream_idle_pf =
                                !rpc_dual_slot &&
                                pf_sent_na >= 1u &&
                                (qwen_glim_dflash2_run_idle_head_prefetch != nullptr);
                            if (pf_stream_idle_pf) {
                                if ((dtail.n_draft & glimmer15_dual::kDualTree16WireBit) != 0u) {
                                    dtail.n_draft |= glimmer15_dual::kDualTree16StreamPfBit;
                                } else {
                                    dtail.draft_ids[8] = static_cast<std::int32_t>(glimmer15_dual::kDualPfStreamingTag);
                                }
                            }

                            glimmer15_dual::DualRpcRespHeader resp{};
                            resp.magic         = glimmer15_dual::kDualRespMagic;
                            resp.cmd           = req.cmd;
                            resp.status        = glimmer15_dual::kDualStatusOk;
                            resp.seq_no        = req.seq_no;
                            resp.payload_bytes = static_cast<std::uint32_t>(out_lg_bytes + sizeof(dtail));

                            struct iovec iov[3] = {
                                { &resp, sizeof(resp) },
                                { const_cast<float *>(out_lg_ptr), out_lg_bytes },
                                { &dtail, sizeof(dtail) }
                            };
                            if (!glimmer15_dual::send_iov_exact(cfd, iov, 3)) break;
                            tail_rpc_bytes_tx.fetch_add(sizeof(resp) + out_lg_bytes + sizeof(dtail), std::memory_order_relaxed);
                            if (pf_stream_idle_pf) {
                                glimmer15_dual::DualPrefetchHintPayload pf_pkt{};
                                qwen_glim_dflash2_run_idle_head_prefetch(
                                    greedy_tok0,
                                    static_cast<std::int32_t>(prompt_end_len),
                                    dtail.n_draft,
                                    dtail.draft_ids,
                                    pf_sl_flag | (pf_compact_sample ? (1u << 19u) : 0u),
                                    req_p_min,
                                    pf_pkt.words);
                                if (!glimmer15_dual::send_all_exact(cfd, &pf_pkt, sizeof(pf_pkt))) break;
                                tail_rpc_bytes_tx.fetch_add(sizeof(pf_pkt), std::memory_order_relaxed);
                            } else if (!rpc_dual_slot && pf_enable_idle_la && pf_sent_na >= 1u && pf_sent_tot >= 1u &&
                                qwen_glim_dflash2_run_idle_lookahead != nullptr) {
                                qwen_glim_dflash2_run_idle_lookahead(
                                    /*need_inject_and_pass_a=*/false,
                                    0, 0u, nullptr, nullptr,
                                    greedy_tok0,
                                    static_cast<std::int32_t>(prompt_end_len),
                                    dtail.n_draft,
                                    dtail.draft_ids,
                                    /*allow_pass_b=*/true,
                                    pf_eff_bt | pf_sl_flag,
                                    req_p_min);
                            }
                            continue;
                        }

                        if (req.cmd == glimmer15_dual::kDualCmdDecodeVerify) {
                            const std::int32_t  cur_pos = req.arg0;
                            const std::uint32_t n_cols  = static_cast<std::uint32_t>(req.arg1);
                            if (cur_pos < 0 || n_cols == 0u || n_cols > glimmer15_dual::kDualMaxVerifyCols) {
                                break;
                            }
                            const bool need_full_logits   = (req.flags & glimmer15_dual::kDualDecodeFlagFullLogits) != 0u;
                            const bool want_dflash        = (req.flags & glimmer15_dual::kDualDecodeFlagWantDflash) != 0u;
                            const bool dec_x27_q16        = (req.flags & glimmer15_dual::kDualDecodeFlagX27Q16) != 0u;
                            const bool dec_taps_q4        = (req.flags & glimmer15_dual::kDualDecodeFlagTapsQ4) != 0u;
                            const bool dec_compact_sample = (!need_full_logits && ((req.flags & glimmer15_dual::kDualDecodeFlagCompactSample) != 0u));
                            const bool dec_defer_commit   = (dec_compact_sample && ((req.flags & glimmer15_dual::kDualDecodeFlagDeferCommit) != 0u));
                            const bool dec_compact_top2   = (!need_full_logits && !dec_compact_sample && ((req.flags & glimmer15_dual::kDualDecodeFlagCompactTop2) != 0u));
                            const bool req_tree_verify    = ((req.flags & glimmer15_dual::kDualDecodeFlagTreeVerify) != 0u);
                            const bool dec_want_h51       = (!need_full_logits && !dec_compact_sample && ((req.flags & glimmer15_dual::kDualDecodeFlagWantH51) != 0u));

                            const std::size_t x27_wire_bytes = dec_x27_q16
                                ? (std::size_t(n_cols) * glimmer15_dual::kDualX27Q16Bytes)
                                : (std::size_t(n_cols) * glimmer15_dual::kDualEmbdDim * sizeof(float));
                            const std::size_t tap_stride_b = dec_taps_q4
                                ? glimmer15_dual::kDualTapQ4Bytes
                                : glimmer15_dual::kDualTapQ8Bytes;
                            const std::size_t tap_bytes = want_dflash ? (std::size_t(n_cols) * tap_stride_b) : 0u;
                            const std::size_t base_payload_b = sizeof(glimmer15_dual::DualDecodeMetaPayload) + x27_wire_bytes + tap_bytes;
                            if (dec_compact_sample) {
                                if (req.payload_bytes < base_payload_b + 2u * sizeof(std::uint32_t)) break;
                            } else {
                                if (req.payload_bytes != base_payload_b) break;
                            }
                            glimmer15_dual::DualDecodeMetaPayload meta{};
                            if (!glimmer15_dual::recv_all_exact(cfd, &meta, sizeof(meta))) break;
                            if (dec_x27_q16) {
                                if (!glimmer15_dual::recv_all_exact(cfd, x27_q16_buf.data(), x27_wire_bytes)) break;
                                glimmer15_dual::dequantize_q16_0_span_f32(
                                    x27_q16_buf.data(), n_cols * glimmer15_dual::kDualEmbdDim, x27_buf.data());
                            } else {
                                if (!glimmer15_dual::recv_all_exact(cfd, x27_buf.data(), x27_wire_bytes)) break;
                            }
                            if (tap_bytes > 0u && !glimmer15_dual::recv_all_exact(cfd, tap_q8_buf.data(), tap_bytes)) break;
                            std::uint32_t n_pen_in = 0u;
                            std::int32_t  pen_ids_in[glimmer15_dual::kDualMaxPenIds]{};
                            if (dec_compact_sample) {
                                std::uint32_t pen_hdr[2]{};
                                if (!glimmer15_dual::recv_all_exact(cfd, pen_hdr, sizeof(pen_hdr))) break;
                                n_pen_in = pen_hdr[0];
                                if (n_pen_in > glimmer15_dual::kDualMaxPenIds ||
                                    req.payload_bytes != base_payload_b + sizeof(pen_hdr) + std::size_t(n_pen_in) * sizeof(std::int32_t)) {
                                    break;
                                }
                                if (n_pen_in > 0u && !glimmer15_dual::recv_all_exact(cfd, pen_ids_in, std::size_t(n_pen_in) * sizeof(std::int32_t))) {
                                    break;
                                }
                            }

                            const std::uint32_t raw_meta_bt    = meta.block_tokens & 0xFFu;
                            const std::uint32_t meta_bt        = raw_meta_bt & 0x1Fu;
                            const bool meta_enable_idle_la     = (raw_meta_bt & glimmer15_dual::kDualWireBtEnableIdleLa) != 0u;
                            const bool meta_force_sl_lmh       = (raw_meta_bt & glimmer15_dual::kDualWireBtForceShortlist) != 0u;
                            const bool meta_force_full_lmh     = (raw_meta_bt & glimmer15_dual::kDualWireBtForceFullLmh) != 0u;
                            const bool meta_disable_head_pf    = (meta.block_tokens & glimmer15_dual::kDualWireMetaDisableHeadPf) != 0u;
                            const std::uint32_t meta_mv        = (meta.block_tokens >> 8u) & 0x3Fu;
                            const bool meta_no_next_tree   = ((meta.block_tokens & (1u << 15u)) != 0u);
                            const std::uint32_t tree_na_in = (meta.block_tokens >> 16u) & 0xFu;
                            const std::uint32_t tree_sb_in = (meta.block_tokens >> 20u) & 0xFu;
                            const std::uint32_t tree_nb_in = (meta.block_tokens >> 24u) & 0x3u;
                            const std::uint32_t tree_sc_in = (meta.block_tokens >> 26u) & 0xFu;
                            const std::uint32_t tree_nc_in = (meta.block_tokens >> 30u) & 0x3u;
                            glimmer15_dual::DualTree16Spec tail_t16{};
                            const bool use_tail_tree16 =
                                req_tree_verify &&
                                (qwen_kv_arm_tree16 != nullptr) &&
                                (qwen_kv_disarm_tree16 != nullptr) &&
                                (qwen_kv_commit_tree16 != nullptr) &&
                                tail_t16.unpack_from_meta(meta, n_cols);
                            bool use_tail_tree = (!rpc_dual_slot && !use_tail_tree16 && req_tree_verify && can_tail_tree && qwen_kv_set_tree_prefix_end_pos != nullptr &&
                                                  tree_nb_in >= 1u && tree_nb_in <= 2u && tree_nc_in <= 1u &&
                                                  tree_na_in > 0u && tree_sb_in < tree_na_in &&
                                                  (tree_nc_in == 0u || tree_sc_in < tree_na_in) &&
                                                  n_cols == 1u + tree_na_in + tree_nb_in + tree_nc_in);
                            const std::uint32_t m_a_tail = use_tail_tree16 ? tail_t16.n_a : (use_tail_tree ? tree_na_in : (n_cols - 1u));

                            drv_epoch.begin();
                            if (qwen_glim_dflash2_set_slot_mode) {
                                qwen_glim_dflash2_set_slot_mode(rpc_slot_idx, rpc_dual_slot, false);
                            }
                            if (!rpc_dual_slot) {
                                (void)llama_memory_seq_rm(tail_mem, 1, -1, -1);
                                (void)llama_memory_seq_rm(tail_mem, 2, -1, -1);
                            }
                            if (llama_memory_seq_pos_max(tail_mem, rpc_seq_id) >= static_cast<llama_pos>(cur_pos)) {
                                (void)llama_memory_seq_rm(tail_mem, rpc_seq_id, static_cast<llama_pos>(cur_pos), -1);
                                if (qwen_glim_dflash2_trim_kv) qwen_glim_dflash2_trim_kv(cur_pos);
                            }
                            const std::int32_t swa_keep = rpc_dual_slot ? 2048 : 2304;
                            if (cur_pos >= swa_keep && qwen_context_iswa_prune_swa_before != nullptr) {
                                (void)qwen_context_iswa_prune_swa_before(context, rpc_seq_id, cur_pos - swa_keep);
                            }
                            bool tail_dec_quest_armed = false;
                            if (!rpc_dual_slot && glimmer15::glimmer15_tiered_kv_1m().is_enabled()) {
                                if (!glimmer15::glimmer15_tiered_kv_1m().before_batch(context, cur_pos, n_cols)) {
                                    throw std::runtime_error("Dual-PS5 Tail 1M Tiered KV before_batch failed on decode");
                                }
                                if (glimmer15::glimmer15_tiered_kv_1m().is_paging_active() &&
                                    qwen_glim_quest_q_arm != nullptr &&
                                    qwen_glim_quest_q_read != nullptr &&
                                    ((tail_rpc_decode_steps.load(std::memory_order_relaxed) & 15ull) == 15ull)) {
                                    tail_dec_quest_armed = true;
                                    qwen_glim_quest_q_arm(true, std::min<std::uint32_t>(n_cols, 4u));
                                }
                            }

                            qwen_app_route_phase(true);
                            const bool use_gpu_dec_q4sk =
                                !need_full_logits && dec_compact_sample &&
                                (qwen_context_set_q4sk_logits_mode != nullptr) &&
                                (qwen_vk_set_q4sk_pen_ids != nullptr);
                            if (qwen_context_set_q4sk_logits_mode) {
                                if (use_gpu_dec_q4sk) {
                                    qwen_vk_set_q4sk_pen_ids(pen_ids_in, n_pen_in, tail_n_vocab);
                                }
                                qwen_context_set_q4sk_logits_mode(context, use_gpu_dec_q4sk);
                            }
                            if (qwen_context_set_full_logits_mode) {
                                qwen_context_set_full_logits_mode(context, need_full_logits || (dec_compact_sample && !use_gpu_dec_q4sk));
                            }
                            if (qwen_vk_set_strict_fp16_determinism) {
                                qwen_vk_set_strict_fp16_determinism((req.flags & glimmer15_dual::kDualDecodeFlagStrictFp16) != 0u);
                            }
                            if (qwen_reset_vk_serialized_flops_cap) {
                                qwen_reset_vk_serialized_flops_cap();
                            }

                            const bool run_df =
                                want_dflash && !need_full_logits && glimmer15_dual_cfg.dflash2_enabled &&
                                qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready();
                            if (qwen_glim_tail_tap_set_want_h51) {
                                qwen_glim_tail_tap_set_want_h51(run_df && dec_want_h51);
                            }
                            if (qwen_glim_tail_tap_arm) {
                                qwen_glim_tail_tap_arm(run_df);
                            }

                            struct TailTreePrefGuard {
                                bool active;
                                explicit TailTreePrefGuard(bool en, llama_pos pos) noexcept : active(en) {
                                    if (active && qwen_kv_set_tree_prefix_end_pos) qwen_kv_set_tree_prefix_end_pos(pos);
                                }
                                void release() noexcept {
                                    if (active && qwen_kv_set_tree_prefix_end_pos) {
                                        qwen_kv_set_tree_prefix_end_pos(-1);
                                        active = false;
                                    }
                                }
                                ~TailTreePrefGuard() { release(); }
                            } tt_pref_guard(use_tail_tree, static_cast<llama_pos>(cur_pos));

                            struct TailTree16Guard {
                                bool active;
                                llama_seq_id seq_id;
                                llama_pos base_p;
                                bool committed = false;
                                TailTree16Guard(bool en, llama_seq_id sid, llama_pos pos, std::uint32_t nc, const std::uint16_t * am, std::uint16_t sm) noexcept
                                    : active(en), seq_id(sid), base_p(pos) {
                                    if (active && qwen_kv_arm_tree16) {
                                        qwen_kv_arm_tree16(seq_id, base_p, nc, am, sm);
                                    }
                                }
                                void disarm() noexcept {
                                    if (active && qwen_kv_disarm_tree16) {
                                        qwen_kv_disarm_tree16();
                                    }
                                }
                                void commit(std::uint16_t keep_mask) noexcept {
                                    if (active && !committed && qwen_kv_commit_tree16) {
                                        qwen_kv_commit_tree16(seq_id, base_p, keep_mask);
                                        committed = true;
                                    }
                                }
                                ~TailTree16Guard() {
                                    disarm();
                                    if (active && !committed && qwen_kv_commit_tree16) {
                                        qwen_kv_commit_tree16(seq_id, base_p, 0u);
                                    }
                                }
                            } tt16_guard(
                                use_tail_tree16,
                                rpc_seq_id,
                                static_cast<llama_pos>(cur_pos),
                                n_cols,
                                tail_t16.anc_mask,
                                tail_t16.spine_mask);

                            llama_batch_ext_clear(tail_batch);
                            if (use_tail_tree16) {
                                for (std::uint32_t j = 0u; j < n_cols; ++j) {
                                    const llama_embd embd_j{
                                        x27_buf.data() + std::size_t(j) * glimmer15_dual::kDualEmbdDim,
                                        1u,
                                        glimmer15_dual::kDualEmbdDim
                                    };
                                    const int32_t bidx = llama_batch_ext_add_embd(tail_batch, rpc_seq_id, embd_j);
                                    const llama_pos bpos = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(tail_t16.depth[j]);
                                    if (bidx < 0 ||
                                        !llama_batch_ext_set_pos(tail_batch, bidx, &bpos) ||
                                        !llama_batch_ext_set_output_logits(tail_batch, bidx, true)) {
                                        if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                        throw std::runtime_error("Dual-PS5 Tail Tree-16 batch setup failed");
                                    }
                                }
                            } else if (use_tail_tree) {
                                {
                                    const llama_embd embd0{ x27_buf.data(), 1u, glimmer15_dual::kDualEmbdDim };
                                    const int32_t bidx0 = llama_batch_ext_add_embd(tail_batch, 0, embd0);
                                    const llama_pos bpos0 = static_cast<llama_pos>(cur_pos);
                                    if (bidx0 < 0 ||
                                        !llama_batch_ext_add_seq(tail_batch, bidx0, 1) ||
                                        (tree_nc_in > 0u && !llama_batch_ext_add_seq(tail_batch, bidx0, 2)) ||
                                        !llama_batch_ext_set_pos(tail_batch, bidx0, &bpos0) ||
                                        !llama_batch_ext_set_output_logits(tail_batch, bidx0, true)) {
                                        if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                        throw std::runtime_error("Dual-PS5 Tail CTree-6 root setup failed");
                                    }
                                }
                                for (std::uint32_t j = 0u; j < m_a_tail; ++j) {
                                    const llama_embd embd_j{
                                        x27_buf.data() + std::size_t(1u + j) * glimmer15_dual::kDualEmbdDim,
                                        1u,
                                        glimmer15_dual::kDualEmbdDim
                                    };
                                    const int32_t bidx = llama_batch_ext_add_embd(tail_batch, 0, embd_j);
                                    const llama_pos bpos = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(1u + j);
                                    if (bidx < 0 ||
                                        (j < tree_sb_in && !llama_batch_ext_add_seq(tail_batch, bidx, 1)) ||
                                        (tree_nc_in > 0u && j < tree_sc_in && !llama_batch_ext_add_seq(tail_batch, bidx, 2)) ||
                                        !llama_batch_ext_set_pos(tail_batch, bidx, &bpos) ||
                                        !llama_batch_ext_set_output_logits(tail_batch, bidx, true)) {
                                        if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                        throw std::runtime_error("Dual-PS5 Tail CTree-6 Branch A setup failed");
                                    }
                                }
                                for (std::uint32_t jb = 0u; jb < tree_nb_in; ++jb) {
                                    const llama_embd embd_b{
                                        x27_buf.data() + std::size_t(1u + m_a_tail + jb) * glimmer15_dual::kDualEmbdDim,
                                        1u,
                                        glimmer15_dual::kDualEmbdDim
                                    };
                                    const int32_t bidx_b = llama_batch_ext_add_embd(tail_batch, 1, embd_b);
                                    const llama_pos bpos_b = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(1u + tree_sb_in + jb);
                                    if (bidx_b < 0 ||
                                        !llama_batch_ext_set_pos(tail_batch, bidx_b, &bpos_b) ||
                                        !llama_batch_ext_set_output_logits(tail_batch, bidx_b, true)) {
                                        if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                        throw std::runtime_error("Dual-PS5 Tail CTree-6 Branch B setup failed");
                                    }
                                }
                                if (tree_nc_in > 0u) {
                                    const llama_embd embd_c{
                                        x27_buf.data() + std::size_t(1u + m_a_tail + tree_nb_in) * glimmer15_dual::kDualEmbdDim,
                                        1u,
                                        glimmer15_dual::kDualEmbdDim
                                    };
                                    const int32_t bidx_c = llama_batch_ext_add_embd(tail_batch, 2, embd_c);
                                    const llama_pos bpos_c = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(1u + tree_sc_in);
                                    if (bidx_c < 0 ||
                                        !llama_batch_ext_set_pos(tail_batch, bidx_c, &bpos_c) ||
                                        !llama_batch_ext_set_output_logits(tail_batch, bidx_c, true)) {
                                        if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                        throw std::runtime_error("Dual-PS5 Tail CTree-6 Branch C setup failed");
                                    }
                                }
                            } else {
                                for (std::uint32_t j = 0u; j < n_cols; ++j) {
                                    const llama_embd embd_j{
                                        x27_buf.data() + std::size_t(j) * glimmer15_dual::kDualEmbdDim,
                                        1u,
                                        glimmer15_dual::kDualEmbdDim
                                    };
                                    const int32_t bidx = llama_batch_ext_add_embd(tail_batch, rpc_seq_id, embd_j);
                                    const llama_pos bpos = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(j);
                                    if (bidx < 0 ||
                                        !llama_batch_ext_set_pos(tail_batch, bidx, &bpos) ||
                                        !llama_batch_ext_set_output_logits(tail_batch, bidx, true)) {
                                        if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                        throw std::runtime_error("Dual-PS5 Tail decode batch setup failed");
                                    }
                                }
                            }
                            struct TailDecDeqGuard {
                                TailPrefillDeqWorker & w;
                                ~TailDecDeqGuard() { w.wait(); }
                            } dec_deq_guard{ tail_deq_worker };
                            const bool async_dec_deq_taps = false; // Inline L1 AVX2 dequant (~0.015 ms) avoids pthread wake/fastwait contention!
                            if (async_dec_deq_taps) {
                                // Wave 3 Plan B: Hide 100% of 3x6656 Q4_0/Q8_0 decode tap dequantization behind Tail's 22 ms 24-layer GPU pass!
                                tail_deq_worker.run_async([&]() {
                                    if (dec_taps_q4) {
                                        glimmer15_dual::dequantize_taps_3x6656_q4_0(tap_q8_buf.data(), n_cols, tap_f32_stage.data());
                                    } else {
                                        glimmer15_dual::dequantize_taps_3x6656_q8_0(tap_q8_buf.data(), n_cols, tap_f32_stage.data());
                                    }
                                });
                            }
                            {
                                qwen_api_opt::DecodeAsyncGuard dag;
                                const int trc = __real_llama_process(context, LLAMA_PROCESS_TYPE_DECODE, tail_batch);
                                tt_pref_guard.release();
                                tt16_guard.disarm();
                                if (trc != 0) {
                                    if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                    tail_deq_worker.wait();
                                    (void)llama_memory_seq_rm(tail_mem, 1, -1, -1);
                                    (void)llama_memory_seq_rm(tail_mem, 2, -1, -1);
                                    throw std::runtime_error("Dual-PS5 Tail decode llama_process failed");
                                }
                                llama_synchronize(context);
                                qwen_app_protection_commit();
                            }
                            if (qwen_glim_tail_tap_arm) {
                                qwen_glim_tail_tap_arm(false);
                            }
                            if (qwen_glim_tail_tap_set_want_h51) {
                                qwen_glim_tail_tap_set_want_h51(false);
                            }
                            if (async_dec_deq_taps) {
                                tail_deq_worker.wait();
                            }
                            float * tail_dec_q_ptr = nullptr;
                            std::uint32_t tail_dec_q_l = 0u, tail_dec_q_t = 0u;
                            static thread_local std::vector<float> tl_tail_dec_q;
                            if (tail_dec_quest_armed) {
                                qwen_glim_quest_q_arm(false, 0u);
                                constexpr std::size_t kTailDecQFloats = 8ull * 4ull * 4096ull;
                                if (tl_tail_dec_q.size() < kTailDecQFloats) tl_tail_dec_q.resize(kTailDecQFloats);
                                tail_dec_q_t = qwen_glim_quest_q_read(tl_tail_dec_q.data(), 8u, &tail_dec_q_l);
                                if (tail_dec_q_t > 0u && tail_dec_q_l > 0u) {
                                    tail_dec_q_ptr = tl_tail_dec_q.data();
                                }
                            }

                            const std::uint32_t row_floats = need_full_logits
                                ? tail_n_vocab
                                : (dec_compact_sample
                                    ? glimmer15_dual::kDualQ4skFloats
                                    : (dec_compact_top2 ? glimmer15_dual::kDualQ4t2Floats : glimmer15_dual::kDualQ4amFloats));
                            std::int32_t tgt_ids[glimmer15_dual::kDualMaxVerifyCols]{};
                            std::int32_t runner_obs_ids[3u * glimmer15_dual::kDualMaxVerifyCols]{};
                            std::uint32_t n_runner_obs = 0u;
                            for (std::uint32_t k = 0u; k < n_cols; ++k) {
                                const float * lg_k = llama_get_logits_ith(context, static_cast<int32_t>(k));
                                if (!lg_k) throw std::runtime_error("Dual-PS5 Tail missing decode output row");
                                if (run_df && !need_full_logits && !dec_compact_sample && n_runner_obs + 3u <= 3u * glimmer15_dual::kDualMaxVerifyCols) {
                                    n_runner_obs += glimmer15_dual::extract_q4am_top3_wg_ids(
                                        lg_k, tail_n_vocab, runner_obs_ids + n_runner_obs);
                                }
                                float * dst_k = tx_logits_buf.data() + std::size_t(k) * row_floats;
                                if (need_full_logits) {
                                    std::memcpy(dst_k, lg_k, std::size_t(tail_n_vocab) * sizeof(float));
                                } else if (dec_compact_sample) {
                                    if (use_gpu_dec_q4sk && !glimmer15_dual::is_q4sk_packet(lg_k, tail_n_vocab)) {
                                        throw std::runtime_error("Dual-PS5 Tail non-finite Q4SK decode logits");
                                    }
                                    if (!glimmer15_dual::encode_q4sk_packet_from_logits(
                                            lg_k, tail_n_vocab, pen_ids_in, n_pen_in, dst_k)) {
                                        throw std::runtime_error("Dual-PS5 Tail non-finite Q4SK decode logits");
                                    }
                                } else if (dec_compact_top2) {
                                    if (!glimmer15_dual::encode_q4t2_packet_from_logits(
                                            lg_k, tail_n_vocab, dst_k, &tgt_ids[k])) {
                                        throw std::runtime_error("Dual-PS5 Tail non-finite compact decode logits");
                                    }
                                } else {
                                    if (!glimmer15_dual::encode_q4am_packet_from_logits(
                                            lg_k, tail_n_vocab, dst_k, &tgt_ids[k])) {
                                        throw std::runtime_error("Dual-PS5 Tail non-finite decode logits");
                                    }
                                }
                            }

                            if (dec_defer_commit) {
                                // Stage 2 (Plan 5 & 6): Stochastic / Penalized Speculative Deferred-Commit Protocol!
                                // 1. Flush Q4SK Top-512+penalized rows (6.2 KiB/col vs 808.2 KiB/col) immediately to Head.
                                // 2. Receive 48-byte DualStochCommitAck containing Head's exact lossless tree-rejection outcome.
                                // 3. Synchronize Tail 24L KV cache + 5L DFlash-2 to Head's exact sampled path & draft next CTree-4 block!
                                tail_rpc_decode_steps.fetch_add(1u, std::memory_order_relaxed);
                                const std::size_t out_lg_bytes = std::size_t(n_cols) * row_floats * sizeof(float);
                                glimmer15_dual::DualRpcRespHeader resp{};
                                resp.magic         = glimmer15_dual::kDualRespMagic;
                                resp.cmd           = req.cmd;
                                resp.status        = glimmer15_dual::kDualStatusOk;
                                resp.seq_no        = req.seq_no;
                                resp.payload_bytes = static_cast<std::uint32_t>(out_lg_bytes);
                                resp.res0          = -1;
                                resp.res1          = 0;
                                struct iovec iov_sk[2] = {
                                    { &resp, sizeof(resp) },
                                    { tx_logits_buf.data(), out_lg_bytes }
                                };
                                if (!glimmer15_dual::send_iov_exact(cfd, iov_sk, 2)) break;

                                // Plan 1B: Hide 100% of Head Q4SK->Sample->SACK RTT + tap dequantization behind speculative DFlash-2!
                                // 1. Dequantize all `n_cols` Head taps into `tap_f32_stage` while Q4SK travels over 1GbE.
                                // 2. When the speculative greedy tree path clears `min_path_margin >= 0.85f`, run `inject_and_draft_tree8`
                                //    concurrently with Head sampling; on exact match, flush `dtail_s` in 0.00 ms upon SACK arrival!
                                const std::uint32_t eff_bt_s =
                                    (meta_bt >= 2u && meta_bt <= 16u) ? meta_bt : glimmer15_dual_cfg.dflash2_block_tokens;
                                const std::uint32_t eff_mv_s =
                                    (meta_mv >= 1u && meta_mv <= 15u)
                                        ? meta_mv
                                        : std::min<std::uint32_t>(7u, std::max<std::uint32_t>(1u, eff_bt_s - 1u));
                                const float eff_pm_s = (meta.p_min >= 0.0f && meta.p_min <= 0.95f)
                                    ? meta.p_min
                                    : glimmer15_dual_cfg.dflash2_p_min;
                                const bool use_sl_s = meta_force_sl_lmh
                                    ? true
                                    : (meta_force_full_lmh ? false : (tail_sl_cov_ema >= 0.800f));
                                const std::uint32_t no_side_flg_s = (meta_no_next_tree || !can_tail_tree) ? (1u << 15u) : 0u;
                                const std::uint32_t sl_flg_s =
                                    no_side_flg_s | (use_sl_s ? (1u << 20u) : 0u) | (1u << 19u);
                                auto pick_bt_df_s = [&](std::uint32_t committed_n) noexcept -> std::uint32_t {
                                    (void)committed_n;
                                    return eff_bt_s; // Keep synchronous/speculative DFlash-2 strictly at fast B=4 (~6.3 ms)!
                                };
                                const std::uint32_t eff_bt_df_s = eff_bt_s;

                                auto pack_stoch_tree18 = [&](const std::int32_t * tree18, glimmer15_dual::DualDraftBlockTail & dst_dt) noexcept {
                                    const std::uint32_t na = (tree18[0] > 0 && tree18[0] <= 7) ? static_cast<std::uint32_t>(tree18[0]) : 0u;
                                    std::uint32_t valid_na = 0u;
                                    while (valid_na < na && tree18[1u + valid_na] >= 0 &&
                                           (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[1u + valid_na]))) {
                                        ++valid_na;
                                    }
                                    const std::uint32_t sb = (no_side_flg_s == 0u && tree18[8] >= 0 && static_cast<std::uint32_t>(tree18[8]) < valid_na)
                                        ? static_cast<std::uint32_t>(tree18[8]) : 0u;
                                    std::uint32_t nb = 0u;
                                    if (no_side_flg_s == 0u && valid_na > 0u && valid_na < eff_mv_s && tree18[9] > 0 &&
                                        tree18[8] >= 0 && static_cast<std::uint32_t>(tree18[8]) < valid_na) {
                                        const std::uint32_t lim_nb = std::min<std::uint32_t>({ 2u, static_cast<std::uint32_t>(tree18[9]), eff_mv_s - valid_na });
                                        while (nb < lim_nb && tree18[10u + nb] >= 0 &&
                                               (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[10u + nb]))) {
                                            ++nb;
                                        }
                                    }
                                    std::uint32_t sc = 0u, nc = 0u;
                                    if (nb > 0u && (valid_na + nb) < eff_mv_s && tree18[15] > 0 && tree18[14] >= 0 &&
                                        static_cast<std::uint32_t>(tree18[14]) < valid_na && tree18[16] >= 0 &&
                                        (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[16]))) {
                                        sc = static_cast<std::uint32_t>(tree18[14]);
                                        nc = 1u;
                                    }
                                    for (std::uint32_t j = 0u; j < valid_na; ++j) dst_dt.draft_ids[j] = tree18[1u + j];
                                    for (std::uint32_t jb = 0u; jb < nb; ++jb) dst_dt.draft_ids[valid_na + jb] = tree18[10u + jb];
                                    if (nc > 0u) dst_dt.draft_ids[valid_na + nb] = tree18[16];
                                    dst_dt.n_draft = valid_na | (sb << 8u) | (nb << 16u) | ((sc & 0xFu) << 24u) | ((nc & 0xFu) << 28u);
                                    dst_dt.draft_ids[8] = 0;
                                    if (!meta_disable_head_pf && valid_na > 0u &&
                                        (static_cast<std::uint32_t>(tree18[18]) & glimmer15_dual::kDualPfMagicMask) == glimmer15_dual::kDualPfMagicTag) {
                                        const std::uint32_t pf_hdr  = static_cast<std::uint32_t>(tree18[18]);
                                        const std::uint32_t pf_acc  = (pf_hdr >> 8u) & 0x0Fu;
                                        const std::uint32_t pf_cols = pf_hdr & 0xFFu;
                                        if (pf_acc <= valid_na && pf_cols >= 2u && pf_cols <= 4u) {
                                            std::uint32_t vpc = 0u;
                                            while (vpc < pf_cols && tree18[19u + vpc] >= 0 &&
                                                   static_cast<std::uint32_t>(tree18[19u + vpc]) < tail_n_vocab &&
                                                   (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[19u + vpc]))) {
                                                dst_dt.draft_ids[9u + vpc] = tree18[19u + vpc];
                                                ++vpc;
                                            }
                                            if (vpc >= 2u) {
                                                dst_dt.draft_ids[8] = static_cast<std::int32_t>(
                                                    glimmer15_dual::kDualPfMagicTag | ((pf_acc & 0x0Fu) << 8u) | (vpc & 0xFFu));
                                            }
                                        }
                                    }
                                };

                                auto sanitize_and_pack_tree32 = [&](std::int32_t * tree32, std::int32_t anchor_t, std::uint32_t mv_cap, glimmer15_dual::DualDraftBlockTail & dst_dt, bool allow_pf24 = false) noexcept -> bool {
                                    if (!tree32 || tree32[0] <= 0 || anchor_t < 0) return false;
                                    if (tail_vocab) {
                                        const std::uint32_t raw_nd = std::min<std::uint32_t>(15u, static_cast<std::uint32_t>(tree32[0]));
                                        bool bad_c[16]{};
                                        for (std::uint32_t c = 1u; c <= raw_nd; ++c) {
                                            const std::int32_t t = tree32[2u + (c - 1u)];
                                            const std::int32_t p = (c == 1u) ? 0 : tree32[17u + (c - 1u)];
                                            if (t < 0 || p < 0 || p >= static_cast<std::int32_t>(c) || bad_c[p] || llama_vocab_is_eog(tail_vocab, t)) {
                                                bad_c[c] = true;
                                                tree32[2u + (c - 1u)] = -1;
                                            }
                                        }
                                    }
                                    glimmer15_dual::DualTree16Spec t16_out{};
                                    if (!t16_out.init_from_tree32(tree32, mv_cap)) return false;
                                    std::int32_t inline_pf5[5]{};
                                    if (allow_pf24 && !meta_disable_head_pf && t16_out.n_draft <= 8u) {
                                        const std::uint32_t pf_hdr32 = static_cast<std::uint32_t>(tree32[32]);
                                        if ((pf_hdr32 & glimmer15_dual::kDualPfMagicMask) == glimmer15_dual::kDualPfMagicTag) {
                                            const std::uint32_t pf_acc32  = (pf_hdr32 >> 8u) & 0x0Fu;
                                            const std::uint32_t pf_cols32 = pf_hdr32 & 0xFFu;
                                            if (pf_acc32 <= t16_out.n_a && pf_cols32 >= 2u && pf_cols32 <= 4u) {
                                                std::uint32_t vpc = 0u;
                                                while (vpc < pf_cols32 && tree32[33u + vpc] >= 0 &&
                                                       static_cast<std::uint32_t>(tree32[33u + vpc]) < tail_n_vocab &&
                                                       (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree32[33u + vpc]))) {
                                                    inline_pf5[1u + vpc] = tree32[33u + vpc];
                                                    ++vpc;
                                                }
                                                if (vpc >= 2u) {
                                                    const bool is_2x2_out =
                                                        ((pf_hdr32 & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u) &&
                                                        (vpc == 4u) &&
                                                        (inline_pf5[3] != inline_pf5[1]);
                                                    const std::uint32_t out_vpc =
                                                        (((pf_hdr32 & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u) && !is_2x2_out)
                                                            ? std::min<std::uint32_t>(2u, vpc)
                                                            : vpc;
                                                    inline_pf5[0] = static_cast<std::int32_t>(
                                                        glimmer15_dual::kDualPfMagicTag |
                                                        (is_2x2_out ? glimmer15_dual::kDualPfDualRoot2x2Bit : 0u) |
                                                        ((pf_acc32 & 0x0Fu) << 8u) |
                                                        (out_vpc & 0xFFu));
                                                }
                                            }
                                        }
                                    }
                                    t16_out.pack_into_dtail(anchor_t, false, dst_dt, (inline_pf5[0] != 0) ? inline_pf5 : nullptr);
                                    return true;
                                };

                                bool taps_pre_dequantized = async_dec_deq_taps;
                                bool spec_df_ran          = false;
                                std::uint32_t spec_n_commit = 0u;
                                std::uint8_t  spec_branch   = 0u;
                                std::uint16_t spec_keep_mask16 = 0u;
                                std::int32_t  spec_bonus    = -1;
                                glimmer15_dual::DualDraftBlockTail spec_dtail{};
                                spec_dtail.anchor_tok = -1;
                                spec_dtail.n_draft    = 0u;

                                if (run_df && n_cols <= kTailTapStageMaxCols) {
                                    if (!taps_pre_dequantized) {
                                        if (dec_taps_q4) {
                                            glimmer15_dual::dequantize_taps_3x6656_q4_0(tap_q8_buf.data(), n_cols, tap_f32_stage.data());
                                        } else {
                                            glimmer15_dual::dequantize_taps_3x6656_q8_0(tap_q8_buf.data(), n_cols, tap_f32_stage.data());
                                        }
                                        taps_pre_dequantized = true;
                                    }

                                    std::int32_t spec_tgt[glimmer15_dual::kDualMaxVerifyCols]{};
                                    float        spec_mgn[glimmer15_dual::kDualMaxVerifyCols]{};
                                    bool         spec_ok = true;
                                    for (std::uint32_t k = 0u; k < n_cols; ++k) {
                                        if (!glimmer15_dual::decode_q4am_greedy_id(
                                                tx_logits_buf.data() + std::size_t(k) * row_floats,
                                                tail_n_vocab,
                                                &spec_tgt[k],
                                                &spec_mgn[k])) {
                                            spec_ok = false;
                                            break;
                                        }
                                    }
                                    if (spec_ok) {
                                        std::uint32_t spec_cols[glimmer15_dual::kDualMaxVerifyCols]{};
                                        spec_cols[0] = 0u;
                                        std::uint32_t s_acc = 0u;
                                        spec_branch = 0u;
                                        spec_keep_mask16 = 1u;
                                        spec_bonus  = spec_tgt[0];
                                        if (use_tail_tree16) {
                                            std::uint32_t cur_c = 0u;
                                            while (true) {
                                                const std::int32_t want = spec_tgt[cur_c];
                                                if (tail_vocab && llama_vocab_is_eog(tail_vocab, want)) {
                                                    spec_bonus = want;
                                                    break;
                                                }
                                                int match_c = -1;
                                                for (std::uint32_t c = cur_c + 1u; c < n_cols; ++c) {
                                                    if (tail_t16.parent_col[c] == cur_c && tail_t16.draft_ids[c - 1u] == want) {
                                                        match_c = static_cast<int>(c);
                                                        break;
                                                    }
                                                }
                                                if (match_c < 0) {
                                                    spec_bonus = want;
                                                    break;
                                                }
                                                cur_c = static_cast<uint32_t>(match_c);
                                                if (cur_c > tail_t16.n_a) spec_branch = 1u;
                                                ++s_acc;
                                                spec_cols[s_acc] = cur_c;
                                                spec_keep_mask16 |= static_cast<std::uint16_t>(1u << cur_c);
                                            }
                                        } else {
                                            for (std::uint32_t k = 0u; k < m_a_tail; ++k) {
                                                if (spec_tgt[k] == meta.draft_ids[k] &&
                                                    (!tail_vocab || !llama_vocab_is_eog(tail_vocab, spec_tgt[k]))) {
                                                    spec_cols[1u + s_acc] = 1u + k;
                                                    ++s_acc;
                                                    spec_keep_mask16 |= static_cast<std::uint16_t>(1u << (1u + k));
                                                    spec_bonus = spec_tgt[k + 1u];
                                                } else if (use_tail_tree && k == tree_sb_in &&
                                                           spec_tgt[k] == meta.draft_ids[m_a_tail] &&
                                                           (!tail_vocab || !llama_vocab_is_eog(tail_vocab, spec_tgt[k]))) {
                                                    spec_branch = 1u;
                                                    spec_cols[1u + s_acc] = 1u + m_a_tail;
                                                    ++s_acc;
                                                    spec_keep_mask16 |= static_cast<std::uint16_t>(1u << (1u + m_a_tail));
                                                    spec_bonus = spec_tgt[1u + m_a_tail];
                                                    if (tree_nb_in >= 2u && spec_bonus == meta.draft_ids[m_a_tail + 1u] &&
                                                        (!tail_vocab || !llama_vocab_is_eog(tail_vocab, spec_bonus))) {
                                                        spec_cols[1u + s_acc] = 1u + m_a_tail + 1u;
                                                        ++s_acc;
                                                        spec_keep_mask16 |= static_cast<std::uint16_t>(1u << (1u + m_a_tail + 1u));
                                                        spec_bonus = spec_tgt[1u + m_a_tail + 1u];
                                                    }
                                                    break;
                                                } else if (use_tail_tree && tree_nc_in >= 1u && k == tree_sc_in &&
                                                           spec_tgt[k] == meta.draft_ids[m_a_tail + tree_nb_in] &&
                                                           (!tail_vocab || !llama_vocab_is_eog(tail_vocab, spec_tgt[k]))) {
                                                    spec_branch = 2u;
                                                    spec_cols[1u + s_acc] = 1u + m_a_tail + tree_nb_in;
                                                    ++s_acc;
                                                    spec_keep_mask16 |= static_cast<std::uint16_t>(1u << (1u + m_a_tail + tree_nb_in));
                                                    spec_bonus = spec_tgt[1u + m_a_tail + tree_nb_in];
                                                    break;
                                                } else {
                                                    spec_bonus = spec_tgt[k];
                                                    break;
                                                }
                                            }
                                        }
                                        spec_n_commit = 1u + s_acc;
                                        float min_path_mgn = spec_mgn[spec_cols[0]];
                                        for (std::uint32_t ci = 1u; ci < spec_n_commit; ++ci) {
                                            min_path_mgn = std::min<float>(min_path_mgn, spec_mgn[spec_cols[ci]]);
                                        }
                                        // Wave 3 Plan D (Two-Tier Stochastic Overlap):
                                        // - Tier 1 (`min_path_mgn >= 1.25f`, >= 94% exact hit rate): run full `inject_and_draft_tree8` (`0.00 ms` dtail send on hit!).
                                        // - Tier 2 (`s_acc >= 1 || min_path_mgn >= 0.35f`): overlap ONLY fast `1.4 ms` 5L KV injection behind `Q4SK->Sample->SACK` RTT,
                                        //   so `spec_path_hit` (~88% of `temp=0.6` steps) skips KV injection without risking a `7.2 ms` wrong-draft GPU stall!
                                        if (min_path_mgn >= 0.88f && spec_bonus >= 0 &&
                                            (!tail_vocab || !llama_vocab_is_eog(tail_vocab, spec_bonus))) {
                                            for (std::uint32_t ci = 0u; ci < spec_n_commit; ++ci) {
                                                std::memcpy(
                                                    tap_f32_buf.data() + std::size_t(ci) * glimmer15_dual::kDualTapFloats,
                                                    tap_f32_stage.data() + std::size_t(spec_cols[ci]) * glimmer15_dual::kDualTapFloats,
                                                    glimmer15_dual::kDualTapFloats * sizeof(float));
                                            }
                                            const std::int32_t spec_end = cur_pos + static_cast<std::int32_t>(spec_n_commit);
                                            spec_dtail.anchor_tok = spec_bonus;
                                            if (no_side_flg_s == 0u && qwen_glim_dflash2_inject_and_draft_tree16 != nullptr && qwen_kv_arm_tree16 != nullptr) {
                                                std::int32_t spec_tree32[37]{};
                                                const std::uint32_t blk_arg16 = pick_bt_df_s(spec_n_commit) | (eff_mv_s << 8u) | sl_flg_s;
                                                (void)qwen_glim_dflash2_inject_and_draft_tree16(
                                                    cur_pos, spec_n_commit, tap_f32_buf.data(), 0u, spec_cols,
                                                    spec_bonus, spec_end, blk_arg16, eff_pm_s, spec_tree32);
                                                if (!sanitize_and_pack_tree32(spec_tree32, spec_bonus, eff_mv_s, spec_dtail, false)) {
                                                    spec_dtail.anchor_tok = -1;
                                                    spec_dtail.n_draft    = 0u;
                                                }
                                                spec_df_ran = true;
                                            } else if (qwen_glim_dflash2_inject_and_draft_tree8 != nullptr || qwen_glim_dflash2_draft_tree8 != nullptr) {
                                                std::int32_t spec_tree18[24]{};
                                                const std::uint32_t blk_arg = pick_bt_df_s(spec_n_commit) | (eff_mv_s << 8u) | sl_flg_s;
                                                if (qwen_glim_dflash2_inject_and_draft_tree8 != nullptr) {
                                                    (void)qwen_glim_dflash2_inject_and_draft_tree8(
                                                        cur_pos, spec_n_commit, tap_f32_buf.data(), 0u, spec_cols,
                                                        spec_bonus, spec_end, blk_arg, eff_pm_s, spec_tree18);
                                                } else {
                                                    if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                        (void)qwen_glim_dflash2_inject_kv_tail_cols(cur_pos, spec_n_commit, tap_f32_buf.data(), spec_cols);
                                                    } else if (qwen_glim_dflash2_inject_kv) {
                                                        (void)qwen_glim_dflash2_inject_kv(cur_pos, spec_n_commit, tap_f32_buf.data(), 0u);
                                                    }
                                                    (void)qwen_glim_dflash2_draft_tree8(spec_bonus, spec_end, blk_arg, eff_pm_s, spec_tree18);
                                                }
                                                pack_stoch_tree18(spec_tree18, spec_dtail);
                                                spec_df_ran = true;
                                            } else if (qwen_glim_dflash2_draft_block != nullptr) {
                                                if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                    (void)qwen_glim_dflash2_inject_kv_tail_cols(cur_pos, spec_n_commit, tap_f32_buf.data(), spec_cols);
                                                } else if (qwen_glim_dflash2_inject_kv) {
                                                    (void)qwen_glim_dflash2_inject_kv(cur_pos, spec_n_commit, tap_f32_buf.data(), 0u);
                                                }
                                                spec_dtail.n_draft = qwen_glim_dflash2_draft_block(
                                                    spec_bonus, spec_end, eff_bt_s | sl_flg_s, eff_pm_s, spec_dtail.draft_ids);
                                                spec_df_ran = true;
                                            }
                                        } else if ((s_acc >= 1u || min_path_mgn >= 0.35f) &&
                                                   (qwen_glim_dflash2_inject_kv_tail_cols != nullptr || qwen_glim_dflash2_inject_kv != nullptr)) {
                                            for (std::uint32_t ci = 0u; ci < spec_n_commit; ++ci) {
                                                std::memcpy(
                                                    tap_f32_buf.data() + std::size_t(ci) * glimmer15_dual::kDualTapFloats,
                                                    tap_f32_stage.data() + std::size_t(spec_cols[ci]) * glimmer15_dual::kDualTapFloats,
                                                    glimmer15_dual::kDualTapFloats * sizeof(float));
                                            }
                                            spec_bonus = -2; // KV-only speculative pre-injection (`spec_path_hit` triggers, `spec_exact_hit` false)
                                            if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                (void)qwen_glim_dflash2_inject_kv_tail_cols(cur_pos, spec_n_commit, tap_f32_buf.data(), spec_cols);
                                            } else {
                                                (void)qwen_glim_dflash2_inject_kv(cur_pos, spec_n_commit, tap_f32_buf.data(), 0u);
                                            }
                                            spec_df_ran = true;
                                        }
                                    }
                                }

                                glimmer15_dual::DualStochCommitAck ack{};
                                bool ack_ok = false;
                                for (;;) {
                                    if (!glimmer15_dual::recv_all_exact(cfd, &ack, sizeof(ack))) {
                                        break;
                                    }
                                    tail_rpc_bytes_rx.fetch_add(sizeof(ack), std::memory_order_relaxed);
                                    if (ack.magic == glimmer15_dual::kDualStochFetchColMagic) {
                                        const std::int32_t req_col = ack.bonus_tok;
                                        if (req_col < 0 || static_cast<std::uint32_t>(req_col) >= n_cols) {
                                            break;
                                        }
                                        const float * col_lg = llama_get_logits_ith(context, req_col);
                                        if (col_lg && glimmer15_dual::is_q4sk_packet(col_lg, tail_n_vocab) &&
                                            qwen_vk_read_last_q4sk_full_logits_col != nullptr) {
                                            float * full_dst = tx_logits_buf.data();
                                            if (qwen_vk_read_last_q4sk_full_logits_col(req_col, full_dst, tail_n_vocab)) {
                                                col_lg = full_dst;
                                            } else {
                                                col_lg = nullptr;
                                            }
                                        }
                                        if (!col_lg) {
                                            break;
                                        }
                                        const std::size_t col_b = std::size_t(tail_n_vocab) * sizeof(float);
                                        if (!glimmer15_dual::send_all_exact(cfd, col_lg, col_b)) {
                                            break;
                                        }
                                        tail_rpc_bytes_tx.fetch_add(col_b, std::memory_order_relaxed);
                                        continue;
                                    }
                                    if (ack.magic == glimmer15_dual::kDualStochAckMagic &&
                                        ack.n_committed_kv > 0u &&
                                        ack.n_committed_kv <= n_cols) {
                                        ack_ok = true;
                                    }
                                    break;
                                }
                                if (!ack_ok) {
                                    if (use_tail_tree) {
                                        (void)llama_memory_seq_rm(tail_mem, 1, -1, -1);
                                        (void)llama_memory_seq_rm(tail_mem, 2, -1, -1);
                                    }
                                    (void)llama_memory_seq_rm(tail_mem, rpc_seq_id, static_cast<llama_pos>(cur_pos), -1);
                                    if (spec_df_ran && qwen_glim_dflash2_trim_kv != nullptr) {
                                        qwen_glim_dflash2_trim_kv(cur_pos);
                                    }
                                    break;
                                }

                                const std::uint32_t n_commit = ack.n_committed_kv;
                                const std::int32_t committed_end = cur_pos + static_cast<std::int32_t>(n_commit);
                                const bool ack_rescued_b = use_tail_tree && (ack.branch == 1u);
                                const bool ack_rescued_c = use_tail_tree && (ack.branch == 2u);
                                std::uint16_t ack_keep_mask16 = ack.committed_col_mask;
                                std::uint32_t st_cols[glimmer15_dual::kDualMaxVerifyCols]{};
                                if (use_tail_tree16) {
                                    if (ack_keep_mask16 == 0u) {
                                        for (std::uint32_t ci = 0u; ci < n_commit; ++ci) {
                                            st_cols[ci] = ci;
                                            ack_keep_mask16 |= static_cast<std::uint16_t>(1u << ci);
                                        }
                                    } else {
                                        std::uint32_t ki = 0u;
                                        for (std::uint32_t c = 0u; c < n_cols && ki < n_commit; ++c) {
                                            if (((ack_keep_mask16 >> c) & 1u) != 0u) {
                                                st_cols[ki++] = c;
                                            }
                                        }
                                    }
                                    tt16_guard.commit(ack_keep_mask16);
                                } else if (!ack_rescued_b && !ack_rescued_c) {
                                    for (std::uint32_t ci = 0u; ci < n_commit; ++ci) {
                                        st_cols[ci] = ci;
                                        ack_keep_mask16 |= static_cast<std::uint16_t>(1u << ci);
                                    }
                                    if (n_commit < 1u + m_a_tail) {
                                        (void)llama_memory_seq_rm(tail_mem, rpc_seq_id, static_cast<llama_pos>(committed_end), -1);
                                    }
                                } else if (ack_rescued_b) {
                                    for (std::uint32_t ci = 0u; ci < n_commit; ++ci) {
                                        st_cols[ci] = (ci <= tree_sb_in) ? ci : (1u + m_a_tail + (ci - (1u + tree_sb_in)));
                                    }
                                    if (n_commit <= 1u + tree_sb_in) {
                                        (void)llama_memory_seq_rm(tail_mem, 0, static_cast<llama_pos>(committed_end), -1);
                                    } else {
                                        const std::uint32_t keep_b = n_commit - (1u + tree_sb_in);
                                        const llama_pos fork_pos = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(1u + tree_sb_in);
                                        (void)llama_memory_seq_rm(tail_mem, 0, fork_pos, -1);
                                        llama_memory_seq_cp(tail_mem, 1, 0, fork_pos, fork_pos + static_cast<llama_pos>(keep_b));
                                    }
                                } else {
                                    for (std::uint32_t ci = 0u; ci < n_commit; ++ci) {
                                        st_cols[ci] = (ci <= tree_sc_in) ? ci : (1u + m_a_tail + tree_nb_in);
                                    }
                                    if (n_commit <= 1u + tree_sc_in) {
                                        (void)llama_memory_seq_rm(tail_mem, 0, static_cast<llama_pos>(committed_end), -1);
                                    } else {
                                        const llama_pos fork_c_pos = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(1u + tree_sc_in);
                                        (void)llama_memory_seq_rm(tail_mem, 0, fork_c_pos, -1);
                                        llama_memory_seq_cp(tail_mem, 2, 0, fork_c_pos, fork_c_pos + 1);
                                    }
                                }
                                if (use_tail_tree) {
                                    (void)llama_memory_seq_rm(tail_mem, 1, -1, -1);
                                    (void)llama_memory_seq_rm(tail_mem, 2, -1, -1);
                                }
                                if (tail_dec_q_ptr != nullptr) {
                                    (void)glimmer15::glimmer15_tiered_kv_1m().retrieve_and_swap_topk(
                                        context, committed_end, tail_dec_q_ptr, tail_dec_q_l, tail_dec_q_t, 4u, 1.25f, true);
                                    tail_dec_q_ptr = nullptr;
                                }

                                const std::uint32_t n_obs = std::min<std::uint32_t>(ack.n_obs_toks, 16u);
                                if (run_df && n_obs > 0u) {
                                    if (qwen_glim_dflash2_observe_and_count_hits) {
                                        std::int32_t content_obs[16]{};
                                        std::uint32_t n_content = 0u;
                                        for (std::uint32_t oi = 0u; oi < n_obs; ++oi) {
                                            if (ack.obs_toks[oi] >= 0 && ack.obs_toks[oi] < 200000) {
                                                content_obs[n_content++] = ack.obs_toks[oi];
                                            }
                                        }
                                        if (n_content > 0u) {
                                            const std::uint32_t hits = qwen_glim_dflash2_observe_and_count_hits(content_obs, n_content);
                                            for (std::uint32_t gi = 0u; gi < n_content; ++gi) {
                                                const float h = (gi < hits) ? 1.0f : 0.0f;
                                                tail_sl_cov_ema = 0.975f * tail_sl_cov_ema + 0.025f * h;
                                            }
                                        }
                                    }
                                    if (qwen_glim_dflash2_observe_tokens) {
                                        qwen_glim_dflash2_observe_tokens(ack.obs_toks, n_obs);
                                    }
                                }

                                std::size_t extra_tx = 0u;
                                if (run_df) {
                                    ++tail_req_df_steps;
                                    const std::uint8_t actual_branch = use_tail_tree16
                                        ? ((ack.branch != 0u) ? 1u : 0u)
                                        : (ack_rescued_b ? 1u : (ack_rescued_c ? 2u : 0u));
                                    const std::uint32_t in_pf_hdr_s  = static_cast<std::uint32_t>((meta.pf_meta[0] != 0) ? meta.pf_meta[0] : meta.draft_ids[14]);
                                    const std::int32_t  in_pf_tok0_s = (meta.pf_meta[0] != 0) ? meta.pf_meta[1] : meta.draft_ids[15];
                                    const std::int32_t  in_pf_b2_s   = (meta.pf_meta[0] != 0) ? meta.pf_meta[2] : meta.draft_ids[13];
                                    const bool in_pf_act_s           = ((in_pf_hdr_s & glimmer15_dual::kDualPfMagicMask) == glimmer15_dual::kDualPfMagicTag);
                                    const bool in_pf_2x2_s           = ((in_pf_hdr_s & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u);
                                    const std::uint32_t in_pf_acc_s  = in_pf_hdr_s & 0x0Fu;
                                    const std::uint32_t in_pf_cols_s = (in_pf_hdr_s >> 4u) & 0x7u;
                                    const bool head_pf_just_hit_s    =
                                        in_pf_act_s && (actual_branch == 0u) &&
                                        (n_commit == 1u + in_pf_acc_s) &&
                                        ((ack.bonus_tok == in_pf_tok0_s) ||
                                         (in_pf_2x2_s && in_pf_b2_s >= 0 && ack.bonus_tok == in_pf_b2_s));
                                    const std::uint32_t hit_next_ma_s = in_pf_2x2_s
                                        ? 1u
                                        : ((in_pf_cols_s >= 2u) ? (in_pf_cols_s - 1u) : 3u);
                                    const std::uint32_t hit_chain_flg_s = (!meta_disable_head_pf && head_pf_just_hit_s) ? (1u << 24u) : 0u;
                                    const std::uint32_t hit_chain_bt_s  = (!meta_disable_head_pf && head_pf_just_hit_s)
                                        ? std::max<std::uint32_t>(eff_bt_s, (hit_next_ma_s >= 2u && use_sl_s) ? 8u : 6u)
                                        : eff_bt_s;
                                    auto pack_la_tree18_into_stoch_dtail = [&](const std::int32_t * t18, std::int32_t anchor, glimmer15_dual::DualDraftBlockTail & dst_dt) noexcept -> bool {
                                        const std::uint32_t r_na = (t18[0] > 0) ? std::min<std::uint32_t>({ 7u, static_cast<std::uint32_t>(t18[0]), eff_mv_s }) : 0u;
                                        std::uint32_t v_na = 0u;
                                        while (v_na < r_na && t18[1u + v_na] >= 0 &&
                                               (!tail_vocab || !llama_vocab_is_eog(tail_vocab, t18[1u + v_na]))) {
                                            ++v_na;
                                        }
                                        if (v_na == 0u) return false;
                                        if (no_side_flg_s == 0u && qwen_kv_arm_tree16 != nullptr) {
                                            glimmer15_dual::DualTree16Spec t16{};
                                            t16.clear();
                                            for (std::uint32_t j = 0u; j < v_na; ++j) {
                                                t16.draft_ids[j]       = t18[1u + j];
                                                t16.parent_col[1u + j] = static_cast<std::uint8_t>(j);
                                            }
                                            std::uint32_t nd = v_na;
                                            if (nd < eff_mv_s && t18[9] > 0 && t18[8] >= 0 && static_cast<std::uint32_t>(t18[8]) < v_na) {
                                                const std::uint32_t sb = static_cast<std::uint32_t>(t18[8]);
                                                const std::uint32_t lim_nb = std::min<std::uint32_t>({ 2u, static_cast<std::uint32_t>(t18[9]), eff_mv_s - nd });
                                                std::uint32_t b0_col = 0u;
                                                for (std::uint32_t jb = 0u; jb < lim_nb; ++jb) {
                                                    const std::int32_t bt = t18[10u + jb];
                                                    if (bt < 0 || (tail_vocab && llama_vocab_is_eog(tail_vocab, bt))) break;
                                                    t16.draft_ids[nd] = bt;
                                                    t16.parent_col[1u + nd] = static_cast<std::uint8_t>((jb == 0u) ? sb : b0_col);
                                                    if (jb == 0u) b0_col = 1u + nd;
                                                    ++nd;
                                                }
                                            }
                                            if (nd < eff_mv_s && t18[15] > 0 && t18[14] >= 0 && static_cast<std::uint32_t>(t18[14]) < v_na &&
                                                t18[16] >= 0 && (!tail_vocab || !llama_vocab_is_eog(tail_vocab, t18[16]))) {
                                                t16.draft_ids[nd]       = t18[16];
                                                t16.parent_col[1u + nd] = static_cast<std::uint8_t>(t18[14]);
                                                ++nd;
                                            }
                                            t16.n_draft = nd;
                                            if (t16.recompute_topology()) {
                                                t16.pack_into_dtail(anchor, false, dst_dt);
                                                return true;
                                            }
                                        }
                                        pack_stoch_tree18(t18, dst_dt);
                                        return (dst_dt.n_draft & 0xFFu) > 0u;
                                    };
                                    auto send_stoch_dtail_and_idle_pf = [&](glimmer15_dual::DualDraftBlockTail & dt_out, bool need_deferred_inject = false) -> bool {
                                        glimmer15_dual::DualTree16Spec tmp_s16{};
                                        const std::uint32_t s_na = ((dt_out.n_draft & glimmer15_dual::kDualTree16WireBit) != 0u)
                                            ? (tmp_s16.unpack_from_dtail(dt_out) ? tmp_s16.n_a : 0u)
                                            : (dt_out.n_draft & 0xFFu);
                                        const bool do_stream_pf =
                                            !rpc_dual_slot &&
                                            !meta_disable_head_pf &&
                                            !head_pf_just_hit_s &&
                                            (dt_out.anchor_tok >= 0) &&
                                            (s_na >= 1u) &&
                                            (need_deferred_inject
                                                ? (qwen_glim_dflash2_inject_and_run_idle_head_prefetch != nullptr)
                                                : (qwen_glim_dflash2_run_idle_head_prefetch != nullptr));
                                        if (do_stream_pf) {
                                            if ((dt_out.n_draft & glimmer15_dual::kDualTree16WireBit) != 0u) {
                                                dt_out.n_draft |= glimmer15_dual::kDualTree16StreamPfBit;
                                            } else {
                                                dt_out.draft_ids[8] = static_cast<std::int32_t>(glimmer15_dual::kDualPfStreamingTag);
                                            }
                                        }
                                        if (!glimmer15_dual::send_all_exact(cfd, &dt_out, sizeof(dt_out))) return false;
                                        extra_tx += sizeof(dt_out);
                                        if (do_stream_pf) {
                                            glimmer15_dual::DualPrefetchHintPayload pf_pkt{};
                                            if (need_deferred_inject) {
                                                qwen_glim_dflash2_inject_and_run_idle_head_prefetch(
                                                    cur_pos, n_commit, tap_f32_buf.data(), st_cols,
                                                    dt_out.anchor_tok, committed_end,
                                                    dt_out.n_draft, dt_out.draft_ids,
                                                    sl_flg_s | glimmer15_dual::kDualWireBtForceShortlist, eff_pm_s, pf_pkt.words);
                                            } else {
                                                qwen_glim_dflash2_run_idle_head_prefetch(
                                                    dt_out.anchor_tok,
                                                    committed_end,
                                                    dt_out.n_draft,
                                                    dt_out.draft_ids,
                                                    sl_flg_s,
                                                    eff_pm_s,
                                                    pf_pkt.words);
                                            }
                                            if (!glimmer15_dual::send_all_exact(cfd, &pf_pkt, sizeof(pf_pkt))) return false;
                                            extra_tx += sizeof(pf_pkt);
                                            if (pf_pkt.words[0] == 0 && qwen_glim_dflash2_run_idle_pass_c != nullptr) {
                                                qwen_glim_dflash2_run_idle_pass_c(
                                                    dt_out.anchor_tok, committed_end,
                                                    dt_out.n_draft, dt_out.draft_ids,
                                                    sl_flg_s, eff_pm_s);
                                            }
                                        } else if (need_deferred_inject) {
                                            if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                (void)qwen_glim_dflash2_inject_kv_tail_cols(cur_pos, n_commit, tap_f32_buf.data(), st_cols);
                                            } else if (qwen_glim_dflash2_inject_kv) {
                                                (void)qwen_glim_dflash2_inject_kv(cur_pos, n_commit, tap_f32_buf.data(), 0u);
                                            }
                                        }
                                        return true;
                                    };
                                    const bool spec_path_hit  = spec_df_ran && (n_commit == spec_n_commit) &&
                                        (use_tail_tree16 ? (ack_keep_mask16 == spec_keep_mask16) : (actual_branch == spec_branch));
                                    const bool spec_exact_hit = spec_path_hit && (ack.bonus_tok == spec_bonus);

                                    if (spec_exact_hit) {
                                        if (ack.want_next_df != 0u) {
                                            if (!send_stoch_dtail_and_idle_pf(spec_dtail)) break;
                                        }
                                    } else if (spec_path_hit) {
                                        // Committed DFlash-2 KV ring `[cur_pos .. committed_end - 1]` is already exact!
                                        // First try 0.01 ms CPU lookup into `Pass-B` / `Pass-C` idle lattice before falling back to GPU DFlash-2!
                                        if (ack.want_next_df != 0u) {
                                            glimmer15_dual::DualDraftBlockTail dtail_s{};
                                            bool la_hit_s = false;
                                            if (!rpc_dual_slot && !head_pf_just_hit_s &&
                                                ack.bonus_tok >= 0 && (!tail_vocab || !llama_vocab_is_eog(tail_vocab, ack.bonus_tok)) &&
                                                qwen_glim_dflash2_try_resolve_idle_lookahead != nullptr) {
                                                std::int32_t la_t18[18]{};
                                                if (qwen_glim_dflash2_try_resolve_idle_lookahead(
                                                        cur_pos,
                                                        static_cast<std::int32_t>(n_commit - 1u),
                                                        actual_branch == 1u,
                                                        actual_branch == 2u,
                                                        meta.draft_ids,
                                                        ack.bonus_tok,
                                                        eff_mv_s,
                                                        eff_pm_s,
                                                        !meta_no_next_tree && can_tail_tree,
                                                        la_t18)) {
                                                    dtail_s.anchor_tok = ack.bonus_tok;
                                                    la_hit_s = pack_la_tree18_into_stoch_dtail(la_t18, ack.bonus_tok, dtail_s);
                                                }
                                            }
                                            if (!la_hit_s && ack.bonus_tok >= 0 && (!tail_vocab || !llama_vocab_is_eog(tail_vocab, ack.bonus_tok))) {
                                                dtail_s.anchor_tok = ack.bonus_tok;
                                                if (no_side_flg_s == 0u && qwen_glim_dflash2_draft_tree16 != nullptr && qwen_kv_arm_tree16 != nullptr) {
                                                    std::int32_t tree32[37]{};
                                                    (void)qwen_glim_dflash2_draft_tree16(
                                                        ack.bonus_tok, committed_end, hit_chain_bt_s | (eff_mv_s << 8u) | sl_flg_s | hit_chain_flg_s, eff_pm_s, tree32);
                                                    if (!sanitize_and_pack_tree32(tree32, ack.bonus_tok, eff_mv_s, dtail_s, hit_chain_flg_s != 0u)) {
                                                        dtail_s.anchor_tok = -1;
                                                        dtail_s.n_draft    = 0u;
                                                    }
                                                } else if (qwen_glim_dflash2_draft_tree8 != nullptr) {
                                                    std::int32_t tree18[24]{};
                                                    (void)qwen_glim_dflash2_draft_tree8(
                                                        ack.bonus_tok, committed_end, hit_chain_bt_s | (eff_mv_s << 8u) | sl_flg_s | hit_chain_flg_s, eff_pm_s, tree18);
                                                    pack_stoch_tree18(tree18, dtail_s);
                                                } else if (qwen_glim_dflash2_draft_block != nullptr) {
                                                    dtail_s.n_draft = qwen_glim_dflash2_draft_block(
                                                        ack.bonus_tok, committed_end, eff_bt_s | sl_flg_s, eff_pm_s, dtail_s.draft_ids);
                                                }
                                            } else if (!la_hit_s) {
                                                dtail_s.anchor_tok = -1;
                                                dtail_s.n_draft    = 0u;
                                            }
                                            if (!send_stoch_dtail_and_idle_pf(dtail_s, false)) break;
                                        }
                                    } else {
                                        if (spec_df_ran && qwen_glim_dflash2_trim_kv != nullptr) {
                                            qwen_glim_dflash2_trim_kv(cur_pos);
                                        }
                                        for (std::uint32_t ci = 0u; ci < n_commit; ++ci) {
                                            const std::uint32_t scol = st_cols[ci];
                                            float * dst_tap_col = tap_f32_buf.data() + std::size_t(ci) * glimmer15_dual::kDualTapFloats;
                                            if (taps_pre_dequantized) {
                                                std::memcpy(
                                                    dst_tap_col,
                                                    tap_f32_stage.data() + std::size_t(scol) * glimmer15_dual::kDualTapFloats,
                                                    glimmer15_dual::kDualTapFloats * sizeof(float));
                                            } else if (dec_taps_q4) {
                                                glimmer15_dual::dequantize_taps_3x6656_q4_0(
                                                    tap_q8_buf.data() + std::size_t(scol) * glimmer15_dual::kDualTapQ4Bytes,
                                                    1u,
                                                    dst_tap_col);
                                            } else {
                                                glimmer15_dual::dequantize_taps_3x6656_q8_0(
                                                    tap_q8_buf.data() + std::size_t(scol) * glimmer15_dual::kDualTapQ8Bytes,
                                                    1u,
                                                    dst_tap_col);
                                            }
                                        }
                                        if (ack.want_next_df != 0u && ack.bonus_tok >= 0 &&
                                            (!tail_vocab || !llama_vocab_is_eog(tail_vocab, ack.bonus_tok))) {
                                            glimmer15_dual::DualDraftBlockTail dtail_s{};
                                            dtail_s.anchor_tok = ack.bonus_tok;
                                            dtail_s.n_draft    = 0u;
                                            bool la_hit_else   = false;
                                            if (!rpc_dual_slot && !head_pf_just_hit_s &&
                                                qwen_glim_dflash2_try_resolve_idle_lookahead != nullptr) {
                                                std::int32_t la_t18[18]{};
                                                if (qwen_glim_dflash2_try_resolve_idle_lookahead(
                                                        cur_pos,
                                                        static_cast<std::int32_t>(n_commit - 1u),
                                                        actual_branch == 1u,
                                                        actual_branch == 2u,
                                                        meta.draft_ids,
                                                        ack.bonus_tok,
                                                        eff_mv_s,
                                                        eff_pm_s,
                                                        !meta_no_next_tree && can_tail_tree,
                                                        la_t18)) {
                                                    la_hit_else = pack_la_tree18_into_stoch_dtail(la_t18, ack.bonus_tok, dtail_s);
                                                }
                                            }
                                            if (la_hit_else) {
                                                if (!send_stoch_dtail_and_idle_pf(dtail_s, /*need_deferred_inject=*/true)) break;
                                            } else {
                                                if (no_side_flg_s == 0u && qwen_glim_dflash2_inject_and_draft_tree16 != nullptr && qwen_kv_arm_tree16 != nullptr) {
                                                    std::int32_t tree32[37]{};
                                                    const std::uint32_t blk_arg16 = hit_chain_bt_s | (eff_mv_s << 8u) | sl_flg_s | hit_chain_flg_s;
                                                    (void)qwen_glim_dflash2_inject_and_draft_tree16(
                                                        cur_pos, n_commit, tap_f32_buf.data(), 0u, st_cols,
                                                        ack.bonus_tok, committed_end, blk_arg16, eff_pm_s, tree32);
                                                    if (!sanitize_and_pack_tree32(tree32, ack.bonus_tok, eff_mv_s, dtail_s, hit_chain_flg_s != 0u)) {
                                                        dtail_s.anchor_tok = -1;
                                                        dtail_s.n_draft    = 0u;
                                                    }
                                                } else if (qwen_glim_dflash2_inject_and_draft_tree8 != nullptr || qwen_glim_dflash2_draft_tree8 != nullptr) {
                                                    std::int32_t tree18[24]{};
                                                    const std::uint32_t blk_arg = hit_chain_bt_s | (eff_mv_s << 8u) | sl_flg_s | hit_chain_flg_s;
                                                    if (qwen_glim_dflash2_inject_and_draft_tree8 != nullptr) {
                                                        (void)qwen_glim_dflash2_inject_and_draft_tree8(
                                                            cur_pos, n_commit, tap_f32_buf.data(), 0u, st_cols,
                                                            ack.bonus_tok, committed_end, blk_arg, eff_pm_s, tree18);
                                                    } else {
                                                        if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                            (void)qwen_glim_dflash2_inject_kv_tail_cols(cur_pos, n_commit, tap_f32_buf.data(), st_cols);
                                                        } else if (qwen_glim_dflash2_inject_kv) {
                                                            (void)qwen_glim_dflash2_inject_kv(cur_pos, n_commit, tap_f32_buf.data(), 0u);
                                                        }
                                                        (void)qwen_glim_dflash2_draft_tree8(ack.bonus_tok, committed_end, blk_arg, eff_pm_s, tree18);
                                                    }
                                                    pack_stoch_tree18(tree18, dtail_s);
                                                } else {
                                                    if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                        (void)qwen_glim_dflash2_inject_kv_tail_cols(cur_pos, n_commit, tap_f32_buf.data(), st_cols);
                                                    } else if (qwen_glim_dflash2_inject_kv) {
                                                        (void)qwen_glim_dflash2_inject_kv(cur_pos, n_commit, tap_f32_buf.data(), 0u);
                                                    }
                                                    if (qwen_glim_dflash2_draft_block) {
                                                        dtail_s.n_draft = qwen_glim_dflash2_draft_block(
                                                            ack.bonus_tok, committed_end, eff_bt_s | sl_flg_s, eff_pm_s, dtail_s.draft_ids);
                                                    }
                                                }
                                                if (!send_stoch_dtail_and_idle_pf(dtail_s, false)) break;
                                            }
                                        } else {
                                            if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                (void)qwen_glim_dflash2_inject_kv_tail_cols(cur_pos, n_commit, tap_f32_buf.data(), st_cols);
                                            } else if (qwen_glim_dflash2_inject_kv) {
                                                (void)qwen_glim_dflash2_inject_kv(cur_pos, n_commit, tap_f32_buf.data(), 0u);
                                            }
                                            if (ack.want_next_df != 0u) {
                                                glimmer15_dual::DualDraftBlockTail empty_dt{};
                                                empty_dt.anchor_tok = -1;
                                                empty_dt.n_draft    = 0u;
                                                if (!glimmer15_dual::send_all_exact(cfd, &empty_dt, sizeof(empty_dt))) break;
                                                extra_tx = sizeof(empty_dt);
                                            }
                                        }
                                    }
                                } else if (ack.want_next_df != 0u) {
                                    glimmer15_dual::DualDraftBlockTail empty_dt{};
                                    empty_dt.anchor_tok = -1;
                                    empty_dt.n_draft    = 0u;
                                    if (!glimmer15_dual::send_all_exact(cfd, &empty_dt, sizeof(empty_dt))) break;
                                    extra_tx = sizeof(empty_dt);
                                }
                                tail_rpc_bytes_tx.fetch_add(sizeof(resp) + out_lg_bytes + extra_tx, std::memory_order_relaxed);
                                continue;
                            }

                            std::int32_t  tail_n_acc = 0;
                            bool          tail_rescued_b = false;
                            bool          tail_rescued_c = false;
                            std::uint16_t tail_keep_mask16 = 1u;
                            std::uint32_t committed_cols[glimmer15_dual::kDualMaxVerifyCols]{};
                            committed_cols[0] = 0u;
                            std::int32_t  bonus_tok = tgt_ids[0];

                            if (!need_full_logits && !dec_compact_sample) {
                                if (use_tail_tree16) {
                                    std::uint32_t cur_c = 0u;
                                    while (true) {
                                        const std::int32_t want = tgt_ids[cur_c];
                                        if (tail_vocab && llama_vocab_is_eog(tail_vocab, want)) {
                                            bonus_tok = want;
                                            break;
                                        }
                                        int match_c = -1;
                                        for (std::uint32_t c = cur_c + 1u; c < n_cols; ++c) {
                                            if (tail_t16.parent_col[c] == cur_c && tail_t16.draft_ids[c - 1u] == want) {
                                                match_c = static_cast<int>(c);
                                                break;
                                            }
                                        }
                                        if (match_c < 0) {
                                            bonus_tok = want;
                                            break;
                                        }
                                        cur_c = static_cast<uint32_t>(match_c);
                                        if (cur_c > tail_t16.n_a) tail_rescued_b = true;
                                        ++tail_n_acc;
                                        committed_cols[static_cast<std::uint32_t>(tail_n_acc)] = cur_c;
                                        tail_keep_mask16 |= static_cast<std::uint16_t>(1u << cur_c);
                                    }
                                } else {
                                    for (std::uint32_t k = 0u; k < m_a_tail; ++k) {
                                        if (tgt_ids[k] == meta.draft_ids[k] &&
                                            (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tgt_ids[k]))) {
                                            committed_cols[1u + static_cast<std::uint32_t>(tail_n_acc)] = 1u + k;
                                            ++tail_n_acc;
                                            bonus_tok = tgt_ids[k + 1u];
                                        } else if (use_tail_tree && k == tree_sb_in &&
                                                   tgt_ids[k] == meta.draft_ids[m_a_tail] &&
                                                   (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tgt_ids[k]))) {
                                            tail_rescued_b = true;
                                            committed_cols[1u + static_cast<std::uint32_t>(tail_n_acc)] = 1u + m_a_tail;
                                            ++tail_n_acc;
                                            bonus_tok = tgt_ids[1u + m_a_tail];
                                            if (tree_nb_in >= 2u && bonus_tok == meta.draft_ids[m_a_tail + 1u] &&
                                                (!tail_vocab || !llama_vocab_is_eog(tail_vocab, bonus_tok))) {
                                                committed_cols[1u + static_cast<std::uint32_t>(tail_n_acc)] = 1u + m_a_tail + 1u;
                                                ++tail_n_acc;
                                                bonus_tok = tgt_ids[1u + m_a_tail + 1u];
                                            }
                                            break;
                                        } else if (use_tail_tree && tree_nc_in >= 1u && k == tree_sc_in &&
                                                   tgt_ids[k] == meta.draft_ids[m_a_tail + tree_nb_in] &&
                                                   (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tgt_ids[k]))) {
                                            tail_rescued_c = true;
                                            committed_cols[1u + static_cast<std::uint32_t>(tail_n_acc)] = 1u + m_a_tail + tree_nb_in;
                                            ++tail_n_acc;
                                            bonus_tok = tgt_ids[1u + m_a_tail + tree_nb_in];
                                            break;
                                        } else {
                                            bonus_tok = tgt_ids[k];
                                            break;
                                        }
                                    }
                                }
                            }

                            if (!need_full_logits && !dec_compact_sample && run_df) {
                                ++tail_req_df_steps;
                                const std::uint32_t n_commit_cov = static_cast<std::uint32_t>(1 + tail_n_acc);
                                std::int32_t commit_gen_ids[glimmer15_dual::kDualMaxVerifyCols]{};
                                std::uint32_t n_valid_gen = 0u;
                                for (std::uint32_t ci = 0u; ci < n_commit_cov; ++ci) {
                                    const std::int32_t tid = tgt_ids[committed_cols[ci]];
                                    if (tid >= 0 && tid < 200000) commit_gen_ids[n_valid_gen++] = tid;
                                }
                                if (n_valid_gen > 0u && qwen_glim_dflash2_observe_and_count_hits != nullptr) {
                                    const std::uint32_t hits = qwen_glim_dflash2_observe_and_count_hits(commit_gen_ids, n_valid_gen);
                                    for (std::uint32_t gi = 0u; gi < n_valid_gen; ++gi) {
                                        const float h = (gi < hits) ? 1.0f : 0.0f;
                                        tail_sl_cov_ema = 0.975f * tail_sl_cov_ema + 0.025f * h;
                                    }
                                }
                                if (qwen_glim_dflash2_observe_tokens != nullptr) {
                                    if (n_runner_obs > 0u) {
                                        qwen_glim_dflash2_observe_tokens(runner_obs_ids, n_runner_obs);
                                    } else {
                                        qwen_glim_dflash2_observe_tokens(tgt_ids, std::min<std::uint32_t>(n_cols, 6u));
                                    }
                                }
                            }

                            tail_rpc_decode_steps.fetch_add(1u, std::memory_order_relaxed);
                            const std::size_t out_lg_bytes = std::size_t(n_cols) * row_floats * sizeof(float);
                            glimmer15_dual::DualDraftBlockTail dtail{};
                            dtail.anchor_tok = -1;
                            dtail.n_draft    = 0u;

                            const bool can_draft_bonus =
                                (!need_full_logits && !dec_compact_sample && run_df && bonus_tok >= 0 &&
                                 (!tail_vocab || !llama_vocab_is_eog(tail_vocab, bonus_tok)));
                            const std::uint32_t eff_bt =
                                (meta_bt >= 2u && meta_bt <= 16u)
                                    ? meta_bt
                                    : glimmer15_dual_cfg.dflash2_block_tokens;
                            const std::uint32_t eff_mv =
                                (meta_mv >= 1u && meta_mv <= 15u)
                                    ? meta_mv
                                    : std::min<std::uint32_t>(11u, std::max<std::uint32_t>(1u, eff_bt - 1u));
                            const float eff_pm = (meta.p_min >= 0.0f && meta.p_min <= 0.95f)
                                ? meta.p_min
                                : glimmer15_dual_cfg.dflash2_p_min;
                            const bool meta_use_sl_lmh = meta_force_sl_lmh
                                ? true
                                : (meta_force_full_lmh ? false : (tail_sl_cov_ema >= 0.800f));
                            const std::uint32_t dec_no_side_flg = (meta_no_next_tree || !can_tail_tree) ? (1u << 15u) : 0u;
                            const std::uint32_t dec_sl_flag     = meta_use_sl_lmh ? (1u << 20u) : 0u;
                            const std::uint32_t dec_cap_a_flag  = meta_enable_idle_la ? (1u << 21u) : 0u;
                            const std::uint32_t in_pf_hdr       = static_cast<std::uint32_t>((meta.pf_meta[0] != 0) ? meta.pf_meta[0] : meta.draft_ids[14]);
                            const std::int32_t  in_pf_tok0      = (meta.pf_meta[0] != 0) ? meta.pf_meta[1] : meta.draft_ids[15];
                            const std::int32_t  in_pf_b2        = (meta.pf_meta[0] != 0) ? meta.pf_meta[2] : meta.draft_ids[13];
                            const bool in_pf_active             = ((in_pf_hdr & glimmer15_dual::kDualPfMagicMask) == glimmer15_dual::kDualPfMagicTag);
                            const bool in_pf_2x2                = ((in_pf_hdr & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u);
                            const std::int32_t in_pf_acc        = static_cast<std::int32_t>(in_pf_hdr & 0x0Fu);
                            const std::uint32_t in_pf_cols      = (in_pf_hdr >> 4u) & 0x7u;
                            const bool head_pf_just_hit         =
                                in_pf_active && !tail_rescued_b && !tail_rescued_c &&
                                (tail_n_acc == in_pf_acc) &&
                                ((bonus_tok == in_pf_tok0) ||
                                 (in_pf_2x2 && in_pf_b2 >= 0 && bonus_tok == in_pf_b2));
                            const std::uint32_t hit_next_ma     = in_pf_2x2
                                ? 1u
                                : ((in_pf_cols >= 2u) ? (in_pf_cols - 1u) : 3u);
                            const std::uint32_t dec_pf_flag     = (!meta_disable_head_pf && head_pf_just_hit) ? (1u << 24u) : 0u;
                            const std::uint32_t eff_bt_df       = (!meta_disable_head_pf && head_pf_just_hit)
                                ? std::max<std::uint32_t>(eff_bt, (hit_next_ma >= 2u && meta_use_sl_lmh) ? 8u : 6u)
                                : eff_bt;

                            auto pack_tree18_into_dtail = [&](const std::int32_t * tree18, std::uint32_t * out_na, std::uint32_t * out_tot, bool has_pf24 = false) noexcept {
                                const std::uint32_t na = (tree18[0] > 0 && tree18[0] <= 7) ? static_cast<std::uint32_t>(tree18[0]) : 0u;
                                uint32_t valid_na = 0u;
                                while (valid_na < na && tree18[1u + valid_na] >= 0 &&
                                       (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[1u + valid_na]))) {
                                    ++valid_na;
                                }
                                const std::uint32_t sb = (tree18[8] >= 0 && static_cast<std::uint32_t>(tree18[8]) < valid_na)
                                    ? static_cast<std::uint32_t>(tree18[8])
                                    : 0u;
                                std::uint32_t nb = 0u;
                                if (!meta_no_next_tree && can_tail_tree &&
                                    valid_na > 0u && valid_na < eff_mv && tree18[9] > 0 &&
                                    tree18[8] >= 0 && static_cast<std::uint32_t>(tree18[8]) < valid_na) {
                                    const std::uint32_t lim_nb = std::min<std::uint32_t>({ 2u, static_cast<std::uint32_t>(tree18[9]), eff_mv - valid_na });
                                    while (nb < lim_nb && tree18[10u + nb] >= 0 &&
                                           (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[10u + nb]))) {
                                        ++nb;
                                    }
                                }
                                std::uint32_t sc = 0u;
                                std::uint32_t nc = 0u;
                                if (!meta_no_next_tree && can_tail_tree &&
                                    nb > 0u && (valid_na + nb) < eff_mv && tree18[15] > 0 && tree18[14] >= 0 &&
                                    static_cast<std::uint32_t>(tree18[14]) < valid_na && tree18[16] >= 0 &&
                                    (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[16]))) {
                                    sc = static_cast<std::uint32_t>(tree18[14]);
                                    nc = 1u;
                                }
                                for (std::uint32_t j = 0u; j < valid_na; ++j) dtail.draft_ids[j] = tree18[1u + j];
                                for (std::uint32_t jb = 0u; jb < nb; ++jb) dtail.draft_ids[valid_na + jb] = tree18[10u + jb];
                                if (nc > 0u) dtail.draft_ids[valid_na + nb] = tree18[16];
                                dtail.n_draft = valid_na | (sb << 8u) | (nb << 16u) | ((sc & 0xFu) << 24u) | ((nc & 0xFu) << 28u);
                                dtail.draft_ids[8] = 0;
                                if (has_pf24 && !meta_disable_head_pf && valid_na > 0u &&
                                    (static_cast<std::uint32_t>(tree18[18]) & glimmer15_dual::kDualPfMagicMask) == glimmer15_dual::kDualPfMagicTag) {
                                    const std::uint32_t pf_hdr  = static_cast<std::uint32_t>(tree18[18]);
                                    const std::uint32_t pf_acc  = (pf_hdr >> 8u) & 0x0Fu;
                                    const std::uint32_t pf_cols = pf_hdr & 0xFFu;
                                    if (pf_acc <= valid_na && pf_cols >= 2u && pf_cols <= 4u) {
                                        std::uint32_t vpc = 0u;
                                        while (vpc < pf_cols && tree18[19u + vpc] >= 0 &&
                                               static_cast<std::uint32_t>(tree18[19u + vpc]) < tail_n_vocab &&
                                               (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree18[19u + vpc]))) {
                                            dtail.draft_ids[9u + vpc] = tree18[19u + vpc];
                                            ++vpc;
                                        }
                                        if (vpc >= 2u) {
                                            const bool is_2x2_out =
                                                ((pf_hdr & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u) &&
                                                (vpc == 4u) &&
                                                (dtail.draft_ids[11] != dtail.draft_ids[9]);
                                            const std::uint32_t out_vpc =
                                                (((pf_hdr & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u) && !is_2x2_out)
                                                    ? std::min<std::uint32_t>(2u, vpc)
                                                    : vpc;
                                            dtail.draft_ids[8] = static_cast<std::int32_t>(
                                                glimmer15_dual::kDualPfMagicTag |
                                                (is_2x2_out ? glimmer15_dual::kDualPfDualRoot2x2Bit : 0u) |
                                                ((pf_acc & 0x0Fu) << 8u) |
                                                (out_vpc & 0xFFu));
                                        }
                                    }
                                }
                                if (out_na)  *out_na  = valid_na;
                                if (out_tot) *out_tot = valid_na + nb + nc;
                            };

                            // Unified Tail Idle-Window Contingency Lattice Lookahead (`Pass-B` + `Pass-C` -> 0.00 ms `dtail_wait`) + `head_pf`:
                            // Attempt 0.01 ms CPU lookup into unmasked Pass-B / Pass-C computed during the PREVIOUS step's Head 28-layer GPU window!
                            bool idle_la_hit = false;
                            bool stream_idle_pf_hit = false;
                            std::uint32_t sent_na  = 0u;
                            std::uint32_t sent_tot = 0u;
                            const bool allow_unified_idle_la =
                                !rpc_dual_slot &&
                                !head_pf_just_hit &&
                                can_draft_bonus &&
                                (!meta_disable_head_pf || meta_enable_idle_la) &&
                                (qwen_glim_dflash2_try_resolve_idle_lookahead != nullptr);
                            if (allow_unified_idle_la) {
                                std::int32_t la_tree18[18]{};
                                const float la_eff_pm = eff_pm;
                                const bool tail_any_resc = use_tail_tree16 ? (tail_keep_mask16 != (tail_t16.spine_mask & tail_keep_mask16)) : tail_rescued_b;
                                if (qwen_glim_dflash2_try_resolve_idle_lookahead(
                                        cur_pos,
                                        tail_n_acc,
                                        tail_any_resc,
                                        tail_rescued_c,
                                        meta.draft_ids,
                                        bonus_tok,
                                        eff_mv,
                                        la_eff_pm,
                                        !meta_no_next_tree && can_tail_tree,
                                        la_tree18)) {
                                    dtail.anchor_tok = bonus_tok;
                                    bool packed_t16_la = false;
                                    if (dec_no_side_flg == 0u && qwen_kv_arm_tree16 != nullptr) {
                                        const std::uint32_t r_na = (la_tree18[0] > 0) ? std::min<std::uint32_t>({ 7u, static_cast<std::uint32_t>(la_tree18[0]), eff_mv }) : 0u;
                                        std::uint32_t v_na = 0u;
                                        while (v_na < r_na && la_tree18[1u + v_na] >= 0 &&
                                               (!tail_vocab || !llama_vocab_is_eog(tail_vocab, la_tree18[1u + v_na]))) {
                                            ++v_na;
                                        }
                                        if (v_na > 0u) {
                                            glimmer15_dual::DualTree16Spec la_t16{};
                                            la_t16.clear();
                                            for (std::uint32_t j = 0u; j < v_na; ++j) {
                                                la_t16.draft_ids[j]       = la_tree18[1u + j];
                                                la_t16.parent_col[1u + j] = static_cast<std::uint8_t>(j);
                                            }
                                            std::uint32_t nd = v_na;
                                            if (!meta_no_next_tree && nd < eff_mv && la_tree18[9] > 0 && la_tree18[8] >= 0 &&
                                                static_cast<std::uint32_t>(la_tree18[8]) < v_na) {
                                                const std::uint32_t sb = static_cast<std::uint32_t>(la_tree18[8]);
                                                const std::uint32_t lim_nb = std::min<std::uint32_t>({ 2u, static_cast<std::uint32_t>(la_tree18[9]), eff_mv - nd });
                                                std::uint32_t b0_col = 0u;
                                                for (std::uint32_t jb = 0u; jb < lim_nb; ++jb) {
                                                    const std::int32_t bt = la_tree18[10u + jb];
                                                    if (bt < 0 || (tail_vocab && llama_vocab_is_eog(tail_vocab, bt))) break;
                                                    la_t16.draft_ids[nd]       = bt;
                                                    la_t16.parent_col[1u + nd] = static_cast<std::uint8_t>((jb == 0u) ? sb : b0_col);
                                                    if (jb == 0u) b0_col = 1u + nd;
                                                    ++nd;
                                                }
                                            }
                                            if (!meta_no_next_tree && nd < eff_mv && la_tree18[15] > 0 && la_tree18[14] >= 0 &&
                                                static_cast<std::uint32_t>(la_tree18[14]) < v_na && la_tree18[16] >= 0 &&
                                                (!tail_vocab || !llama_vocab_is_eog(tail_vocab, la_tree18[16]))) {
                                                la_t16.draft_ids[nd]       = la_tree18[16];
                                                la_t16.parent_col[1u + nd] = static_cast<std::uint8_t>(la_tree18[14]);
                                                ++nd;
                                            }
                                            la_t16.n_draft = nd;
                                            if (la_t16.recompute_topology()) {
                                                stream_idle_pf_hit =
                                                    !meta_disable_head_pf &&
                                                    (qwen_glim_dflash2_inject_and_run_idle_head_prefetch != nullptr);
                                                la_t16.pack_into_dtail(bonus_tok, stream_idle_pf_hit, dtail);
                                                sent_na       = la_t16.n_a;
                                                sent_tot      = la_t16.n_draft;
                                                idle_la_hit   = true;
                                                packed_t16_la = true;
                                            }
                                        }
                                    }
                                    if (!packed_t16_la) {
                                        pack_tree18_into_dtail(la_tree18, &sent_na, &sent_tot);
                                        if (sent_na > 0u) {
                                            idle_la_hit = true;
                                            stream_idle_pf_hit =
                                                !meta_disable_head_pf &&
                                                (qwen_glim_dflash2_inject_and_run_idle_head_prefetch != nullptr);
                                            if (stream_idle_pf_hit) {
                                                dtail.draft_ids[8] = static_cast<std::int32_t>(glimmer15_dual::kDualPfStreamingTag);
                                            }
                                        } else {
                                            dtail.anchor_tok = -1;
                                            dtail.n_draft    = 0u;
                                        }
                                    }
                                }
                            }

                            const std::uint32_t tx_h51_cols =
                                (!need_full_logits && !dec_compact_sample && run_df && dec_want_h51 &&
                                 qwen_glim_dflash2_read_committed_h51_f32 != nullptr)
                                    ? static_cast<std::uint32_t>(1 + tail_n_acc)
                                    : 0u;
                            const std::size_t tx_h51_bytes =
                                std::size_t(tx_h51_cols) * glimmer15_dual::kDualSingleTapQ4Bytes;
                            alignas(32) std::array<std::uint8_t, glimmer15_dual::kDualMaxVerifyCols * glimmer15_dual::kDualSingleTapQ4Bytes> tx_h51_q4{};
                            auto pack_tx_h51_q4 = [&]() noexcept {
                                if (tx_h51_cols == 0u) return;
                                float * h51_stage = tap_f32_stage.data();
                                if (!qwen_glim_dflash2_read_committed_h51_f32(committed_cols, tx_h51_cols, h51_stage)) {
                                    std::memset(tx_h51_q4.data(), 0, tx_h51_bytes);
                                    return;
                                }
                                glimmer15_dual::quantize_q4_0_span_f32(
                                    h51_stage,
                                    tx_h51_cols * glimmer15_dual::kDualEmbdDim,
                                    tx_h51_q4.data());
                            };

                            glimmer15_dual::DualRpcRespHeader resp{};
                            resp.magic         = glimmer15_dual::kDualRespMagic;
                            resp.cmd           = req.cmd;
                            resp.status        = glimmer15_dual::kDualStatusOk;
                            resp.seq_no        = req.seq_no;
                            resp.payload_bytes = static_cast<std::uint32_t>(out_lg_bytes + sizeof(dtail) + tx_h51_bytes);
                            resp.res0          = (need_full_logits || dec_compact_sample)
                                ? -1
                                : (tail_n_acc | (tail_rescued_b ? 0x100 : 0) | (tail_rescued_c ? 0x200 : 0));
                            resp.res1          = idle_la_hit ? 1 : 0;
                            resp.res2          = tx_h51_cols;

                            if (idle_la_hit) {
                                pack_tx_h51_q4();
                                struct iovec iov_hit[4] = {
                                    { &resp, sizeof(resp) },
                                    { tx_logits_buf.data(), out_lg_bytes },
                                    { &dtail, sizeof(dtail) },
                                    { tx_h51_q4.data(), tx_h51_bytes }
                                };
                                if (!glimmer15_dual::send_iov_exact(cfd, iov_hit, (tx_h51_bytes > 0u) ? 4 : 3)) break;
                            } else {
                                // Early Logit Flush: send resp + verified logits BEFORE synchronous DFlash-2!
                                struct iovec iov_lg[2] = {
                                    { &resp, sizeof(resp) },
                                    { tx_logits_buf.data(), out_lg_bytes }
                                };
                                if (!glimmer15_dual::send_iov_exact(cfd, iov_lg, 2)) break;
                            }

                            if (!need_full_logits && !dec_compact_sample) {
                                const std::uint32_t n_commit = static_cast<std::uint32_t>(1 + tail_n_acc);
                                const std::int32_t committed_end = cur_pos + static_cast<std::int32_t>(n_commit);
                                if (use_tail_tree16) {
                                    tt16_guard.commit(tail_keep_mask16);
                                } else if (!tail_rescued_b && !tail_rescued_c) {
                                    if (n_commit < 1u + m_a_tail) {
                                        (void)llama_memory_seq_rm(tail_mem, rpc_seq_id, static_cast<llama_pos>(committed_end), -1);
                                    }
                                } else if (tail_rescued_b) {
                                    const std::uint32_t keep_b = (n_commit > 1u + tree_sb_in) ? (n_commit - (1u + tree_sb_in)) : 1u;
                                    const llama_pos fork_pos = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(1u + tree_sb_in);
                                    (void)llama_memory_seq_rm(tail_mem, 0, fork_pos, -1);
                                    llama_memory_seq_cp(tail_mem, 1, 0, fork_pos, fork_pos + static_cast<llama_pos>(keep_b));
                                } else {
                                    const llama_pos fork_c_pos = static_cast<llama_pos>(cur_pos) + static_cast<llama_pos>(1u + tree_sc_in);
                                    (void)llama_memory_seq_rm(tail_mem, 0, fork_c_pos, -1);
                                    llama_memory_seq_cp(tail_mem, 2, 0, fork_c_pos, fork_c_pos + 1);
                                }
                                if (use_tail_tree) {
                                    (void)llama_memory_seq_rm(tail_mem, 1, -1, -1);
                                    (void)llama_memory_seq_rm(tail_mem, 2, -1, -1);
                                }
                                if (tail_dec_q_ptr != nullptr) {
                                    (void)glimmer15::glimmer15_tiered_kv_1m().retrieve_and_swap_topk(
                                        context, committed_end, tail_dec_q_ptr, tail_dec_q_l, tail_dec_q_t, 4u, 1.25f, true);
                                    tail_dec_q_ptr = nullptr;
                                }

                                if (run_df) {
                                    for (std::uint32_t ci = 0u; ci < n_commit; ++ci) {
                                        const std::uint32_t scol = committed_cols[ci];
                                        float * dst_tap_col = tap_f32_buf.data() + std::size_t(ci) * glimmer15_dual::kDualTapFloats;
                                        if (async_dec_deq_taps) {
                                            std::memcpy(
                                                dst_tap_col,
                                                tap_f32_stage.data() + std::size_t(scol) * glimmer15_dual::kDualTapFloats,
                                                glimmer15_dual::kDualTapFloats * sizeof(float));
                                        } else if (dec_taps_q4) {
                                            glimmer15_dual::dequantize_taps_3x6656_q4_0(
                                                tap_q8_buf.data() + std::size_t(scol) * glimmer15_dual::kDualTapQ4Bytes,
                                                1u,
                                                dst_tap_col);
                                        } else {
                                            glimmer15_dual::dequantize_taps_3x6656_q8_0(
                                                tap_q8_buf.data() + std::size_t(scol) * glimmer15_dual::kDualTapQ8Bytes,
                                                1u,
                                                dst_tap_col);
                                        }
                                    }

                                    if (idle_la_hit) {
                                        // Head is ALREADY running its ~25.5 ms 28-layer GPU pass on [bonus_tok, dtail.draft_ids...] with 0.00 ms dtail_wait!
                                        // Use Tail's 100% idle window right now to fused-inject committed KV taps + stream `pf_pkt` + compute `Pass-C`!
                                        if (stream_idle_pf_hit) {
                                            glimmer15_dual::DualPrefetchHintPayload pf_pkt{};
                                            qwen_glim_dflash2_inject_and_run_idle_head_prefetch(
                                                cur_pos,
                                                n_commit,
                                                tap_f32_buf.data(),
                                                committed_cols,
                                                bonus_tok,
                                                committed_end,
                                                dtail.n_draft,
                                                dtail.draft_ids,
                                                dec_sl_flag,
                                                eff_pm,
                                                pf_pkt.words);
                                            if (!glimmer15_dual::send_all_exact(cfd, &pf_pkt, sizeof(pf_pkt))) break;
                                            tail_rpc_bytes_tx.fetch_add(sizeof(pf_pkt), std::memory_order_relaxed);
                                            if (pf_pkt.words[0] == 0 && qwen_glim_dflash2_run_idle_pass_c != nullptr) {
                                                qwen_glim_dflash2_run_idle_pass_c(
                                                    bonus_tok,
                                                    committed_end,
                                                    dtail.n_draft,
                                                    dtail.draft_ids,
                                                    dec_sl_flag,
                                                    eff_pm);
                                            }
                                        } else if (qwen_glim_dflash2_run_idle_lookahead != nullptr) {
                                            const bool do_pass_b_hit = (sent_na >= 1u && (1u + sent_tot) >= 2u);
                                            qwen_glim_dflash2_run_idle_lookahead(
                                                /*need_inject_and_pass_a=*/true,
                                                cur_pos,
                                                n_commit,
                                                tap_f32_buf.data(),
                                                committed_cols,
                                                bonus_tok,
                                                committed_end,
                                                dtail.n_draft,
                                                dtail.draft_ids,
                                                do_pass_b_hit,
                                                eff_bt | dec_sl_flag,
                                                eff_pm);
                                        }
                                    } else if (can_draft_bonus) {
                                        dtail.anchor_tok = bonus_tok;
                                        if (dec_no_side_flg == 0u && qwen_glim_dflash2_inject_and_draft_tree16 != nullptr && qwen_kv_arm_tree16 != nullptr) {
                                            std::int32_t tree32[37]{};
                                            const std::uint32_t blk_arg16 = eff_bt_df | (eff_mv << 8u) | dec_sl_flag | dec_cap_a_flag | dec_pf_flag;
                                            (void)qwen_glim_dflash2_inject_and_draft_tree16(
                                                cur_pos, n_commit, tap_f32_buf.data(), 0u, committed_cols,
                                                bonus_tok, committed_end, blk_arg16, eff_pm, tree32);
                                            if (tail_vocab && tree32[0] > 0) {
                                                const std::uint32_t raw_nd = std::min<std::uint32_t>(15u, static_cast<std::uint32_t>(tree32[0]));
                                                bool bad_c[16]{};
                                                for (std::uint32_t c = 1u; c <= raw_nd; ++c) {
                                                    const std::int32_t t = tree32[2u + (c - 1u)];
                                                    const std::int32_t p = (c == 1u) ? 0 : tree32[17u + (c - 1u)];
                                                    if (t < 0 || p < 0 || p >= static_cast<std::int32_t>(c) || bad_c[p] || llama_vocab_is_eog(tail_vocab, t)) {
                                                        bad_c[c] = true;
                                                        tree32[2u + (c - 1u)] = -1;
                                                    }
                                                }
                                            }
                                            glimmer15_dual::DualTree16Spec dec_t16{};
                                            if (dec_t16.init_from_tree32(tree32, eff_mv)) {
                                                std::int32_t inline_pf5[5]{};
                                                const std::uint32_t pf_hdr32 = static_cast<std::uint32_t>(tree32[32]);
                                                if (dec_pf_flag != 0u && dec_t16.n_draft <= 8u &&
                                                    (pf_hdr32 & glimmer15_dual::kDualPfMagicMask) == glimmer15_dual::kDualPfMagicTag) {
                                                    const std::uint32_t pf_acc32  = (pf_hdr32 >> 8u) & 0x0Fu;
                                                    const std::uint32_t pf_cols32 = pf_hdr32 & 0xFFu;
                                                    if (pf_acc32 <= dec_t16.n_a && pf_cols32 >= 2u && pf_cols32 <= 4u) {
                                                        std::uint32_t vpc = 0u;
                                                        while (vpc < pf_cols32 && tree32[33u + vpc] >= 0 &&
                                                               static_cast<std::uint32_t>(tree32[33u + vpc]) < tail_n_vocab &&
                                                               (!tail_vocab || !llama_vocab_is_eog(tail_vocab, tree32[33u + vpc]))) {
                                                            inline_pf5[1u + vpc] = tree32[33u + vpc];
                                                            ++vpc;
                                                        }
                                                        if (vpc >= 2u) {
                                                            const bool is_2x2_out =
                                                                ((pf_hdr32 & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u) &&
                                                                (vpc == 4u) &&
                                                                (inline_pf5[3] != inline_pf5[1]);
                                                            const std::uint32_t out_vpc =
                                                                (((pf_hdr32 & glimmer15_dual::kDualPfDualRoot2x2Bit) != 0u) && !is_2x2_out)
                                                                    ? std::min<std::uint32_t>(2u, vpc)
                                                                    : vpc;
                                                            inline_pf5[0] = static_cast<std::int32_t>(
                                                                glimmer15_dual::kDualPfMagicTag |
                                                                (is_2x2_out ? glimmer15_dual::kDualPfDualRoot2x2Bit : 0u) |
                                                                ((pf_acc32 & 0x0Fu) << 8u) |
                                                                (out_vpc & 0xFFu));
                                                        }
                                                    }
                                                }
                                                dec_t16.pack_into_dtail(bonus_tok, false, dtail, (inline_pf5[0] != 0) ? inline_pf5 : nullptr);
                                                sent_na  = dec_t16.n_a;
                                                sent_tot = dec_t16.n_draft;
                                            } else {
                                                dtail.anchor_tok = -1;
                                                dtail.n_draft    = 0u;
                                            }
                                        } else if (qwen_glim_dflash2_inject_and_draft_tree8 != nullptr || qwen_glim_dflash2_draft_tree8 != nullptr) {
                                            std::int32_t tree18[24]{};
                                            const std::uint32_t blk_arg = eff_bt_df | (eff_mv << 8u) | dec_no_side_flg | dec_sl_flag | dec_cap_a_flag | dec_pf_flag;
                                            if (qwen_glim_dflash2_inject_and_draft_tree8 != nullptr) {
                                                (void)qwen_glim_dflash2_inject_and_draft_tree8(
                                                    cur_pos, n_commit, tap_f32_buf.data(), 0u, committed_cols,
                                                    bonus_tok, committed_end, blk_arg, eff_pm, tree18);
                                            } else {
                                                if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                    (void)qwen_glim_dflash2_inject_kv_tail_cols(
                                                        cur_pos, n_commit, tap_f32_buf.data(), committed_cols);
                                                } else if (qwen_glim_dflash2_inject_kv) {
                                                    (void)qwen_glim_dflash2_inject_kv(
                                                        cur_pos, n_commit, tap_f32_buf.data(), 0u);
                                                }
                                                (void)qwen_glim_dflash2_draft_tree8(
                                                    bonus_tok, committed_end, blk_arg, eff_pm, tree18);
                                            }
                                            pack_tree18_into_dtail(tree18, &sent_na, &sent_tot, /*has_pf24=*/true);
                                        } else {
                                            if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                                (void)qwen_glim_dflash2_inject_kv_tail_cols(
                                                    cur_pos, n_commit, tap_f32_buf.data(), committed_cols);
                                            } else if (qwen_glim_dflash2_inject_kv) {
                                                (void)qwen_glim_dflash2_inject_kv(
                                                    cur_pos, n_commit, tap_f32_buf.data(), 0u);
                                            }
                                            if (qwen_glim_dflash2_draft_block) {
                                                dtail.n_draft = qwen_glim_dflash2_draft_block(
                                                    bonus_tok, committed_end, eff_bt | dec_sl_flag | dec_cap_a_flag, eff_pm, dtail.draft_ids);
                                                sent_na  = dtail.n_draft & 0xFFu;
                                                sent_tot = sent_na;
                                            }
                                        }
                                    } else {
                                        if (qwen_glim_dflash2_inject_kv_tail_cols) {
                                            (void)qwen_glim_dflash2_inject_kv_tail_cols(
                                                cur_pos, n_commit, tap_f32_buf.data(), committed_cols);
                                        } else if (qwen_glim_dflash2_inject_kv) {
                                            (void)qwen_glim_dflash2_inject_kv(
                                                cur_pos, n_commit, tap_f32_buf.data(), 0u);
                                        }
                                    }
                                }
                            } else if (use_tail_tree) {
                                (void)llama_memory_seq_rm(tail_mem, 1, -1, -1);
                                (void)llama_memory_seq_rm(tail_mem, 2, -1, -1);
                            }

                            std::size_t idle_pf_tx_bytes = 0u;
                            if (!idle_la_hit) {
                                const bool stream_idle_pf =
                                    !rpc_dual_slot &&
                                    !meta_disable_head_pf &&
                                    !head_pf_just_hit &&
                                    can_draft_bonus &&
                                    (sent_na >= 1u) &&
                                    (qwen_glim_dflash2_run_idle_head_prefetch != nullptr);
                                if (stream_idle_pf) {
                                    if ((dtail.n_draft & glimmer15_dual::kDualTree16WireBit) != 0u) {
                                        dtail.n_draft |= glimmer15_dual::kDualTree16StreamPfBit;
                                    } else {
                                        dtail.draft_ids[8] = static_cast<std::int32_t>(glimmer15_dual::kDualPfStreamingTag);
                                    }
                                }
                                pack_tx_h51_q4();
                                struct iovec iov_dt[2] = {
                                    { &dtail, sizeof(dtail) },
                                    { tx_h51_q4.data(), tx_h51_bytes }
                                };
                                if (!glimmer15_dual::send_iov_exact(cfd, iov_dt, (tx_h51_bytes > 0u) ? 2 : 1)) break;
                                if (stream_idle_pf) {
                                    glimmer15_dual::DualPrefetchHintPayload pf_pkt{};
                                    const std::int32_t committed_end_pf = cur_pos + 1 + tail_n_acc;
                                    qwen_glim_dflash2_run_idle_head_prefetch(
                                        bonus_tok,
                                        committed_end_pf,
                                        dtail.n_draft,
                                        dtail.draft_ids,
                                        dec_sl_flag,
                                        eff_pm,
                                        pf_pkt.words);
                                    if (!glimmer15_dual::send_all_exact(cfd, &pf_pkt, sizeof(pf_pkt))) break;
                                    idle_pf_tx_bytes = sizeof(pf_pkt);
                                    if (pf_pkt.words[0] == 0 && qwen_glim_dflash2_run_idle_pass_c != nullptr) {
                                        qwen_glim_dflash2_run_idle_pass_c(
                                            bonus_tok,
                                            committed_end_pf,
                                            dtail.n_draft,
                                            dtail.draft_ids,
                                            dec_sl_flag,
                                            eff_pm);
                                    }
                                } else if (!rpc_dual_slot && meta_enable_idle_la && can_draft_bonus &&
                                    sent_na >= 1u && (1u + sent_tot) >= 2u &&
                                    qwen_glim_dflash2_run_idle_lookahead != nullptr) {
                                    const std::int32_t committed_end = cur_pos + 1 + tail_n_acc;
                                    qwen_glim_dflash2_run_idle_lookahead(
                                        /*need_inject_and_pass_a=*/false,
                                        0, 0u, nullptr, nullptr,
                                        bonus_tok,
                                        committed_end,
                                        dtail.n_draft,
                                        dtail.draft_ids,
                                        /*allow_pass_b=*/true,
                                        eff_bt | dec_sl_flag,
                                        eff_pm);
                                }
                            }
                            tail_rpc_bytes_tx.fetch_add(sizeof(resp) + out_lg_bytes + sizeof(dtail) + tx_h51_bytes + idle_pf_tx_bytes, std::memory_order_relaxed);
                            continue;
                        }

                        break;
                    } catch (...) {
                        conn_pf_cleanup.abort_and_wait();
                        drv_epoch.retain();
                        glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
                        throw;
                    }
                }
                conn_pf_cleanup.abort_and_wait();
                if (drv_epoch.active) {
                    try {
                        qwen_app_complete_predictive_expert();
                        drv_epoch.complete();
                    } catch (...) {
                        drv_epoch.retain();
                    }
                }
                publish_runtime_status();
                glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
            }
            return 0;
        }
#endif

        qwen_api::serve_openai_api(
            api_bind, api_port, api_model_id, chat_template_str, n_ctx_live,
            execute_api_job, on_api_ready, qwen_native_stage, status_extra,
            [] { return qwen_native_faulted(); }, nullptr, on_server_idle,
            qwen_default_reasoning_effort, execute_api_job_pair, execute_api_job_pair_continuous);
        return 0;
    } catch (const std::exception & e) {
        try {
#if defined(GLIMMER15_NATIVE_TITLE)
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/glimmer15-runtime") : qwen_runtime_dir;
#elif defined(QWEN4_NATIVE_TITLE)
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen4-runtime") : qwen_runtime_dir;
#else
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen-runtime") : qwen_runtime_dir;
#endif
            write_fresh_report(err_dir + "/openai-api-error.json",
                {{"error", e.what()}, {"pid", qwen_api::current_process_id()}, {"faulted", qwen_native_faulted()}});
        } catch (...) {}
        qwen_native_stage(e.what());
        for (;;) (void)usleep(1000000);
    } catch (...) {
        try {
#if defined(GLIMMER15_NATIVE_TITLE)
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/glimmer15-runtime") : qwen_runtime_dir;
#elif defined(QWEN4_NATIVE_TITLE)
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen4-runtime") : qwen_runtime_dir;
#else
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen-runtime") : qwen_runtime_dir;
#endif
            write_fresh_report(err_dir + "/openai-api-error.json",
                {{"error", "unknown exception"}, {"pid", qwen_api::current_process_id()}, {"faulted", qwen_native_faulted()}});
        } catch (...) {}
        for (;;) (void)usleep(1000000);
    }
}

#if defined(__ELF__) && defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
#include <cstdarg>
extern "C" [[noreturn]] void qwen_native_halt(const char * operation);

extern "C" [[noreturn]] void __wrap_ps5___assert(
    const char * func, const char * file, int line, const char * expr)
{
    char buf[640];
    std::snprintf(buf, sizeof(buf), "ps5_assert_abort %s:%d (%s): %s",
                  file ? file : "?", line, func ? func : "?", expr ? expr : "?");
    qwen_native_stage(buf);
    glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
    qwen_native_halt("backend_abort");
}

extern "C" void * __wrap__vk_device_set_lost(
    void * dev, const char * file, int line, const char * msg, ...)
{
    char msg_buf[384];
    msg_buf[0] = '\0';
    if (msg) {
        va_list ap;
        va_start(ap, msg);
        std::vsnprintf(msg_buf, sizeof(msg_buf), msg, ap);
        va_end(ap);
    }
    char buf[640];
    std::snprintf(buf, sizeof(buf), "vk_device_lost_abort %s:%d: %s",
                  file ? file : "?", line, msg_buf);
    qwen_native_stage(buf);
    glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
    (void)dev;
    qwen_native_halt("backend_abort");
}

extern "C" void * __wrap__vk_queue_set_lost(
    void * queue, const char * file, int line, const char * msg, ...)
{
    char msg_buf[384];
    msg_buf[0] = '\0';
    if (msg) {
        va_list ap;
        va_start(ap, msg);
        std::vsnprintf(msg_buf, sizeof(msg_buf), msg, ap);
        va_end(ap);
    }
    char buf[640];
    std::snprintf(buf, sizeof(buf), "vk_queue_lost_abort %s:%d: %s",
                  file ? file : "?", line, msg_buf);
    qwen_native_stage(buf);
    glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
    (void)queue;
    qwen_native_halt("backend_abort");
}

extern "C" [[noreturn]] void __wrap_abort_message(const char * fmt, ...) {
    char msg_buf[480];
    msg_buf[0] = '\0';
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, ap);
        va_end(ap);
    }
    char buf[640];
    std::snprintf(buf, sizeof(buf), "cxx_abort_message %s", msg_buf);
    qwen_native_stage(buf);
    glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
    qwen_native_halt("backend_abort");
}

extern "C" [[noreturn]] void __wrap__ZNSt3__122__libcpp_verbose_abortEPKcz(const char * fmt, ...) {
    char msg_buf[480];
    msg_buf[0] = '\0';
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, ap);
        va_end(ap);
    }
    char buf[640];
    std::snprintf(buf, sizeof(buf), "libcpp_verbose_abort %s", msg_buf);
    qwen_native_stage(buf);
    glimmer15_dual::close_active_tail_rpc_cfd_on_fault();
    qwen_native_halt("backend_abort");
}
#endif
