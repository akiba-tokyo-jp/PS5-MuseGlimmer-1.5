// SPDX-License-Identifier: MIT
// Pre-decoded GPU L0/GL2-cached IQ2_XS (4 KiB), IQ2_S (8 KiB), and IQ3_XXS (1 KiB) LUT helpers.
// Eliminates embedded OpConstantComposite tables (~8-11 KiB SPIR-V) and per-WG decode_iq2_code16() ALU loops:
// - Decode 256-thread Wave64 kernels perform a single coalesced 128-bit (uvec4) burst load into 32-bank LDS.
// - Prefill 128-thread 2D SOA4 GEMM kernels read directly from L0/GL2 LutBuf with zero LDS LUT footprint.
#if defined(PS5_GLIM_DECODE_LDS_LUT)
#if defined(GLIM_IQ2_XS)
shared uvec2 ps5_iq2_grid[512];
void load_ps5_iq2_lds_256(const uint tid, const uvec4 q0) {
    ps5_iq2_grid[2u * tid + 0u] = q0.xy;
    ps5_iq2_grid[2u * tid + 1u] = q0.zw;
    barrier();
}
#elif defined(GLIM_IQ2_S)
shared uvec2 ps5_iq2_grid[1024];
void load_ps5_iq2s_lds_256(const uint tid, const uvec4 q0, const uvec4 q1) {
    ps5_iq2_grid[2u * tid + 0u]   = q0.xy;
    ps5_iq2_grid[2u * tid + 1u]   = q0.zw;
    ps5_iq2_grid[512u + 2u * tid] = q1.xy;
    ps5_iq2_grid[513u + 2u * tid] = q1.zw;
    barrier();
}
#elif defined(GLIM_IQ3_XXS)
shared uint ps5_iq3_grid[256];
void load_ps5_iq3_lds_64(const uint tid, const uvec4 q0) {
    if (tid < 64u) {
        ps5_iq3_grid[4u * tid + 0u] = q0.x;
        ps5_iq3_grid[4u * tid + 1u] = q0.y;
        ps5_iq3_grid[4u * tid + 2u] = q0.z;
        ps5_iq3_grid[4u * tid + 3u] = q0.w;
    }
    barrier();
}
#endif
#endif
