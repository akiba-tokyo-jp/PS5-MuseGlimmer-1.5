# SPDX-License-Identifier: MIT
"""Phase 3 host tests: C++20 ATEM protocol renderer/parser/GBNF grammar, ImmutableRowCache (7072B/13312B), and MGPXSSD1 prefix header."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _find_llama_src() -> Path | None:
    cfg = ROOT / ".local/host-paths.private.json"
    if cfg.is_file():
        d = json.loads(cfg.read_text(encoding="utf-8"))
        cand = Path(d.get("llama_src", ""))
        if cand.is_dir():
            return cand.resolve()
    return None


class Glimmer15Phase3AtemAndCacheTest(unittest.TestCase):
    def test_cpp20_atem_renderer_parser_gbnf_and_immutable_row_cache_7072_13312(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        ls = _find_llama_src()
        if not cxx or ls is None:
            self.skipTest("Host C++20 compiler or llama_src (for nlohmann/json) not available")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "phase3_test.cpp"
            exe = Path(td) / "phase3_test"
            src.write_text(
                r'''
                #define GLIMMER15_NATIVE_TITLE 1
                #include "glimmer15/glimmer15_atem_protocol.h"
                #include "app/immutable_row_cache.h"
                #include <cassert>
                #include <cstring>
                #include <iostream>
                #include <vector>

                int main() {
                    using Json = nlohmann::json;
                    using namespace glimmer15;

                    // 1. ATEM prompt rendering with system + tools + user + assistant tool_call + tool result
                    Json tools = Json::array({
                        {
                            {"type", "function"},
                            {"function", {
                                {"name", "get_ps5_telemetry"},
                                {"description", "Read PS5 GDDR6 Direct RAM and temperature telemetry"},
                                {"parameters", {
                                    {"type", "object"},
                                    {"properties", {{"unit", {{"type", "string"}}}}},
                                    {"required", Json::array({"unit"})}
                                }}
                            }}
                        }
                    });

                    Json messages = Json::array({
                        {{"role", "system"}, {"content", "You are a helpful PS5 agent."}},
                        {{"role", "user"}, {"content", "Check PS5 telemetry in celsius."}},
                        {
                            {"role", "assistant"},
                            {"reasoning_content", "Need to call get_ps5_telemetry with unit=celsius."},
                            {"content", nullptr},
                            {"tool_calls", Json::array({
                                {
                                    {"id", "call_1"},
                                    {"type", "function"},
                                    {"function", {{"name", "get_ps5_telemetry"}, {"arguments", "{\"unit\":\"celsius\"}"}}}
                                }
                            })}
                        },
                        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"name", "get_ps5_telemetry"}, {"content", "{\"temp_c\":51}"}},
                        {{"role", "user"}, {"content", "Summarize it."}}
                    });

                    const std::string rendered = render_atem_chat_prompt(messages, tools, "high", "");
                    assert(rendered.find("<|start|>system<|message|>") != std::string::npos);
                    assert(rendered.find("// Function schemas") != std::string::npos);
                    assert(rendered.find("get_ps5_telemetry") != std::string::npos);
                    assert(rendered.find("<|start|>assistant to=self<|message|>Need to call get_ps5_telemetry") != std::string::npos);
                    assert(rendered.find("<atem:function_calls>") != std::string::npos);
                    assert(rendered.find("<|start|>tool get_ps5_telemetry<|message|>") != std::string::npos);
                    assert(rendered.rfind("<|start|>assistant") == rendered.size() - std::strlen("<|start|>assistant"));

                    // 2. ATEM output parsing: reasoning (to=self) + tool_calls (<atem:function_calls>)
                    const std::string raw_tool_out =
                        " to=self<|message|>I should invoke get_ps5_telemetry first.<|eom|>"
                        "<|start|>assistant to=get_ps5_telemetry<|message|><atem:function_calls>\n"
                        "<atem:invoke name=\"get_ps5_telemetry\">\n"
                        "<atem:parameter name=\"unit\">celsius</atem:parameter>\n"
                        "</atem:invoke>\n"
                        "</atem:function_calls>";
                    const auto parsed_tc = parse_atem_assistant_output(raw_tool_out, tools, 7);
                    assert(parsed_tc.has_tool_calls);
                    assert(parsed_tc.reasoning_content == "I should invoke get_ps5_telemetry first.");
                    assert(parsed_tc.content.empty());
                    assert(parsed_tc.tool_calls.size() == 1);
                    assert(parsed_tc.tool_calls[0]["function"]["name"] == "get_ps5_telemetry");
                    const auto args_j = Json::parse(parsed_tc.tool_calls[0]["function"]["arguments"].get<std::string>());
                    assert(args_j["unit"] == "celsius");

                    // 3. ATEM output parsing: reasoning + plain content reply
                    const std::string raw_text_out =
                        " to=self<|message|>Telemetry is healthy at 51C.<|eom|><|start|>assistant to=user<|message|>Your PS5 is running at 51C.";
                    const auto parsed_txt = parse_atem_assistant_output(raw_text_out, tools, 8);
                    assert(!parsed_txt.has_tool_calls);
                    assert(parsed_txt.reasoning_content == "Telemetry is healthy at 51C.");
                    assert(parsed_txt.content == "Your PS5 is running at 51C.");

                    // 4. Deterministic GBNF grammar generation for forced & auto tool_choice
                    assert(map_atem_reasoning_strength("low") == "8");
                    assert(map_atem_reasoning_strength("medium") == "32");
                    assert(map_atem_reasoning_strength("high") == "256");
                    assert(map_atem_reasoning_strength("xhigh") == "512");
                    assert(rendered.find("Reasoning strength: 256.") != std::string::npos);

                    const std::string rendered_direct = render_atem_chat_prompt(
                        messages, Json::array(), "low", "", "2026-12-20", true);
                    assert(rendered_direct.find("Reasoning strength: 8.") != std::string::npos);
                    const std::string kDirectTail = "<|start|>assistant to=user<|message|>";
                    assert(rendered_direct.rfind(kDirectTail) == rendered_direct.size() - kDirectTail.size());

                    // Ensure partial SSE tool recipient stream before <atem:function_calls> never leaks into content
                    const auto partial_tc = parse_atem_assistant_output(
                        " to=get_ps5_telemetry<|message|><atem:func", tools, 9);
                    assert(partial_tc.content.empty());
                    assert(!partial_tc.has_tool_calls);

                    const std::string gbnf_forced = build_atem_tool_gbnf_grammar(tools, true, true);
                    assert(gbnf_forced.find("root ::= analysis? commentary? tool-turn") != std::string::npos);
                    assert(gbnf_forced.find("<atem:function_calls>") != std::string::npos);
                    assert(gbnf_forced.find("get_ps5_telemetry") != std::string::npos);

                    const std::string gbnf_direct_tool = build_atem_tool_gbnf_grammar(tools, true, false);
                    assert(gbnf_direct_tool.find("root ::= tool-turn") != std::string::npos);

                    // 4b. Wave 2 Plan 6: ATEM response_format json_object and json_schema GBNF generator
                    Json rf_obj = {{"type", "json_object"}};
                    const std::string g_obj = build_atem_response_format_gbnf_grammar(rf_obj, true, false);
                    assert(g_obj.find("root ::= ws json-obj ws") != std::string::npos);

                    Json rf_sch = {
                        {"type", "json_schema"},
                        {"json_schema", {
                            {"name", "report"},
                            {"schema", {
                                {"type", "object"},
                                {"properties", {
                                    {"arch", {{"type", "string"}}},
                                    {"tps", {{"type", "number"}}}
                                }},
                                {"required", Json::array({"arch", "tps"})}
                            }}
                        }}
                    };
                    const std::string g_sch = build_atem_response_format_gbnf_grammar(rf_sch, false, true);
                    assert(g_sch.find("to=user<|message|>") != std::string::npos);
                    assert(g_sch.find("\\\"arch\\\"") != std::string::npos);
                    assert(g_sch.find("\\\"tps\\\"") != std::string::npos);

                    // 5. ImmutableRowCache 7,072 B (Q8_0) and 13,312 B (BF16) 6656-dim token_embd row hit/miss verification
                    qwen_app::ImmutableRowCache cache;
                    std::vector<unsigned char> row_q8(7072);
                    for (std::size_t i = 0; i < row_q8.size(); ++i) row_q8[i] = static_cast<unsigned char>((i * 37u + 11u) & 0xFFu);
                    assert(cache.get(0, 0x100000ull, 7072) == nullptr);
                    cache.put(0, 0x100000ull, 7072, row_q8.data());
                    const void * got_q8 = cache.get(0, 0x100000ull, 7072);
                    assert(got_q8 != nullptr && std::memcmp(got_q8, row_q8.data(), 7072) == 0);

                    std::vector<unsigned char> row_bf16(13312);
                    for (std::size_t i = 0; i < row_bf16.size(); ++i) row_bf16[i] = static_cast<unsigned char>((i * 19u + 5u) & 0xFFu);
                    assert(cache.get(0, 0x200000ull, 13312) == nullptr);
                    cache.put(0, 0x200000ull, 13312, row_bf16.data());
                    const void * got_bf16 = cache.get(0, 0x200000ull, 13312);
                    assert(got_bf16 != nullptr && std::memcmp(got_bf16, row_bf16.data(), 13312) == 0);

                    const auto st = cache.stats();
                    assert(st[0] == 2 && st[1] == 2);
                    return 0;
                }
                ''',
                encoding="utf-8",
            )
            rc = subprocess.run(
                [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    f"-I{ROOT / 'native'}",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ls / 'vendor'}",
                    f"-I{ls / 'vendor/nlohmann'}",
                    str(src),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

    def test_ssd_prefix_magic_and_standalone_pld_in_qwen_api_optim(self) -> None:
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        self.assertIn("GLIMMER15_NATIVE_TITLE", optim_text)
        self.assertTrue(
            '"MGPXSSD1"' in optim_text or "'M', 'G', 'P', 'X', 'S', 'S', 'D', '1'" in optim_text
        )
        self.assertIn('"MGPXSSD1"', tail_text)
        self.assertIn("draft_standalone", optim_text)
        self.assertIn("llama_sampler_init_grammar", optim_text)


if __name__ == "__main__":
    unittest.main()
