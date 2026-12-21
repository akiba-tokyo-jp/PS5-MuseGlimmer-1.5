# SPDX-License-Identifier: MIT
"""Phase 4 verification suite: PS5-MuseGlimmer-1.5 (PPSA99195, :8088) SELF build, /app0 staging, and live OpenAI + ATEM Tool-Calling HTTP/SSE server."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import build_glimmer15_openai_server as g15_builder
import build_openai_api_server as builder
import stage_glimmer15_runtime as g15_stager

PS5_PROSPERO_SELF_MAGIC = bytes.fromhex("5414f5ee")


def _load_local_host_paths() -> dict[str, str]:
    cfg = ROOT / ".local/host-paths.private.json"
    if cfg.is_file():
        return json.loads(cfg.read_text(encoding="utf-8"))
    return {}


def _reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Glimmer15Phase4SelfAndServerTest(unittest.TestCase):
    def test_glimmer15_isolation_contracts_and_web_ui_branding(self) -> None:
        app_cfg, geom_cfg, lock_cfg = g15_builder.validate_glimmer15_repo_isolation_contracts()
        self.assertEqual(app_cfg["title_id"], "PPSA99195")
        self.assertEqual(app_cfg["port"], 8088)
        self.assertEqual(app_cfg["model_id"], "muse-glimmer-1.5-30b")
        self.assertNotIn(
            lock_cfg["ps5_vulkan_inference"]["profile_cache_id"],
            (builder.DEFAULT_PROFILE_CACHE_ID, builder.QWEN4_DEFAULT_PROFILE_CACHE_ID),
        )

        index_html = (ROOT / "web/index.html").read_text(encoding="utf-8")
        app_js = (ROOT / "web/app.js").read_text(encoding="utf-8")
        self.assertIn("Muse Glimmer 1.5", index_html)
        self.assertIn("PPSA99195", index_html)
        self.assertIn(":8088", index_html)
        self.assertIn("muse-glimmer-1.5-30b", app_js)

    def test_stage_glimmer15_runtime_assembles_isolated_app0_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            fake_eboot = tdir / "fake-eboot.bin"
            fake_eboot.write_bytes(PS5_PROSPERO_SELF_MAGIC + b"\x00" * 1020)

            model_dir = tdir / "packed-model"
            model_dir.mkdir()
            split_file = model_dir / "muse-glimmer-1.5-30b-profile-b.gguf"
            split_file.write_bytes(b"GGUF" + b"\x00" * 252)
            rec = {
                "schema": "ps5-glimmer15-profile-conversion-v1",
                "profile": "profile_b_resident",
                "embd_shard_magic": "MGEMQ801",
                "ssd_prefix_magic": "MGPXSSD1",
                "original_revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
                "token_embd_format": "Q8_0",
                "trunk_layers": 52,
                "gpu_resident_tensors": 730,
                "learned_inference_performed": False,
                "completed": True,
                "files": [{"path": str(split_file), "bytes": 256, "sha256": "a" * 64}],
                "mapped_file_bytes": 256,
            }
            (model_dir / "model-receipt.json").write_text(json.dumps(rec), encoding="utf-8")

            stage_dir = tdir / "staged-app0"
            srec = g15_stager.stage_glimmer15_runtime(
                stage_dir=stage_dir,
                eboot_path=fake_eboot,
                model_dir=model_dir,
                context_tokens=65536,
                enable_live_console_policy=False,
            )
            self.assertEqual(srec["title_id"], "PPSA99195")
            self.assertEqual(srec["port"], 8088)
            self.assertEqual(srec["amm_va_range_gib"], 512)
            self.assertEqual(srec["gpu_page_table_bytes"], 268435456)
            self.assertEqual(
                (stage_dir / ".ps5-ai-title").read_text(encoding="utf-8").strip(),
                "ps5-ai-native-title-v1\nPPSA99195",
            )

            staged_dev = json.loads((stage_dir / "glimmer15-runtime/development.json").read_text(encoding="utf-8"))
            self.assertIs(staged_dev["console_operations_enabled"], False)
            staged_mrec = json.loads(
                (stage_dir / "glimmer15-runtime/model/model-receipt.json").read_text(encoding="utf-8")
            )
            self.assertEqual(staged_mrec["files"][0]["path"], "muse-glimmer-1.5-30b-profile-b.gguf")

    def test_live_local_openai_http_sse_and_atem_tool_calling_server(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        hp = _load_local_host_paths()
        ls_raw = os.environ.get("LLAMA_SRC") or hp.get("llama_src", "")
        ls = Path(ls_raw) if ls_raw else None
        if not cxx or ls is None or not ls.is_dir():
            self.skipTest("Host C++20 compiler or llama_src headers not available")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src = tdir / "live_server_test.cpp"
            exe = tdir / "live_server_test"
            src.write_text(
                r'''
                #define GLIMMER15_NATIVE_TITLE 1
                #include "app/openai_server.h"
                #include <atomic>
                #include <cstdlib>
                #include <iostream>
                #include <thread>

                extern "C" bool qwen_native_faulted() { return false; }

                static void verify_atem_history_pruning_and_rut_collapse() {
                    using Json = nlohmann::json;
                    const std::string kParrot = "「彼の手が、私の首筋に触れた瞬間、私の呼吸が速くなったのだ。」";
                    Json raw = Json::array({
                        {{"role", "system"}, {"content", "You are a helpful coding assistant."}},
                        {{"role", "user"}, {"content", "挨拶の例文を作って"}},
                        {{"role", "assistant"}, {"reasoning_content", "Drafting first line..."}, {"content", kParrot}},
                        {{"role", "user"}, {"content", "途中で止めた質問"}},
                        {{"role", "assistant"}, {"reasoning_content", "Aborted unfinished loop..."}, {"content", ""}},
                        {{"role", "user"}, {"content", "途中で止めた質問"}},
                        {{"role", "assistant"}, {"reasoning_content", "Drafting same line again..."}, {"content", kParrot}},
                        {{"role", "user"}, {"content", "同じ表現しか出ない"}},
                        {{"role", "assistant"}, {"reasoning_content", "Drafting same line 3rd time..."}, {"content", kParrot}},
                        {{"role", "user"}, {"content", "今の状況を確認して"}},
                        {{"role", "assistant"}, {"reasoning_content", "Active tool chain thought must remain!"}, {"content", ""},
                         {"tool_calls", Json::array({
                             {{"id", "c1"}, {"type", "function"}, {"function", {{"name", "get_weather"}, {"arguments", "{\"city\":\"Tokyo\"}"}}}}
                         })}},
                        {{"role", "tool"}, {"tool_call_id", "c1"}, {"name", "get_weather"}, {"content", "{\"temp\":21}"}}
                    });
                    const auto norm = qwen_api::normalize_messages(raw);
                    const auto prep = qwen_api::prepare_atem_conversation_history(norm, true, true);
                    if (!prep.prior_rut_detected) throw std::runtime_error("Expected prior_rut_detected == true");
                    if (prep.stripped_reasoning_turns != 4u) throw std::runtime_error("Expected 4 prior reasoning turns stripped");
                    if (prep.collapsed_duplicate_turns != 2u) throw std::runtime_error("Expected 2 duplicate parrot turns collapsed");
                    if (prep.prior_assistant_replies.empty() || prep.prior_assistant_replies[0] != kParrot) {
                        throw std::runtime_error("Expected kParrot in prior_assistant_replies[0]");
                    }
                    // Verify active tool-calling thought after last_user_idx is 100% preserved, while prior thoughts are gone
                    const std::string rendered = glimmer15::render_atem_chat_prompt(prep.messages);
                    if (rendered.find("Active tool chain thought must remain!") == std::string::npos) {
                        throw std::runtime_error("Active tool-chain reasoning_content must be preserved");
                    }
                    if (rendered.find("Drafting first line") != std::string::npos ||
                        rendered.find("Aborted unfinished loop") != std::string::npos) {
                        throw std::runtime_error("Prior completed/aborted reasoning_content must be stripped");
                    }
                    // Verify kParrot appears only once in the cleaned rendered prompt
                    const auto p1 = rendered.find(kParrot);
                    if (p1 == std::string::npos || rendered.find(kParrot, p1 + kParrot.size()) != std::string::npos) {
                        throw std::runtime_error("Collapsed parrot reply must appear only once in rendered prompt");
                    }
                }

                int main(int argc, char ** argv) {
                    verify_atem_history_pruning_and_rut_collapse();
                    const int port = std::atoi(argv[1]);
                    std::atomic<bool> stop_flag{false};
                    std::thread stdin_waiter([&stop_flag]() {
                        std::string line;
                        std::getline(std::cin, line);
                        stop_flag.store(true);
                    });

                    qwen_api::serve_openai_api(
                        "127.0.0.1",
                        port,
                        "muse-glimmer-1.5-30b",
                        "",
                        65536,
                        [](const std::shared_ptr<qwen_api::ApiJob> & job,
                           const std::function<void(const std::string &)> & on_piece) {
                            job->metrics.prompt_tokens = 28;
                            job->metrics.prefill_ms = 12.0;
                            job->metrics.decode_ms = 40.0;
                            job->metrics.total_ms = 52.0;
                            job->metrics.ttft_ms = 14.0;
                            job->metrics.decode_tokens_per_second = 41.5;

                            if (job->req.uses_atem_protocol && !job->req.tools.empty()) {
                                if (job->req.gbnf_grammar.empty()) {
                                    throw std::runtime_error("Expected deterministic GBNF grammar for tool_choice=required");
                                }
                                const char * chunks[] = {
                                    " to=self<|message|>Checking weather tool.",
                                    "<|eom|><|start|>assistant to=get_weather<|message|>",
                                    "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
                                    "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n",
                                    "</atem:invoke>\n</atem:function_calls>"
                                };
                                std::string full;
                                for (const char * c : chunks) {
                                    full += c;
                                    on_piece(c);
                                }
                                job->output_text = full;
                                job->metrics.generated_tokens = 18;
                                job->finish_reason = "stop";
                                job->ok = true;
                            } else {
                                const std::string out = " to=self<|message|>2+2 is 4.<|eom|><|start|>assistant to=user<|message|>4";
                                on_piece(out);
                                job->output_text = out;
                                job->metrics.generated_tokens = 6;
                                job->finish_reason = "stop";
                                job->ok = true;
                            }
                        },
                        [](const nlohmann::json & ready) {
                            std::cout << ready.at("port").get<int>() << std::endl;
                        },
                        [](const char *) {},
                        []() -> nlohmann::json {
                            return {{"title_id", "PPSA99195"}, {"profile", "profile_b_resident"}};
                        },
                        []() { return false; },
                        &stop_flag
                    );

                    if (stdin_waiter.joinable()) stdin_waiter.join();
                    return 0;
                }
                ''',
                encoding="utf-8",
            )
            rc = subprocess.run(
                [
                    cxx,
                    "-std=c++20",
                    "-O1",
                    "-pthread",
                    f"-I{ROOT / 'native'}",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ls / 'vendor'}",
                    f"-I{ls / 'vendor/nlohmann'}",
                    f"-I{ls / 'vendor/cpp-httplib'}",
                    str(src),
                    str(ls / "vendor/cpp-httplib/httplib.cpp"),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)

            port = _reserve_free_port()
            proc = subprocess.Popen(
                [str(exe), str(port)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                port_line = proc.stdout.readline().strip()
                self.assertEqual(int(port_line), port)

                # 1. GET /health & GET /api/status
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["model"], "muse-glimmer-1.5-30b")
                    self.assertEqual(health["n_ctx"], 65536)
                finally:
                    conn.close()

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/api/status")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    st_raw = resp.read().decode("utf-8")
                    self.assertIn("PPSA99195", st_raw)
                    self.assertIn("profile_b_resident", st_raw)
                finally:
                    conn.close()

                # 2. POST /v1/chat/completions (non-stream) with tools & tool_choice="required"
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                req_body = json.dumps({
                    "model": "muse-glimmer-1.5-30b",
                    "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }],
                    "tool_choice": "required",
                    "stream": False,
                })
                conn.request("POST", "/v1/chat/completions", body=req_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                chat = json.loads(resp.read().decode("utf-8"))
                choice = chat["choices"][0]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertEqual(choice["message"]["reasoning_content"], "Checking weather tool.")
                self.assertIsNone(choice["message"]["content"])
                self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "get_weather")
                self.assertEqual(
                    json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]),
                    {"city": "Tokyo"},
                )
                conn.close()

                # 3. POST /v1/chat/completions (SSE stream=True) with tools & tool_choice="required"
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                req_sse = json.dumps({
                    "model": "muse-glimmer-1.5-30b",
                    "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }],
                    "tool_choice": "required",
                    "stream": True,
                })
                conn.request("POST", "/v1/chat/completions", body=req_sse, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                sse_payload = resp.read().decode("utf-8")
                self.assertIn('"reasoning_content"', sse_payload)
                self.assertIn('"tool_calls"', sse_payload)
                self.assertIn('"finish_reason":"tool_calls"', sse_payload.replace(" ", ""))
                self.assertIn("data: [DONE]", sse_payload)
                conn.close()
            finally:
                if proc.stdin:
                    try:
                        proc.stdin.write("quit\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                    proc.stdin.close()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_signed_ps5_eboot_self_receipt_and_673_driver_tables(self) -> None:
        hp = _load_local_host_paths()
        build_dir_raw = os.environ.get("PS5_GLIMMER15_SELF_BUILD_DIR") or hp.get("self_build_dir", "")
        arm = builder.GLIMMER15_PROFILES["profile_b_resident"]["arm"]
        build_out = Path(build_dir_raw) if build_dir_raw else None
        rec_path = (build_out / f"receipt-{arm}.json") if build_out else None
        eboot_path = (build_out / "eboot.bin") if build_out else None

        if rec_path is None or eboot_path is None or not rec_path.is_file() or not eboot_path.is_file():
            if not hp.get("provenance_dir"):
                self.skipTest("Retained PS5 build provenance not configured on this host")
            with tempfile.TemporaryDirectory() as td:
                recs = g15_builder.build_glimmer15_selfs(
                    provenance_dir=Path(hp["provenance_dir"]),
                    workspace_dir=Path(hp["ps5_workspace"]),
                    llama_src_dir=Path(hp["llama_src"]),
                    out_dir=Path(td) / "self-out",
                    profiles=["profile_b_resident"],
                    driver_root=Path(hp["driver_root"]),
                    driver_manifest=Path(hp["driver_manifest"]),
                )
                rec = recs[0]
                built_eboot = Path(rec["eboot_path"])
                self.assertEqual(built_eboot.read_bytes()[:4], PS5_PROSPERO_SELF_MAGIC)
        else:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertEqual(eboot_path.read_bytes()[:4], PS5_PROSPERO_SELF_MAGIC)

        self.assertEqual(rec["schema"], "ps5-glimmer15-openai-api-build-receipt-v1")
        self.assertEqual(rec["title_id"], "PPSA99195")
        self.assertEqual(rec["port"], 8088)
        self.assertEqual(rec["model_id"], "muse-glimmer-1.5-30b")
        self.assertEqual(rec["profile"], "profile_b_resident")
        self.assertEqual(rec["driver_tables"], 673)
        self.assertEqual(rec["custom_wave64_compute_shaders"], 38)
        self.assertTrue(rec["self_inspect_ok"])
        self.assertEqual(rec["PS5_operations"], 0)


if __name__ == "__main__":
    unittest.main()
