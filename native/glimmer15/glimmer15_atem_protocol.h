// SPDX-License-Identifier: MIT
// Native C++17/20 Muse Glimmer 1.5 ATEM Chat/Tool-Calling Renderer, Output Parser,
// and GBNF Constrained Grammar Generator for PS5-MuseGlimmer-1.5 (PPSA99195, :8088).
#pragma once

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace glimmer15 {

using Json = nlohmann::json;

struct ParsedAtemTurn {
    std::string reasoning_content;
    std::string content;
    Json tool_calls = Json::array();
    bool has_tool_calls = false;
};

inline bool is_glimmer_atem_template(std::string_view chat_template) noexcept {
    return chat_template.find("<atem:function_calls>") != std::string_view::npos ||
           chat_template.find("<|start|>assistant") != std::string_view::npos;
}

inline std::string replace_all_copy(std::string text, std::string_view from, std::string_view to) {
    if (from.empty()) return text;
    std::size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
    return text;
}

inline std::string normalize_reasoning_directive(std::string sys_text) {
    sys_text = replace_all_copy(std::move(sys_text), "Reasoning effort", "Reasoning strength");
    sys_text = replace_all_copy(std::move(sys_text), "Reasoning Effort", "Reasoning Strength");
    sys_text = replace_all_copy(std::move(sys_text), "reasoning effort", "reasoning strength");
    sys_text = replace_all_copy(std::move(sys_text), "REASONING EFFORT", "REASONING STRENGTH");
    return sys_text;
}

// Official Muse-Glimmer-1.5-30B tokenizer.chat_template reasoning_effort_map:
// {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}
inline std::string map_atem_reasoning_strength(std::string_view level) {
    if (level.empty()) return "256";
    if (level == "none" || level == "low") return "8";
    if (level == "medium") return "32";
    if (level == "high") return "256";
    if (level == "xhigh") return "512";
    bool all_digits = true;
    for (unsigned char c : level) {
        if (!std::isdigit(c)) {
            all_digits = false;
            break;
        }
    }
    if (all_digits) return std::string(level);
    return "256";
}

inline bool contains_ascii_icase(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (haystack.size() < needle.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool ok = true;
        for (std::size_t j = 0; j < needle.size(); ++j) {
            const unsigned char a = static_cast<unsigned char>(haystack[i + j]);
            const unsigned char b = static_cast<unsigned char>(needle[j]);
            if (std::tolower(a) != std::tolower(b)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

inline const Json & unwrap_tool_fn(const Json & tool) {
    if (tool.is_object() && tool.contains("function") && tool["function"].is_object()) {
        return tool["function"];
    }
    return tool;
}

inline std::string render_atem_invocation(const Json & tc) {
    if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) {
        throw std::invalid_argument("tool_call requires a function object");
    }
    const auto & fn = tc["function"];
    const std::string name = fn.at("name").get<std::string>();
    Json args = Json::object();
    if (fn.contains("arguments")) {
        if (fn["arguments"].is_object()) {
            args = fn["arguments"];
        } else if (fn["arguments"].is_string()) {
            args = Json::parse(fn["arguments"].get<std::string>());
            if (!args.is_object()) {
                throw std::invalid_argument("tool_call.function.arguments must parse to a JSON object");
            }
        }
    }
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n";
    for (auto it = args.begin(); it != args.end(); ++it) {
        out += "<atem:parameter name=\"" + it.key() + "\">";
        const auto & v = it.value();
        if (v.is_boolean()) {
            out += v.get<bool>() ? "true" : "false";
        } else if (v.is_null()) {
            out += "null";
        } else if (v.is_object() || v.is_array()) {
            out += v.dump();
        } else if (v.is_string()) {
            out += v.get<std::string>();
        } else {
            out += v.dump();
        }
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

inline std::string render_atem_tool_defs(const Json & tools) {
    std::string out =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n";

    std::vector<std::string> seen_ns;
    for (const auto & tool : tools) {
        const auto & fn = unwrap_tool_fn(tool);
        const std::string name = fn.at("name").get<std::string>();
        const auto dot = name.find('.');
        const std::string tns = dot == std::string::npos ? name : name.substr(0, dot);
        if (std::find(seen_ns.begin(), seen_ns.end(), tns) == seen_ns.end()) {
            seen_ns.push_back(tns);
        }
    }
    for (const auto & tns : seen_ns) {
        out += "{\"name\": " + Json(tns).dump() + ", \"description\": \"\"}\n";
    }
    out += "// Function schemas";
    for (const auto & tool : tools) {
        const auto & fn = unwrap_tool_fn(tool);
        const std::string name = fn.at("name").get<std::string>();
        const std::string desc = fn.value("description", "");
        const Json params = fn.contains("parameters") ? fn["parameters"] : Json::object();
        out += "\n{\"name\": " + Json(name).dump() +
               ", \"description\": " + Json(desc).dump() +
               ", \"parameters\": " + params.dump() + "}";
    }
    out += "\n\nHere's an example of how to call a function in the tool set:\n"
           "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
           "to=example_tool_name.example_function_name\n\n"
           "<atem:function_calls>\n"
           "<atem:invoke name=\"example_tool_name.example_function_name\">\n"
           "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
           "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
           "that can span\n"
           "\"multiple\" lines\n"
           "</atem:parameter>\n"
           "</atem:invoke>\n"
           "</atem:function_calls>";
    return out;
}

inline std::string render_atem_system_meta(const Json & tools) {
    std::string out =
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    if (tools.is_array() && !tools.empty()) {
        std::string first_fn;
        for (const auto & tool : tools) {
            const auto & fn = unwrap_tool_fn(tool);
            if (fn.is_object() && fn.contains("name") && fn["name"].is_string()) {
                first_fn = fn["name"].get<std::string>();
                break;
            }
        }
        if (!first_fn.empty()) {
            recipients.push_back("\"[func_name] (e.g., " + first_fn + ")\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ";
    for (std::size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

// Exact C++ equivalent of Muse-Glimmer-1.5-30B tokenizer.chat_template (including bos_token_str if supplied)
inline std::string render_atem_chat_prompt(
    const Json & messages,
    const Json & tools = Json::array(),
    const std::string & reasoning_strength = "high",
    const std::string & bos_token_str = "<|begin_of_text|>",
    const std::string & current_date = "2026-12-20",
    bool direct_user_prefill = false)
{
    const bool has_tools = tools.is_array() && !tools.empty();
    const std::string rs = map_atem_reasoning_strength(reasoning_strength);

    std::size_t rest_start = 0;
    std::string first_instructions;
    bool has_leading_system = false;
    if (messages.is_array() && !messages.empty() && messages[0].is_object()) {
        const std::string r0 = messages[0].value("role", "");
        if (r0 == "system" || r0 == "developer") {
            has_leading_system = true;
            first_instructions = normalize_reasoning_directive(messages[0].value("content", ""));
            rest_start = 1;
        }
    }

    std::string out = bos_token_str;
    out += "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";
    if (!current_date.empty()) {
        out += "\n\nCurrent date: " + current_date + ".";
    }
    if (has_leading_system && !first_instructions.empty()) {
        out += "\n\n" + first_instructions;
    }
    if (has_tools) {
        out += "\n\n" + render_atem_tool_defs(tools);
    }
    if (!contains_ascii_icase(first_instructions, "reasoning strength:")) {
        out += "\n\nReasoning strength: " + rs + ".";
    }
    out += "\n\n" + render_atem_system_meta(tools) + "<|eot|>";

    for (std::size_t i = rest_start; i < messages.size(); ++i) {
        const auto & msg = messages[i];
        const std::string role = msg.value("role", "");
        const bool same_next_role = (i + 1 < messages.size() && messages[i + 1].value("role", "") == role);
        const std::string end_token = same_next_role ? "<|eom|>" : "<|eot|>";

        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + msg.value("content", "") + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>" + msg.value("content", "") + "<|eot|>";
        } else if (role == "tool") {
            std::string tname = msg.value("name", "");
            if (tname.empty() && msg.contains("tool_call_id") && msg["tool_call_id"].is_string()) {
                const std::string tcid = msg["tool_call_id"].get<std::string>();
                tname = tcid;
                for (const auto & prev : messages) {
                    if (prev.contains("tool_calls") && prev["tool_calls"].is_array()) {
                        for (const auto & tc : prev["tool_calls"]) {
                            if (tc.value("id", "") == tcid && tc.contains("function") && tc["function"].is_object()) {
                                tname = tc["function"].value("name", tname);
                            }
                        }
                    }
                }
            }
            out += "<|start|>tool " + tname + "<|message|><tool_output name=\"" + tname + "\">\n" +
                   msg.value("content", "") + "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            std::string reasoning_str;
            if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
                reasoning_str = msg["reasoning_content"].get<std::string>();
            } else if (msg.contains("reasoning") && msg["reasoning"].is_string()) {
                reasoning_str = msg["reasoning"].get<std::string>();
            }
            const bool has_reasoning = !reasoning_str.empty();
            if (has_reasoning) {
                out += "<|start|>assistant to=self<|message|>" + reasoning_str + "<|eom|>";
            }
            const std::string body = (msg.contains("content") && msg["content"].is_string())
                ? msg["content"].get<std::string>()
                : std::string{};
            if (msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty()) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                const auto & tcs = msg["tool_calls"];
                for (std::size_t k = 0; k < tcs.size(); ++k) {
                    const auto & tc = tcs[k];
                    const std::string fn_name = tc.at("function").at("name").get<std::string>();
                    out += "<|start|>assistant to=" + fn_name + "<|message|>" + render_atem_invocation(tc);
                    out += (k + 1 == tcs.size()) ? end_token : "<|eom|>";
                }
            } else if (!body.empty() || !has_reasoning) {
                const std::string recipient = msg.value("recipient", "user");
                const bool end_turn = (recipient.empty() || recipient == "user");
                out += "<|start|>assistant";
                if (!recipient.empty()) out += " to=" + recipient;
                out += "<|message|>" + body + (end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
    }
    if (direct_user_prefill) {
        out += "<|start|>assistant to=user<|message|>";
    } else {
        out += "<|start|>assistant";
    }
    return out;
}

inline Json coerce_atem_param_value(std::string_view raw_val, const Json * prop_schema) {
    auto trim = [](std::string_view s) {
        std::size_t a = 0, b = s.size();
        while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    };
    if (prop_schema && prop_schema->is_object() && prop_schema->contains("type")) {
        const auto & t = (*prop_schema)["type"];
        auto matches_type = [&](const char * target) {
            if (t.is_string()) return t.get<std::string>() == target;
            if (t.is_array()) {
                for (const auto & el : t) if (el.is_string() && el.get<std::string>() == target) return true;
            }
            return false;
        };
        if (matches_type("string") && !matches_type("object") && !matches_type("array") &&
            !matches_type("integer") && !matches_type("number") && !matches_type("boolean")) {
            return Json(std::string(raw_val));
        }
        const auto trimmed = trim(raw_val);
        if (!matches_type("string")) {
            try {
                return Json::parse(trimmed.begin(), trimmed.end());
            } catch (...) {}
        }
    } else {
        const auto trimmed = trim(raw_val);
        if (!trimmed.empty() &&
            (trimmed.front() == '{' || trimmed.front() == '[' ||
             trimmed == "true" || trimmed == "false" || trimmed == "null")) {
            try {
                return Json::parse(trimmed.begin(), trimmed.end());
            } catch (...) {}
        }
    }
    return Json(std::string(raw_val));
}

inline ParsedAtemTurn parse_atem_assistant_output(
    std::string_view raw_output,
    const Json & tools = Json::array(),
    std::uint64_t call_seq_base = 1)
{
    ParsedAtemTurn res;
    if (raw_output.find("<|message|>") == std::string_view::npos &&
        raw_output.find("<atem:function_calls>") == std::string_view::npos) {
        res.content = std::string(raw_output);
        return res;
    }

    auto find_tool_schema = [&](std::string_view fn_name) -> const Json * {
        if (!tools.is_array()) return nullptr;
        for (const auto & t : tools) {
            const auto & fn = unwrap_tool_fn(t);
            if (fn.is_object() && fn.value("name", "") == fn_name && fn.contains("parameters")) {
                return &fn["parameters"];
            }
        }
        return nullptr;
    };

    // Split sub-messages separated by <|eom|> / <|eot|> and optional "<|start|>assistant"
    std::size_t cur = 0;
    std::uint64_t tool_idx = 0;
    while (cur < raw_output.size()) {
        constexpr std::string_view kStart = "<|start|>assistant";
        if (raw_output.substr(cur, kStart.size()) == kStart) {
            cur += kStart.size();
        }
        const std::size_t eom_pos = raw_output.find("<|eom|>", cur);
        const std::size_t eot_pos = raw_output.find("<|eot|>", cur);
        std::size_t end_pos = std::min(eom_pos, eot_pos);
        std::size_t next_cur = raw_output.size();
        if (end_pos != std::string_view::npos) {
            next_cur = end_pos + 7u; // strlen("<|eom|>") == strlen("<|eot|>") == 7
        } else {
            end_pos = raw_output.size();
        }

        const std::string_view seg = raw_output.substr(cur, end_pos - cur);
        cur = next_cur;
        if (seg.empty()) continue;

        std::string_view recipient = "user";
        std::string_view body = seg;
        const std::size_t msg_tag = seg.find("<|message|>");
        if (msg_tag != std::string_view::npos) {
            std::string_view hdr = seg.substr(0, msg_tag);
            while (!hdr.empty() && std::isspace(static_cast<unsigned char>(hdr.front()))) hdr.remove_prefix(1);
            if (hdr.substr(0, 3) == "to=") {
                recipient = hdr.substr(3);
                while (!recipient.empty() && std::isspace(static_cast<unsigned char>(recipient.back()))) {
                    recipient.remove_suffix(1);
                }
            }
            body = seg.substr(msg_tag + 11u);
        }

        if (recipient == "self") {
            if (!res.reasoning_content.empty()) res.reasoning_content += "\n";
            res.reasoning_content.append(body.data(), body.size());
            continue;
        }

        const std::size_t fc_open = body.find("<atem:function_calls>");
        if (fc_open != std::string_view::npos) {
            std::size_t inv_search = fc_open;
            while (true) {
                constexpr std::string_view kInvPrefix = "<atem:invoke name=\"";
                const std::size_t inv_pos = body.find(kInvPrefix, inv_search);
                if (inv_pos == std::string_view::npos) break;
                const std::size_t name_start = inv_pos + kInvPrefix.size();
                const std::size_t name_end = body.find("\">", name_start);
                if (name_end == std::string_view::npos) break;
                const std::string fn_name(body.substr(name_start, name_end - name_start));
                const std::size_t inv_body_start = name_end + 2u;
                const std::size_t inv_close = body.find("</atem:invoke>", inv_body_start);
                const std::string_view inv_body = (inv_close == std::string_view::npos)
                    ? body.substr(inv_body_start)
                    : body.substr(inv_body_start, inv_close - inv_body_start);

                const Json * params_schema = find_tool_schema(fn_name);
                const Json * props = (params_schema && params_schema->is_object() &&
                                      params_schema->contains("properties") && (*params_schema)["properties"].is_object())
                    ? &(*params_schema)["properties"]
                    : nullptr;

                Json args_obj = Json::object();
                std::size_t p_search = 0;
                while (true) {
                    constexpr std::string_view kParamPrefix = "<atem:parameter name=\"";
                    const std::size_t p_pos = inv_body.find(kParamPrefix, p_search);
                    if (p_pos == std::string_view::npos) break;
                    const std::size_t pn_start = p_pos + kParamPrefix.size();
                    const std::size_t pn_end = inv_body.find("\">", pn_start);
                    if (pn_end == std::string_view::npos) break;
                    const std::string param_name(inv_body.substr(pn_start, pn_end - pn_start));
                    const std::size_t pv_start = pn_end + 2u;
                    const std::size_t pv_close = inv_body.find("</atem:parameter>", pv_start);
                    if (pv_close == std::string_view::npos) break;
                    const std::string_view pv_raw = inv_body.substr(pv_start, pv_close - pv_start);
                    const Json * prop_s = (props && props->contains(param_name)) ? &(*props)[param_name] : nullptr;
                    args_obj[param_name] = coerce_atem_param_value(pv_raw, prop_s);
                    p_search = pv_close + 17u;
                }

                ++tool_idx;
                res.tool_calls.push_back({
                    {"id", "call_ps5_" + std::to_string(call_seq_base) + "_" + std::to_string(tool_idx)},
                    {"type", "function"},
                    {"function", {
                        {"name", fn_name},
                        {"arguments", args_obj.dump()}
                    }}
                });
                res.has_tool_calls = true;
                if (inv_close == std::string_view::npos) break;
                inv_search = inv_close + 14u;
            }
        } else if (recipient == "user" || recipient == "commentary" || recipient.empty()) {
            if (!res.content.empty()) res.content += "\n";
            res.content.append(body.data(), body.size());
        }
    }
    return res;
}

inline std::string gbnf_escape_literal(std::string_view s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
    return out;
}

// Build a deterministic llama.cpp GBNF grammar enforcing valid ATEM recipient headers,
// exact registered tool names, and valid parameter names/JSON scalar types when tools are active.
inline std::string build_atem_tool_gbnf_grammar(
    const Json & tools,
    bool require_tool_call = false,
    bool allow_analysis = true,
    bool allow_generic_tool_recipient = false)
{
    if (!tools.is_array() || tools.empty()) return "";

    std::string g;
    g += "ws ::= [ \\t\\n]*\n";
    g += "not-eom ::= [^<] | \"<\" [^|] | \"<|\" [^e] | \"<|e\" [^o] | \"<|eo\" [^mt]\n";
    g += "not-param-close ::= [^<] | \"<\" [^/] | \"</\" [^a] | \"</a\" [^t] | \"</at\" [^e] | \"</ate\" [^m]\n";
    g += "analysis ::= \" to=self<|message|>\" not-eom* \"<|eom|>\" \"<|start|>assistant\"\n";
    g += "commentary ::= \" to=commentary<|message|>\" not-eom* \"<|eom|>\" \"<|start|>assistant\"\n";
    g += "final-user ::= \" to=user<|message|>\" not-eom*\n";
    g += "json-bool ::= \"true\" | \"false\"\n";
    g += "json-int ::= \"-\"? ([0-9] | [1-9] [0-9]*)\n";
    g += "json-num ::= json-int (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?\n";
    g += "json-str ::= \"\\\"\" ([^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\"\n";
    g += "json-val ::= json-str | json-num | json-bool | \"null\" | json-arr | json-obj\n";
    g += "json-arr ::= \"[\" ws (json-val (ws \",\" ws json-val)*)? ws \"]\"\n";
    g += "json-kv ::= json-str ws \":\" ws json-val\n";
    g += "json-obj ::= \"{\" ws (json-kv (ws \",\" ws json-kv)*)? ws \"}\"\n";

    std::vector<std::string> tool_rule_names;
    for (std::size_t ti = 0; ti < tools.size(); ++ti) {
        const auto & fn = unwrap_tool_fn(tools[ti]);
        if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) continue;
        const std::string name = fn["name"].get<std::string>();
        const std::string trule = "tool-" + std::to_string(ti);
        tool_rule_names.push_back(trule);

        std::vector<std::string> param_rules;
        if (fn.contains("parameters") && fn["parameters"].is_object() &&
            fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
            const auto & props = fn["parameters"]["properties"];
            std::size_t pi = 0;
            for (auto it = props.begin(); it != props.end(); ++it, ++pi) {
                const std::string prule = trule + "-arg-" + std::to_string(pi);
                std::string vrule = "not-param-close*";
                if (it.value().is_object() && it.value().contains("type") && it.value()["type"].is_string()) {
                    const std::string pt = it.value()["type"].get<std::string>();
                    if (pt == "boolean") vrule = "json-bool";
                    else if (pt == "integer") vrule = "json-int";
                    else if (pt == "number") vrule = "json-num";
                    else if (pt == "array") vrule = "json-arr";
                    else if (pt == "object") vrule = "json-obj";
                }
                g += prule + " ::= " + gbnf_escape_literal("<atem:parameter name=\"" + it.key() + "\">") +
                     " " + vrule + " \"</atem:parameter>\\n\"\n";
                param_rules.push_back(prule);
            }
        }

        std::string args_expr = "\"\"";
        if (!param_rules.empty()) {
            std::string choice = "(";
            for (std::size_t i = 0; i < param_rules.size(); ++i) {
                if (i > 0) choice += " | ";
                choice += param_rules[i];
            }
            choice += ")*";
            args_expr = choice;
        }

        if (allow_generic_tool_recipient) {
            g += trule + " ::= (" +
                 gbnf_escape_literal(" to=" + name) +
                 " | \" to=tool\" | \" to=functions\") " +
                 gbnf_escape_literal("<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n") +
                 " " + args_expr + " " +
                 gbnf_escape_literal("</atem:invoke>\n</atem:function_calls>") + "\n";
        } else {
            g += trule + " ::= " +
                 gbnf_escape_literal(" to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n") +
                 " " + args_expr + " " +
                 gbnf_escape_literal("</atem:invoke>\n</atem:function_calls>") + "\n";
        }
    }

    if (tool_rule_names.empty()) return "";
    std::string any_tool = "(";
    for (std::size_t i = 0; i < tool_rule_names.size(); ++i) {
        if (i > 0) any_tool += " | ";
        any_tool += tool_rule_names[i];
    }
    any_tool += ")";
    g += "tool-turn ::= " + any_tool + " (\"<|eom|>\" \"<|start|>assistant\" " + any_tool + ")*\n";
    if (require_tool_call) {
        g += allow_analysis ? "root ::= analysis? commentary? tool-turn\n" : "root ::= tool-turn\n";
    } else {
        g += allow_analysis ? "root ::= analysis? commentary? (tool-turn | final-user)\n"
                            : "root ::= commentary? (tool-turn | final-user)\n";
    }
    return g;
}

// Build an ATEM-aware GBNF grammar for OpenAI `response_format` (`json_object` or `json_schema`).
// Enforces exact schema required/optional properties and scalar/array/object value types while seamlessly
// handling both `direct_user_prefill` (raw JSON body) and standard ATEM `to=self` -> `to=user<|message|>` framing.
inline std::string build_atem_response_format_gbnf_grammar(
    const Json & response_format,
    bool direct_user_prefill,
    bool allow_analysis)
{
    if (!response_format.is_object() || !response_format.contains("type") || !response_format["type"].is_string()) {
        return "";
    }
    const std::string rf_type = response_format["type"].get<std::string>();
    if (rf_type != "json_object" && rf_type != "json_schema") {
        return "";
    }

    std::string g;
    g += "ws ::= [ \\t\\n]*\n";
    g += "not-eom ::= [^<] | \"<\" [^|] | \"<|\" [^e] | \"<|e\" [^o] | \"<|eo\" [^mt]\n";
    g += "analysis ::= \" to=self<|message|>\" not-eom* \"<|eom|>\" \"<|start|>assistant\"\n";
    g += "json-bool ::= \"true\" | \"false\"\n";
    g += "json-int ::= \"-\"? ([0-9] | [1-9] [0-9]*)\n";
    g += "json-num ::= json-int (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?\n";
    g += "json-str ::= \"\\\"\" ([^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\"\n";
    g += "json-val ::= json-str | json-num | json-bool | \"null\" | json-arr | json-obj\n";
    g += "json-arr ::= \"[\" ws (json-val (ws \",\" ws json-val)*)? ws \"]\"\n";
    g += "json-kv ::= json-str ws \":\" ws json-val\n";
    g += "json-obj ::= \"{\" ws (json-kv (ws \",\" ws json-kv)*)? ws \"}\"\n";

    std::size_t rule_seq = 0u;
    std::function<std::string(const Json &, unsigned)> emit_schema_rule =
        [&](const Json & sch, unsigned depth) -> std::string {
            if (!sch.is_object() || depth > 8u) return "json-val";
            if (sch.contains("enum") && sch["enum"].is_array() && !sch["enum"].empty()) {
                std::string erule = "sch-" + std::to_string(rule_seq++);
                std::string alts;
                for (const auto & ev : sch["enum"]) {
                    std::string lit = ev.is_string()
                        ? gbnf_escape_literal("\"" + ev.get<std::string>() + "\"")
                        : gbnf_escape_literal(ev.dump());
                    if (!alts.empty()) alts += " | ";
                    alts += lit;
                }
                g += erule + " ::= " + alts + "\n";
                return erule;
            }
            const std::string st = (sch.contains("type") && sch["type"].is_string())
                ? sch["type"].get<std::string>()
                : "";
            if (st == "string")  return "json-str";
            if (st == "boolean") return "json-bool";
            if (st == "integer") return "json-int";
            if (st == "number")  return "json-num";
            if (st == "null")    return "\"null\"";
            if (st == "array") {
                if (sch.contains("items") && sch["items"].is_object()) {
                    const std::string ir = emit_schema_rule(sch["items"], depth + 1u);
                    const std::string arule = "sch-" + std::to_string(rule_seq++);
                    g += arule + " ::= \"[\" ws (" + ir + " (ws \",\" ws " + ir + ")*)? ws \"]\"\n";
                    return arule;
                }
                return "json-arr";
            }
            if (st == "object" || (sch.contains("properties") && sch["properties"].is_object())) {
                if (!sch.contains("properties") || !sch["properties"].is_object() || sch["properties"].empty()) {
                    return "json-obj";
                }
                const auto & props = sch["properties"];
                std::vector<std::string> ordered_keys;
                if (sch.contains("required") && sch["required"].is_array()) {
                    for (const auto & rk : sch["required"]) {
                        if (rk.is_string() && props.contains(rk.get<std::string>())) {
                            ordered_keys.push_back(rk.get<std::string>());
                        }
                    }
                }
                if (ordered_keys.empty()) {
                    for (auto it = props.begin(); it != props.end(); ++it) {
                        ordered_keys.push_back(it.key());
                    }
                }
                if (ordered_keys.empty()) return "json-obj";
                const std::string orule = "sch-" + std::to_string(rule_seq++);
                std::string seq_expr = "\"{\" ws ";
                for (std::size_t ki = 0u; ki < ordered_keys.size(); ++ki) {
                    const std::string & kname = ordered_keys[ki];
                    const std::string vr = emit_schema_rule(props.at(kname), depth + 1u);
                    if (ki > 0u) seq_expr += " ws \",\" ws ";
                    seq_expr += gbnf_escape_literal("\"" + kname + "\"") + " ws \":\" ws " + vr;
                }
                seq_expr += " ws \"}\"";
                g += orule + " ::= " + seq_expr + "\n";
                return orule;
            }
            return "json-val";
        };

    std::string target_json_rule = "json-obj";
    if (rf_type == "json_schema" && response_format.contains("json_schema") && response_format["json_schema"].is_object()) {
        const auto & jso = response_format["json_schema"];
        if (jso.contains("schema") && jso["schema"].is_object()) {
            target_json_rule = emit_schema_rule(jso["schema"], 0u);
        }
    }

    if (direct_user_prefill) {
        g += "root ::= ws " + target_json_rule + " ws\n";
    } else if (allow_analysis) {
        g += "root ::= analysis? \" to=user<|message|>\" ws " + target_json_rule + " ws\n";
    } else {
        g += "root ::= \" to=user<|message|>\" ws " + target_json_rule + " ws\n";
    }
    return g;
}

} // namespace glimmer15
