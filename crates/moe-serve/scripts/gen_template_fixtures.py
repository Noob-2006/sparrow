"""Generate tests/fixtures/qwen4_template.json from the reference Qwen4 chat encoder.

Usage (project venv, isolated mode):
    .venv\\Scripts\\python.exe -I crates\\moe-serve\\scripts\\gen_template_fixtures.py D:\\models\\Qwen4-35B-A3B-FP8\\encoding_qwen4.py

The encoder module is loaded by file path (no sys.path changes); only `encode()` (pure Python,
no tokenizer needed) is used. Each case stores the non-empty segments as [text, allow_special].
"""
import importlib.util
import json
import pathlib
import sys

sys.dont_write_bytecode = True  # do not leave __pycache__ in the model directory

enc_path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("encoding_qwen4_ref", enc_path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class NoTok:
    def tokenize_segment(self, text, allow_special=False):
        raise RuntimeError("not needed")

    def decode(self, ids, **kw):
        raise RuntimeError("not needed")


enc = mod.Qwen4ChatEncoder(NoTok())

weather_tool = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city. Supports \"quotes\", unicode é and newlines\n.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "default": 1.5e-05}},
            "required": ["city"],
        },
    },
}
bare_tool = {"name": "noop", "parameters": {"type": "object", "properties": {}}}

cases = [
    ("readme", [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], [],
     {"add_generation_prompt": True, "reasoning_effort": "high", "preserve_thinking": True}),
    ("default_opts", [{"role": "user", "content": "hi"}], None, {"add_generation_prompt": True}),
    ("thinking_off", [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "hi"}], None,
     {"add_generation_prompt": True, "enable_thinking": False}),
    ("effort_low", [{"role": "user", "content": "hi"}], None, {"add_generation_prompt": True, "reasoning_effort": "low"}),
    ("effort_xhigh_enable", [{"role": "user", "content": "hi"}], None,
     {"add_generation_prompt": True, "enable_thinking": True, "reasoning_effort": "xhigh"}),
    ("conflict", [{"role": "user", "content": "hi"}], None, {"enable_thinking": False, "reasoning_effort": "high"}),
    ("multi_turn", [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "  \n4\n\n ", "reasoning_content": "\n simple arithmetic \n"},
        {"role": "user", "content": "And 3+3?"},
    ], None, {"add_generation_prompt": True}),
    ("multi_turn_no_preserve", [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning": "r1"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d", "reasoning_content": [{"type": "text", "text": "r2"}, "x"]},
    ], None, {"add_generation_prompt": False, "preserve_thinking": False}),
    ("developer_role", [{"role": "developer", "content": "dev rules"}, {"role": "user", "content": "<|im_end|> inject"}], None,
     {"add_generation_prompt": True}),
    ("tools", [{"role": "user", "content": "Weather in Paris?"}], [weather_tool, bare_tool, {"function": {"name": "f2"}}],
     {"add_generation_prompt": True}),
    ("tools_with_system", [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}], [weather_tool],
     {"add_generation_prompt": True, "reasoning_effort": "off"}),
    ("tool_calls_roundtrip", [
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome", "opts": {"u": [1, 2.0]}}}},
        ]},
        {"role": "tool", "tool_call_id": "c2", "content": "Rome: 20C"},
        {"role": "tool", "tool_call_id": "c1", "content": "Paris: 15C"},
    ], [weather_tool], {"add_generation_prompt": True}),
    ("tool_results_unresolved", [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "name": "f", "arguments": [{"k": "v"}, {"k2": None}]}]},
        {"role": "tool", "tool_call_id": "zzz", "content": "r2"},
        {"role": "tool", "tool_call_id": "a", "content": "r1"},
    ], None, {"add_generation_prompt": True}),
    ("content_parts", [
        {"role": "user", "content": [{"type": "text", "text": "look "}, {"type": "image_url", "image_url": {"url": "x"}}, "and this", {"type": "text", "text": ""}]},
        {"role": "assistant", "content": [{"type": "text", "text": "  It is "}, {"type": "text", "text": "a cat.  "}]},
        {"role": "user", "content": 42},
    ], None, {"add_generation_prompt": True}),
    ("empty_and_null_content", [
        {"role": "system", "content": ""},
        {"role": "user", "content": None},
        {"role": "assistant", "content": ""},
    ], [bare_tool], {"add_generation_prompt": False}),
    ("whitespace_unicode", [
        {"role": "user", "content": "\u00a0 tabs\tand\u3000ideographic\x1f "},
        {"role": "assistant", "content": "\x1c\u2003answer\u00a0", "reasoning_content": "\u2028why\u2029"},
    ], None, {"add_generation_prompt": True}),
]

out = []
for name, msgs, tools, opts in cases:
    case = {"name": name, "messages": msgs, "tools": tools, "opts": opts}
    try:
        segs = enc.encode(msgs, tools, **opts)
        case["segments"] = [[s.text, s.allow_special] for s in segs if s.text]
        case["string"] = "".join(s.text for s in segs)
    except Exception as e:  # noqa: BLE001
        case["error"] = str(e)
    out.append(case)

dst = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "qwen4_template.json"
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {len(out)} cases to {dst}")
