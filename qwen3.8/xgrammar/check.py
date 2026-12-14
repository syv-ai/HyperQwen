"""Check the installed xgrammar carries mlc-ai/xgrammar#989 and the Qwen template-newline fix. CPU only, no model.

On Qwen3-Coder's tool format (the `qwen_3_coder` structural tag), a string parameter with maxLength 40:
- #989 makes the bounded value stop at the closing tag, so a value containing "</parameter>" is refused
  (the released 0.2.7 / 0.2.8 accept it);
- the fix keeps the template's two framing newlines out of the bound, so "\\n" + 40 chars + "\\n" is accepted
  (#989 alone accepts 38);
- empty-xml-args.patch bounds a call to a tool without arguments (#480): 64 newlines after <function=ping> are refused.
- qwen-empty-call-close.patch (mlc-ai/xgrammar#1004) takes the template's own close of a call without arguments,
  <function=ping>\\n</function>, for an empty object and for a tool without "parameters"; a required field still refuses it.
Usage: python xgrammar/check.py
"""
import importlib.metadata

import xgrammar as xg

tools = [{"type": "function", "function": {"name": "save", "parameters": {
    "type": "object", "properties": {"content": {"type": "string", "maxLength": 40}}, "required": ["content"]}}}]
vocab = xg.TokenizerInfo([bytes([i]) for i in range(256)])
grammar = xg.GrammarCompiler(vocab, cache_enabled=False).compile_structural_tag(
    xg.get_model_structural_tag("qwen_3_coder", tools=tools, tool_choice="auto", reasoning="disabled"))


def accepts(value):
    call = f"<tool_call>\n<function=save>\n<parameter=content>{value}</parameter>\n</function>\n</tool_call>"
    return xg.GrammarMatcher(grammar).accept_string(call)


cases = {
    "framed 40 chars (the fix)": ("\n" + "x" * 40 + "\n", True),
    "framed 41 chars": ("\n" + "x" * 41 + "\n", False),
    "closing tag inside the value (#989)": ("\na</parameter>b\n", False),
}
bad = [name for name, (value, want) in cases.items() if accepts(value) != want]

# empty-xml-args.patch (#480): a tool with no arguments compiled to "<function=ping>\n" [ \n\r\t]* "\n</function>",
# so a model that kept writing newlines never finished the call. The empty arguments object now takes at most 4.
noarg = xg.GrammarCompiler(vocab, cache_enabled=False).compile_structural_tag(xg.get_model_structural_tag(
    "qwen_3_coder", tools=[{"type": "function", "function": {"name": "ping", "strict": True, "parameters": {
        "type": "object", "properties": {}}}}], tool_choice="auto", reasoning="disabled"))
pre = "<tool_call>\n<function=ping>\n"
for name, text, want in [("no-argument call closes", pre + "\n</function>\n</tool_call>", True),
                         ("no-argument call is bounded (#480)", pre + "\n" * 64, False)]:
    cases[name] = (None, want)
    if xg.GrammarMatcher(noarg).accept_string(text) != want:
        bad.append(name)
# qwen-empty-call-close.patch (mlc-ai/xgrammar#1004): the template closes a call without arguments right after the
# function's newline. Refused before, so a model that followed the template wrote an argument instead, and a tool
# without "parameters" (any arguments) got invented ones on every call.
nokey = xg.GrammarCompiler(vocab, cache_enabled=False).compile_structural_tag(xg.get_model_structural_tag(
    "qwen_3_coder", tools=[{"type": "function", "function": {"name": "ping"}}], tool_choice="auto",
    reasoning="disabled"))
template = pre + "</function>\n</tool_call>"
for name, g, text, want in [
        ("template close, empty object (#1004)", noarg, template, True),
        ("template close, no parameters key (#1004)", nokey, template, True),
        ("empty call refused when a field is required", grammar,
         "<tool_call>\n<function=save>\n</function>\n</tool_call>", False)]:
    cases[name] = (None, want)
    if xg.GrammarMatcher(g).accept_string(text) != want:
        bad.append(name)
version = importlib.metadata.version("xgrammar")
if bad:
    raise SystemExit(f"xgrammar {version}: failed {bad}")
print(f"xgrammar {version}: #989, the Qwen framing fix, the bounded no-argument call and #1004 present ({len(cases)} cases)")
