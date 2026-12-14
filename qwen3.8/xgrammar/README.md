# xgrammar/: a source build of xgrammar for bounded strings in Qwen tool calls

The Qwen4 track builds it too (`qwen4/install.sh`, `qwen4/Dockerfile`): Qwen4 calls tools in the same `qwen_3_coder`
format, and its vLLM 0.35, which pins 0.2.9, runs on this build (`check.py`, and every xgrammar import and attribute
vLLM uses).

With `TOOL_STRICT=parameter`, every Qwen3 tool call is constrained by xgrammar's `qwen_3_coder` structural tag, whose
string parameters are raw text between `<parameter=name>` and `</parameter>`. On the released xgrammar (0.2.7, which
vLLM 0.31 pins, and 0.2.8, which 0.32 pins), any `maxLength` on such a string puts that text on a slow path: ~78 ms
per token mask against ~0.002 ms without the bound, on the Qwen3.8 tokenizer. Served on an RTX 4090 (vLLM 0.31,
DFlash2, a ~10k-token prompt, one file-writing call with `"maxLength": 200000` on its content), decode fell from
~170 to 7.3 tok/s with the GPU idle. syv-ai/HyperQwen#379 has the measurements.

`install.sh` builds xgrammar at the commit in `PIN` and installs it over the pinned release:

- mlc-ai/xgrammar#989 (by anton-iermolenko, open): extends #955's delimiter-aware bounded body from GLM's XML format to
  every XML format, Qwen's included. This is the speed fix.
- One commit on top, anton-iermolenko/xgrammar#1: Qwen's chat template writes `<parameter=k>\n` + value +
  `\n</parameter>` and vLLM's Qwen3 parser strips one newline on each side; #989 counts both toward the bound, so a
  framed value got `maxLength - 2` characters. The commit keeps those two newlines outside the bound.

- `empty-xml-args.patch`, applied by `install.sh` on top of `PIN`: for a tool without arguments (`"properties": {}`),
  or one called with none of its optional arguments, the root XML arguments object compiled to unbounded whitespace,
  `"<function=name>\n" [ \n\r\t]* "\n</function>\n</tool_call>"`. The template's own form
  `<function=name>\n</function>` is masked, so a model that keeps choosing newlines never finishes the call: about 1
  request in 6 ran to `max_output_tokens` on an A10G under `TOOL_STRICT=parameter` (syv-ai/HyperQwen#480, diagnosis by
  younghwan91). Without braces, the empty object now takes at most 4 whitespace characters (fewer if
  `max_whitespace_cnt` is lower), so the call closes within a few tokens; vLLM's Qwen3 parser reads it as `{}`. A cap
  rather than nothing, because DeepSeek V4.1's format frames an empty body with a blank line that only this whitespace
  matches (xgrammar's `test_deepseek_v4_1_empty_arguments`). Braced (nested) empty objects keep their whitespace.
  Upstream candidate: xgrammar's acceptance tests pass, and 20 grammar-text snapshots in
  `test_structural_tag_converter.py` would need the new `empty_args_whitespace{0, 4}` rule.

- `qwen-empty-call-close.patch`, mlc-ai/xgrammar#1004 (by j45856021-dev, open; its commit 87c44dfc, the Python
  module only), applied after `empty-xml-args.patch`: the template closes a call without arguments right after the
  function's newline, `<function=name>\n</function>`, and the structural tag refused that form, so a model that
  followed the template wrote an argument instead. A tool without `parameters` (any arguments) got invented ones on
  every call: `{}` in 0 of 20 calls on Qwen3.8-27B and 20 of 20 with the patch (syv-ai/HyperQwen#563), 0 of 52 and
  52 of 52 on Qwen4 (syv-ai/HyperQwen#523). Calls without arguments then close in the template's 14 tokens; the
  whitespace stays bounded by `empty-xml-args.patch`.

Measured with both (vLLM 0.31, the same request): 158.9 tok/s at `maxLength` 200000, GPU 99%, and tool-call
arguments byte-identical to 0.2.7's. On this image (vLLM 0.32, an RTX 4090, the same request, one run per row):
181.2, 180.9 and 138.2 tok/s at `maxLength` 200000, 20000 and 2000, against 5.9, 6.9 and 7.4 on xgrammar 0.2.8, and
the same tool-call arguments on both builds.

`check.py` runs at the end of the install, CPU only: it fails on 0.2.7 and 0.2.8 (a value containing `</parameter>`
is accepted) and on #989 alone (a framed 40-character value under `maxLength` 40 is refused).

Drop this directory, the two tracks' Dockerfile steps and install lines when vLLM pins an xgrammar release that
carries #989, the framing fix, the bounded no-argument call and #1004.
