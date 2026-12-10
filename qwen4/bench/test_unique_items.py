"""Check xgrammar-unique-items on CPU: python qwen4/bench/test_unique_items.py

Needs the installed Qwen4 track, no GPU: with HQ_UNIQUE_ITEMS=1 a JSON schema whose arrays have uniqueItems counts
as one xgrammar serves (so the request does not go to guidance, which rejects Qwen4's tokenizer: HTTP 400), with a
warning that the uniqueness is not enforced; the other keywords xgrammar lacks still send a schema away; and
without the switch nothing changes.
"""
import unittest
from unittest.mock import patch

from vllm.v1.structured_output import backend_xgrammar as bx

TAGS = {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 5}
UNIQUE = dict(TAGS, uniqueItems=True)


def obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties)}


class Switch(unittest.TestCase):
    def unsupported(self, schema, on):
        with patch.object(bx, "_HQ_UNIQUE_ITEMS", on), patch.object(bx.logger, "warning_once") as warn:
            return bx.has_xgrammar_unsupported_json_features(schema), warn.call_count

    def test_off_is_vllm_as_it_was(self):
        self.assertEqual(self.unsupported(obj(tags=UNIQUE), False), (True, 0))
        self.assertEqual(self.unsupported(obj(tags=TAGS), False), (False, 0))

    def test_on_serves_unique_items_and_says_so(self):
        for schema in (UNIQUE, obj(tags=UNIQUE), obj(rows={"type": "array", "items": obj(tags=UNIQUE)}),
                       {"anyOf": [obj(tags=UNIQUE), {"type": "null"}]}):
            self.assertEqual(self.unsupported(schema, True), (False, 1), schema)

    def test_on_without_unique_items_is_silent(self):
        self.assertEqual(self.unsupported(obj(tags=TAGS), True), (False, 0))
        self.assertEqual(self.unsupported(obj(tags=dict(TAGS, uniqueItems=False)), True), (False, 0))

    def test_on_other_keywords_still_send_the_schema_away(self):
        for extra in ({"contains": {"type": "string"}}, {"minContains": 1}, {"maxContains": 2}):
            self.assertEqual(self.unsupported(obj(tags=dict(TAGS, **extra)), True), (True, 0), extra)
            self.assertEqual(self.unsupported(obj(tags=dict(UNIQUE, **extra)), True), (True, 0), extra)
        self.assertEqual(self.unsupported(obj(tags=UNIQUE, n={"type": "integer", "multipleOf": 5}), True)[0], True)


if __name__ == "__main__":
    unittest.main()
