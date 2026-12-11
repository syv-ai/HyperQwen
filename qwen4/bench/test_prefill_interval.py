"""Check prefill-interval-chunks on CPU: VLLM_TESTS=<vllm checkout> python qwen4/bench/test_prefill_interval.py

`--prefill-schedule-interval N` (MODE=conc passes 4) reads new prompts only in every Nth step while a request
decodes. On a step the interval defers (`throttle_prefills`):
  - a new prompt that fits in the step waits for the next step that is not deferred (vLLM's rule, unchanged),
  - a prompt that is longer than the step starts at once, behind the prompts that arrived before it,
  - a prompt that is being read in chunks keeps reading, and a new prompt is admitted next to its chunk,
  - once that prompt is read, new prompts wait again.
With HQ_PREFILL_DEFER_CHUNKS=1 the long prompt and its chunks wait too, as in vLLM.

Needs the installed Qwen4 track and vLLM's own scheduler test helpers, tests/v1/core/utils.py of the checkout the
series is cut against (they are not in the wheel): VLLM_TESTS is the directory that holds `tests/`. Without it
the tests are skipped. The helpers fetch the config of facebook/opt-125m once. No GPU.
"""
import os
import sys
import unittest
from unittest.mock import patch

if os.environ.get("VLLM_TESTS"):
    sys.path.insert(0, os.environ["VLLM_TESTS"])
try:
    from tests.v1.core.utils import create_requests, create_scheduler
except Exception as e:   # no checkout given, or not the one the series is cut against
    create_requests = create_scheduler = None
    WHY = f"vLLM's scheduler test helpers are not importable ({type(e).__name__}: {e}): set VLLM_TESTS"
else:
    WHY = ""

from vllm.v1.core.sched import scheduler as sched_mod
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def ran(*pairs):
    """The model's answer to a step: (request id, sampled tokens) for each request in it."""
    return ModelRunnerOutput(req_ids=[i for i, _ in pairs], sampled_token_ids=[t for _, t in pairs],
                             logprobs=None, prompt_logprobs_dict={}, pooler_output=[])


def new(scheduler, rid, tokens):
    (r,) = create_requests(num_requests=1, num_tokens=tokens, req_ids=[rid], max_tokens=64)
    scheduler.add_request(r)
    return r


def a_decoding_request(scheduler):
    new(scheduler, "run0", 8)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens["run0"] == 8
    scheduler.update_from_output(out, ran(("run0", [0])))
    assert len(scheduler.running) == 1


def a_prompt_in_chunks(scheduler):
    """100 tokens with 64 a step: 63 next to run0's decode row, 37 left."""
    long0 = new(scheduler, "long0", 100)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"run0": 1, "long0": 63}
    assert long0.is_prefill_chunk
    scheduler.update_from_output(out, ran(("run0", [0]), ("long0", [])))
    return long0


def scheduler_of_64():
    return create_scheduler(max_num_seqs=16, max_num_batched_tokens=64)


def under_both_rules(test):
    """Runs the test with the new rule (defer_chunks False) and with vLLM's (True)."""
    def run(self):
        for defer_chunks in (False, True):
            with self.subTest(HQ_PREFILL_DEFER_CHUNKS=int(defer_chunks)), \
                    patch.object(sched_mod, "_HQ_PREFILL_DEFER_CHUNKS", defer_chunks):
                test(self, defer_chunks)
    return run


@unittest.skipIf(create_scheduler is None, WHY)
class PrefillInterval(unittest.TestCase):
    def test_the_switch_follows_the_variable(self):
        self.assertEqual(sched_mod._HQ_PREFILL_DEFER_CHUNKS, os.environ.get("HQ_PREFILL_DEFER_CHUNKS", "0") == "1")

    @under_both_rules
    def test_a_new_prompt_waits_while_a_request_decodes(self, defer_chunks):
        s = scheduler_of_64()
        a_decoding_request(s)
        new0 = new(s, "new0", 8)
        out = s.schedule(throttle_prefills=True)
        self.assertEqual(out.num_scheduled_tokens, {"run0": 1})
        self.assertEqual(new0.status, RequestStatus.WAITING)
        s.update_from_output(out, ran(("run0", [0])))
        self.assertEqual(s.schedule().num_scheduled_tokens, {"run0": 1, "new0": 8})

    @under_both_rules
    def test_a_prompt_longer_than_the_step_starts_at_once(self, defer_chunks):
        s = scheduler_of_64()
        a_decoding_request(s)
        long0 = new(s, "long0", 100)
        out = s.schedule(throttle_prefills=True)
        if defer_chunks:
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1})
            self.assertEqual(long0.status, RequestStatus.WAITING)
        else:
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1, "long0": 63})
            self.assertTrue(long0.is_prefill_chunk)

    def test_the_step_is_what_the_decoding_requests_leave_of_it(self):
        # 64 tokens a step and one decode row: 63 tokens fit and wait, 64 are a prompt in chunks
        for tokens, scheduled in ((63, {"run0": 1}), (64, {"run0": 1, "new0": 63})):
            with self.subTest(tokens=tokens), patch.object(sched_mod, "_HQ_PREFILL_DEFER_CHUNKS", False):
                s = scheduler_of_64()
                a_decoding_request(s)
                new(s, "new0", tokens)
                self.assertEqual(s.schedule(throttle_prefills=True).num_scheduled_tokens, scheduled)

    def test_a_long_prompt_does_not_pass_a_short_one(self):
        with patch.object(sched_mod, "_HQ_PREFILL_DEFER_CHUNKS", False):
            s = scheduler_of_64()
            a_decoding_request(s)
            new(s, "short0", 8)
            new(s, "long0", 100)
            out = s.schedule(throttle_prefills=True)
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1})
            s.update_from_output(out, ran(("run0", [0])))
            self.assertEqual(s.schedule().num_scheduled_tokens, {"run0": 1, "short0": 8, "long0": 55})

    def test_a_short_prompt_behind_a_long_one_goes_with_its_chunks(self):
        with patch.object(sched_mod, "_HQ_PREFILL_DEFER_CHUNKS", False):
            s = scheduler_of_64()
            a_decoding_request(s)
            new(s, "long0", 100)
            short0 = new(s, "short0", 8)
            out = s.schedule(throttle_prefills=True)   # the long prompt takes the step
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1, "long0": 63})
            self.assertEqual(short0.status, RequestStatus.WAITING)
            s.update_from_output(out, ran(("run0", [0]), ("long0", [])))
            out = s.schedule(throttle_prefills=True)
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1, "long0": 37, "short0": 8})

    @under_both_rules
    def test_a_prompt_in_chunks_keeps_reading(self, defer_chunks):
        s = scheduler_of_64()
        a_decoding_request(s)
        long0 = a_prompt_in_chunks(s)
        out = s.schedule(throttle_prefills=True)
        if defer_chunks:
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1})
            self.assertTrue(long0.is_prefill_chunk)
        else:
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1, "long0": 37})
            self.assertFalse(long0.is_prefill_chunk)

    @under_both_rules
    def test_a_new_prompt_is_admitted_next_to_a_chunk(self, defer_chunks):
        s = scheduler_of_64()
        a_decoding_request(s)
        a_prompt_in_chunks(s)
        new0 = new(s, "new0", 8)
        out = s.schedule(throttle_prefills=True)
        if defer_chunks:
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1})
            self.assertEqual(new0.status, RequestStatus.WAITING)
        else:
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1, "long0": 37, "new0": 8})

    def test_new_prompts_wait_again_once_the_prompt_is_read(self):
        with patch.object(sched_mod, "_HQ_PREFILL_DEFER_CHUNKS", False):
            s = scheduler_of_64()
            a_decoding_request(s)
            a_prompt_in_chunks(s)
            out = s.schedule(throttle_prefills=True)   # the rest of long0, in a step the interval defers
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1, "long0": 37})
            s.update_from_output(out, ran(("run0", [0]), ("long0", [0])))
            new0 = new(s, "new0", 8)
            out = s.schedule(throttle_prefills=True)
            self.assertEqual(out.num_scheduled_tokens, {"run0": 1, "long0": 1})
            self.assertEqual(new0.status, RequestStatus.WAITING)
            s.update_from_output(out, ran(("run0", [0]), ("long0", [0])))
            self.assertEqual(s.schedule().num_scheduled_tokens, {"run0": 1, "long0": 1, "new0": 8})

    @under_both_rules
    def test_without_the_interval_nothing_changes(self, defer_chunks):
        s = scheduler_of_64()
        a_decoding_request(s)
        a_prompt_in_chunks(s)
        new(s, "new0", 8)
        self.assertEqual(s.schedule().num_scheduled_tokens, {"run0": 1, "long0": 37, "new0": 8})

    @under_both_rules
    def test_a_prompt_alone_is_read_at_once(self, defer_chunks):
        s = scheduler_of_64()
        new(s, "alone", 100)
        out = s.schedule(throttle_prefills=True)
        self.assertEqual(out.num_scheduled_tokens, {"alone": 64})
        s.update_from_output(out, ran(("alone", [])))
        self.assertEqual(s.schedule(throttle_prefills=True).num_scheduled_tokens, {"alone": 36})


if __name__ == "__main__":
    unittest.main()
