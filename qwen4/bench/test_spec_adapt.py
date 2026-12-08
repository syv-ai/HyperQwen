"""Check spec-adapt-k's draft-count controller on CPU: python qwen4/bench/test_spec_adapt.py

Needs the installed Qwen4 track (vllm/v1/core/sched/hq_spec_adapt.py), no GPU and no model. Draft acceptance is
simulated from the per-position rates recorded on the 3090 with the MTP head (2026-12-08): of eight tokens
drafted in a step the target keeps 1.3 on prose and 4.7 on code. The scheduler sees a step's result two steps
late, as under async scheduling.
"""
import os
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.sched.hq_spec_adapt import FORGET_STEPS, SpecAdaptK, _parse, adapt_range, controller

# P(draft j accepted | draft j - 1 accepted), j = 1..8
PROSE = [0.54, 0.54, 0.63, 0.51, 0.68, 0.68, 0.53, 0.43]
CODE = [0.87, 0.89, 0.90, 0.87, 0.89, 0.85, 0.91, 0.85]
R = 0.15  # cost of one more draft token relative to a step without drafts
LAG = 2


def accepted(q, k, rng):
    a = 0
    while a < k and rng.random() < q[a]:
        a += 1
    return a


def request(q, kmax, tokens=256, fixed=None, seed=0, ctl=None, rid="a"):
    """tokens per unit of cost and the draft count of every step, for one request of `tokens` tokens"""
    rng = random.Random(seed)
    if fixed is None and ctl is None:
        ctl = SpecAdaptK(kmax, R)
    pending, counts = [], []
    made = cost = 0.0
    while made < tokens:
        k = fixed if fixed is not None else ctl.choose(kmax, [rid])
        a = accepted(q, k, rng)
        if fixed is None:
            pending.append((k, a))
            if len(pending) > LAG:
                ctl.observe(rid, *pending.pop(0))
        made += 1 + a
        cost += 1 + R * k
        counts.append(k)
    return made / cost, counts


def mean(q, kmax, runs=60, **kw):
    return sum(request(q, kmax, seed=s, **kw)[0] for s in range(runs)) / runs


def config(k=8, batch_schedule=False, dp=1, drafter=True, diffusion=False, kv_only=False):
    """what hq_spec_adapt reads of a VllmConfig"""
    spec = SimpleNamespace(uses_dynamic_speculative_decoding=lambda: batch_schedule, prefill_context_kv_only=kv_only)
    return SimpleNamespace(speculative_config=spec if drafter else None, num_speculative_tokens=k if drafter else 0,
                           model_config=SimpleNamespace(is_diffusion=diffusion),
                           parallel_config=SimpleNamespace(data_parallel_size=dp))


class SpecAdaptTest(unittest.TestCase):
    def test_follows_the_text(self):
        kmax = 8
        for q, lo, hi in ((PROSE, 1, 3), (CODE, 5, 8)):
            best = max(mean(q, kmax, fixed=k) for k in range(1, kmax + 1))
            # a request that starts knowing nothing ends within 5% of the best fixed count for its text
            self.assertGreater(mean(q, kmax), 0.95 * best)
            counts = request(q, kmax, tokens=1024)[1]
            late = counts[len(counts) // 2:]
            self.assertGreater(sum(lo <= k <= hi for k in late), 0.75 * len(late))

    def test_beats_one_count_for_both(self):
        kmax = 8
        adaptive = mean(PROSE, kmax) + mean(CODE, kmax)
        for k in range(1, kmax + 1):
            self.assertGreater(adaptive, mean(PROSE, kmax, fixed=k) + mean(CODE, kmax, fixed=k))

    def test_a_request_repeats(self):
        # what ran before does not change a request's draft counts: its steps have the same rows every time
        alone = request(PROSE, 8, seed=3)[1]
        ctl = SpecAdaptK(8, R)
        request(CODE, 8, seed=1, ctl=ctl, rid="before")
        self.assertEqual(request(PROSE, 8, seed=3, ctl=ctl, rid="after")[1], alone)

    def test_two_requests_share_a_count(self):
        ctl = SpecAdaptK(8, R)
        rng = random.Random(0)
        for _ in range(300):
            k = ctl.choose(8, ["prose", "code"])
            ctl.observe("prose", k, accepted(PROSE, k, rng))
            ctl.observe("code", k, accepted(CODE, k, rng))
        # one count for the step: the best for the sum, between what each request would draft alone
        prose, code = ctl.requests["prose"], ctl.requests["code"]
        self.assertTrue(ctl._best([prose], 1, 8) <= ctl._best([prose, code], 1, 8) <= ctl._best([code], 1, 8))
        self.assertLess(ctl._best([prose], 1, 8), ctl._best([code], 1, 8))

    def test_limits(self):
        ctl = SpecAdaptK(4, 0.15, 2)
        for _ in range(200):
            k = ctl.choose(4, ["a"])
            self.assertTrue(2 <= k <= 4)
            ctl.observe("a", k, 0)                    # nothing is ever accepted: stay at the fewest drafts
        self.assertEqual(ctl.choose(4, ["a"]), 2)
        self.assertEqual(ctl.choose(1, ["a"]), 1)     # the schedule's limit wins
        self.assertEqual(ctl.choose(0, []), 0)        # a step without requests
        ctl.observe("a", 0, 0)                        # a step without drafts says nothing
        ctl.observe("gone", 3, 3)                     # nor does a request the controller never scheduled
        self.assertEqual(SpecAdaptK(4, 0.15, 9).kmin, 4)

    def test_ended_requests_are_dropped(self):
        ctl = SpecAdaptK(8, R)
        for _ in range(40):                           # "live" is on code and has learned it
            ctl.observe("live", ctl.choose(8, ["live"]), 8)
        learned = ctl.choose(8, ["live"])
        self.assertEqual(learned, 8)
        for i in range(FORGET_STEPS - 2):             # it waits while other requests come and go
            ctl.choose(8, [f"r{i}"])
        self.assertEqual(ctl.choose(8, ["live"]), learned)   # and has kept its state
        for i in range(3 * FORGET_STEPS):
            ctl.choose(8, [f"s{i}"])
        self.assertLessEqual(len(ctl.requests), 2 * FORGET_STEPS)
        self.assertNotIn("live", ctl.requests)        # gone after FORGET_STEPS steps without it
        self.assertLess(ctl.choose(8, ["live"]), learned)    # it starts again like any request

    def test_spec(self):
        self.assertEqual(_parse("0.15", 8), (0.15, 1, 0.1))
        self.assertEqual(_parse(" 0.2:3:0.25 ", 8), (0.2, 3, 0.25))
        self.assertEqual(_parse("0.2:9", 8), (0.2, 8, 0.1))   # kmin is at most the drafter's count
        self.assertEqual(_parse("0.2::0.5", 8), (0.2, 1, 0.5))
        for off in ("", "  ", "0", "0.0", "00", " 0 ", "0:2"):
            self.assertIsNone(_parse(off, 8))
        for bad in ("x", "-0.1", "inf", "nan", "1e999", ":2", "0.15:0", "0.15:1.5", "0.15:1:0", "0.15:1:2",
                    "0.15:1:0.1:16"):
            with self.assertRaises(ValueError):
                _parse(bad, 8)

    def test_range(self):
        with patch.dict(os.environ, {"HQ_SPEC_ADAPT": "0"}):
            self.assertIsNone(adapt_range(config(6)))
            self.assertIsNone(controller(config(6)))
        with patch.dict(os.environ):
            os.environ.pop("HQ_SPEC_ADAPT", None)
            self.assertIsNone(adapt_range(config(6)))
        with patch.dict(os.environ, {"HQ_SPEC_ADAPT": "0.15"}):
            self.assertEqual(list(adapt_range(config(6))), [1, 2, 3, 4, 5, 6])
            ctl = controller(config(6))
            self.assertEqual((ctl.kmax, ctl.r, ctl.kmin, ctl.alpha), (6, 0.15, 1, 0.1))
            # nothing to adapt: one draft token, no drafter, no drafts to verify, a diffusion model
            for off in (config(1), config(drafter=False), config(kv_only=True), config(diffusion=True)):
                self.assertIsNone(adapt_range(off))
                self.assertIsNone(controller(off))
            # refused: a schedule by batch size sets the count too, and data-parallel ranks have to agree on it
            for refused in (config(batch_schedule=True), config(dp=2)):
                with self.assertRaises(ValueError):
                    adapt_range(refused)
                with self.assertRaises(ValueError):
                    controller(refused)
        with patch.dict(os.environ, {"HQ_SPEC_ADAPT": "0.15:2"}):
            self.assertEqual(list(adapt_range(config(4))), [2, 3, 4])
        with patch.dict(os.environ, {"HQ_SPEC_ADAPT": "fast"}):
            with self.assertRaises(ValueError):
                adapt_range(config(4))
            self.assertIsNone(adapt_range(config(drafter=False)))   # without a drafter nothing reads it


if __name__ == "__main__":
    unittest.main()
