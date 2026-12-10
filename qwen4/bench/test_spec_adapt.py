"""Check spec-adapt-k's draft-count controller on CPU: python qwen4/bench/test_spec_adapt.py

Needs the installed Qwen4 track (vllm/v1/core/sched/hq_spec_adapt.py), no GPU and no model. Draft acceptance is
simulated from the per-position rates recorded on the 3090 with the MTP head (2026-12-08): of eight tokens
drafted in a step the target keeps 1.3 on prose and 4.7 on code. The scheduler sees a step's result two steps
late, as under async scheduling.

spec-lookup's part of the controller is checked the same way: HQ_SPEC_LOOKUP's three fields, how a request's
text is followed (on a source, off it at an edit, back on it a few tokens later), which steps get more draft
rows, and what those rows yield on texts that are copied whole, with an edit every 400, 120, 60 and 30 tokens,
and not at all.
"""
import os
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from array import array

import numpy as np

from vllm.v1.core.sched.hq_spec_adapt import (FAR, FORGET_STEPS, HELD, LOCAL, NEED_MAX, PATIENCE, REACH, ROW,
                                              ROW_FAR, WINDOW, SpecAdaptK, _parse, _Text, adapt_range, controller,
                                              drafter_tokens, local_repeat, lookup_params)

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


# spec-lookup. DFlash2's numbers: seven drafts a step, a verify row 0.065 of a step without drafts, and on a long
# file the target keeps about three of its drafts (per-position rate 0.75).
KD, LOW, ROWS, MATCH, RD, QD = 7, 24, 48, 16, 0.065, [0.75] * 7
LEVELS = (LOW, ROWS)


def asked(tokens, prompt=None, temperature=0.0, computed=None):
    """what the controller reads of a scheduler's request: its text, of which the first `prompt` tokens are the
    prompt (all of it when not given), and of which it has computed `computed` (the prompt when not given)"""
    prompt = len(tokens) if prompt is None else prompt
    return SimpleNamespace(_all_token_ids=list(tokens), num_prompt_tokens=prompt, sampling_params=SimpleNamespace(
        temperature=temperature), num_computed_tokens=prompt if computed is None else computed)


def copy_request(stretch, levels, tokens=3000, edit=2, seed=0):
    """Tokens per unit of cost for a request that sends back a document of distinct tokens, with `edit` tokens of
    its own in place of the document's after every `stretch` copied ones (None: a plain copy; 0: nothing is
    copied). The worker drafts the document's next tokens where the text repeats (MATCH tokens anywhere, or LOCAL
    near the place it had reached), else the drafter's and the last token behind them; the scheduler sees the
    text and a step's acceptance LAG steps late. `levels` empty: the drafter's count in every step."""
    rng = random.Random(seed)
    doc = list(range(1000, 1000 + 2 * tokens))
    answer, src, fresh = [], 0, 500000
    while len(answer) < tokens:
        if stretch == 0:
            answer.append(fresh); fresh += 1
            continue
        n = tokens if stretch is None else stretch
        answer += doc[src:src + n]; src += n + edit
        answer += range(fresh, fresh + edit); fresh += edit
    answer = answer[:tokens]
    text = doc + [7, 8, 9]                       # the prompt: the document and an instruction
    prompt = len(text)
    grams = {tuple(text[i - MATCH:i]): i for i in range(MATCH, len(text) + 1)}
    at = place = None                            # where the text goes on; the last such place and the length then
    ctl = SpecAdaptK(KD, RD, levels=levels, match=MATCH)
    seen = asked(text, prompt)
    lag, pending, drafts = [], [], []
    made, cost = 0, 0.0
    while made < tokens:
        k = ctl.choose(ctl.most, ["a"], {"a": seen})
        a = 0                                    # the drafts made at the end of the last step
        while a < len(drafts) and made + a < tokens and drafts[a] == answer[made + a]:
            a += 1
        rows = len(drafts)
        cost += 1 + RD * min(rows, KD) + ROW * max(min(rows, FAR) - KD, 0) + ROW_FAR * max(rows - FAR, 0)
        if drafts:
            pending.append((len(drafts), a))
        for t in answer[made:made + a + 1]:
            text.append(t)
            grams_at = grams.get(tuple(text[-MATCH:]))
            grams[tuple(text[-MATCH:])] = len(text)
        made += a + 1
        # this step's drafts for the next one: the text's own where it repeats, else the drafter's
        at = grams_at
        if at is None and place is not None and len(text) - place[1] <= REACH:
            at = local_repeat(np.array(text), len(text), place[0] + len(text) - place[1])[1] or None
        if at is not None:
            place = (at, len(text))
            drafts = text[at:at + k]
        else:
            kd = min(k, KD)
            good = accepted(QD, kd, rng)
            drafts = [answer[made + j] if j < good and made + j < tokens else -2 for j in range(kd)] + [-1] * (k - kd)
        lag.append(len(text))
        if len(lag) > LAG:
            del seen._all_token_ids[:]
            seen._all_token_ids.extend(text[:lag.pop(0)])
        if len(pending) > LAG:
            ctl.observe("a", *pending.pop(0))
    return made / cost


class SpecLookupTest(unittest.TestCase):
    def test_spec(self):
        with patch.dict(os.environ):
            for off in (None, "", " ", "0", "0:7", "0:7:24"):
                os.environ.pop("HQ_SPEC_LOOKUP", None)
                if off is not None:
                    os.environ["HQ_SPEC_LOOKUP"] = off
                self.assertIsNone(lookup_params(8))
            for spec, kmax, want in (
                ("16", 8, (16, 8, ())),                      # the drafter drafts every token of a step
                ("16:7", 24, (16, 7, (24,))),                # the steps of a request that repeats have 24 rows
                ("16:30", 24, (16, 24, ())),
                (" 16:7:24 ", 48, (16, 7, (24, 48))),        # or 24, or 48
                ("16:8:16,32,24", 48, (16, 8, (16, 24, 32, 48))),
                ("20:7:5,7,24,48,60", 48, (20, 7, (24, 48))),    # the counts between the drafter's and the most
                ("32::24", 48, (32, 48, ())),
                ("1:1:", 8, (1, 1, (8,))),
            ):
                os.environ["HQ_SPEC_LOOKUP"] = spec
                self.assertEqual(lookup_params(kmax), want, spec)
            for bad in ("on", "-1", "33", "1.5", "16:0", "16:7:0", "16:7:x", "16:7:24:1", ":7", "16:7:2.5"):
                os.environ["HQ_SPEC_LOOKUP"] = bad
                with self.assertRaises(ValueError, msg=bad):
                    lookup_params(8)

    def test_range(self):
        with patch.dict(os.environ, {"HQ_SPEC_ADAPT": "0.065", "HQ_SPEC_LOOKUP": "16:7:24"}):
            self.assertEqual(adapt_range(config(48)), [1, 2, 3, 4, 5, 6, 7, 24, 48])
            self.assertEqual(drafter_tokens(config(48)), 7)
            ctl = controller(config(48))
            self.assertEqual((ctl.kmax, ctl.levels, ctl.most, ctl.match), (7, (24, 48), 48, 16))
            self.assertFalse(ctl.greedy)
            sampled = config(48)
            sampled.speculative_config.draft_sample_method = "probabilistic"
            self.assertTrue(controller(sampled).greedy)   # drafts that carry probabilities
            self.assertEqual(adapt_range(config(24)), [1, 2, 3, 4, 5, 6, 7, 24])
            # a drafter that drafts every token of a step: the count is the drafter's as before
            self.assertEqual(adapt_range(config(7)), [1, 2, 3, 4, 5, 6, 7])
            ctl = controller(config(7))
            self.assertEqual((ctl.kmax, ctl.levels, ctl.most, ctl.match), (7, (), 7, 0))
        with patch.dict(os.environ, {"HQ_SPEC_ADAPT": "0.065", "HQ_SPEC_LOOKUP": "16"}):
            self.assertEqual(adapt_range(config(8)), [1, 2, 3, 4, 5, 6, 7, 8])
            self.assertEqual(drafter_tokens(config(8)), 8)
        with patch.dict(os.environ, {"HQ_SPEC_ADAPT": "0", "HQ_SPEC_LOOKUP": "16:7:24"}):
            self.assertIsNone(adapt_range(config(48)))       # a fixed count: the drafter drafts all of it
            self.assertEqual(drafter_tokens(config(48)), 48)
        # counts that are not above the drafter's are not levels, and without a threshold there are none
        self.assertEqual(SpecAdaptK(KD, RD, levels=(48, 5, 24, 7), match=MATCH).levels, (24, 48))
        self.assertEqual(SpecAdaptK(KD, RD, levels=(24, 48), match=0).levels, ())

    def test_near(self):
        rng = random.Random(0)
        doc = rng.sample(range(1000, 60000), 600)
        four = [1, 2, 3, 4]
        doc[200:204], doc[210:214] = four, four
        tail = [5, 6] + four
        for kind in (np.int32, np.int64):
            kind = lambda t, kind=kind: np.array(t, dtype=kind)
            text = kind(doc + tail)
            n = len(doc) + 6
            self.assertEqual(local_repeat(text, n, 207), (4, 204))    # of two equal repeats, the nearer one
            self.assertEqual(local_repeat(text, n, 209), (4, 214))    # at the same distance, the later one
            self.assertEqual(local_repeat(text, n, 204 + WINDOW), (4, 214))
            self.assertEqual(local_repeat(text, n, 214 + WINDOW), (4, 214))
            self.assertEqual(local_repeat(text, n, 215 + WINDOW), (0, 0))   # out of the window
            self.assertEqual(local_repeat(text, n, 204 - WINDOW), (4, 204))
            self.assertEqual(local_repeat(text, n, 203 - WINDOW), (0, 0))
            self.assertEqual(local_repeat(text, n, 207, least=5), (0, 0))
            self.assertEqual(local_repeat(text, n - 1, 207), (0, 0))        # three tokens repeat: too few
            longer = kind(doc + doc[195:200] + four)                        # a longer repeat wins over a nearer one
            self.assertEqual(local_repeat(longer, len(doc) + 9, 213), (9, 204))
            self.assertEqual(local_repeat(kind(four + four), 8, 4), (4, 4))  # the first tokens of a text
            self.assertEqual(local_repeat(kind(four), 4, 2), (0, 0))         # nothing earlier than the text itself
        self.assertEqual(LOCAL, 4)

    def test_text(self):
        rng = random.Random(0)
        doc = rng.sample(range(1000, 60000), 900)
        for kind in (list, lambda t: array("i", t)):
            t = _Text(MATCH, 2 * ROWS)
            text = doc + [7, 8, 9]
            t.update(kind(text))
            self.assertEqual((t.n, t.src, t.run), (903, -1, 0))
            for i in range(100, 100 + 15):                       # fifteen tokens of the document: not yet
                text.append(doc[i])
                t.update(kind(text))
            self.assertEqual((t.src, t.run), (-1, 0))
            text.append(doc[115])                                 # the sixteenth
            t.update(kind(text))
            self.assertEqual((t.src, t.run, t.copied), (116, MATCH, 0))
            text += doc[116:140]                                  # a step of 24 more
            t.update(kind(text))
            self.assertEqual((t.src, t.run, t.copied, t.gap), (140, 40, 24, 0.0))
            t.update(kind(text))                                  # nothing new: no change
            self.assertEqual((t.src, t.run), (140, 40))
            text += doc[140:150] + [5]                            # a token of its own in place of doc[150]
            t.update(kind(text))
            self.assertEqual((t.src, t.run, t.lost_at, t.lost_src, t.gap), (-1, 0, len(text) - 1, 150, 50.0))
            text += doc[151:154]                                  # three tokens of the document again: too few
            t.update(kind(text))
            self.assertEqual((t.src, t.resyncs), (-1, 0))
            text.append(doc[154])                                 # four: back on its source
            t.update(kind(text))
            self.assertEqual((t.src, t.run, t.lost_at, t.resyncs, t.copied), (155, 4, -1, 1, 34))
            text += doc[155:165] + [5, 6, 4] + doc[165:170]       # three tokens put in, then five of the document
            t.update(kind(text))
            self.assertEqual((t.src, t.run, t.resyncs, t.gap), (170, 5, 2, 0.5 * (50 + 14)))
            text += doc[170:180] + doc[190:196]                   # ten tokens left out
            t.update(kind(text))
            self.assertEqual((t.src, t.run, t.resyncs), (196, 6, 3))
            self.assertEqual(t.gap, 0.5 * (32.0 + 15))
            text += doc[196:260]
            t.update(kind(text))
            self.assertEqual(t.copied, 118)
            # tokens of its own until the break is out of reach: the copy is over, and it paid (2 * 48 tokens)
            text += list(range(100, 100 + REACH + 1))
            t.update(kind(text))
            self.assertEqual((t.src, t.lost_at, t.resyncs, t.copied, t.need), (-1, -1, 0, 0, MATCH))
            # a copy that ends early did not pay: the next source has to hold for 32 tokens, then 64
            for at, need in ((300, 2 * MATCH), (400, 4 * MATCH)):
                text += doc[at:at + MATCH + 4]
                t.update(kind(text))
                self.assertEqual((t.src, t.run, t.copied), (at + MATCH + 4, MATCH, 0))    # found at its last token
                text += doc[at + MATCH + 4:at + 60]
                t.update(kind(text))
                self.assertEqual(t.copied, 40)
                text += list(range(at, at + REACH + 1))
                t.update(kind(text))
                self.assertEqual((t.src, t.need), (-1, need))
            text += doc[500:500 + MATCH]                          # one that pays: back to the start
            t.update(kind(text))
            text += doc[500 + MATCH:620]
            t.update(kind(text))
            text += list(range(500, 500 + REACH + 1))
            t.update(kind(text))
            self.assertEqual((t.src, t.need), (-1, MATCH))
            t.update(kind(text[:50]))                             # another text under the same id: start over
            self.assertEqual((t.n, t.src, t.run, t.lost_at), (50, -1, 0, -1))
        t = _Text(MATCH, 2 * ROWS)                                # `need` stops doubling
        for _ in range(12):
            t.need = min(2 * t.need, NEED_MAX)
        self.assertEqual(t.need, NEED_MAX)
        t = _Text(MATCH, 2 * ROWS)                                # a text with a period repeats itself
        text = [11, 12, 13] * 7
        t.update(text)
        self.assertEqual((t.src, t.run), (18, MATCH))             # the latest earlier occurrence: three back
        t.update(text + [11, 12, 13] * 11)
        self.assertEqual((t.src, t.run), (51, MATCH + 33))
        t = _Text(MATCH, 2 * ROWS)                                # more tokens than the first buffer holds
        big = rng.sample(range(1000, 200000), 9000)
        t.update(big + big[4000:4040])
        self.assertEqual((t.n, t.src, t.run), (9040, 4040, MATCH))
        # a break seen together with the tokens behind it: the request is back on its source in the same call
        t = _Text(MATCH, 2 * ROWS)
        t.update(doc + doc[100:140])
        t.update(doc + doc[100:140] + doc[140:150] + [5] + doc[151:160])
        self.assertEqual((t.src, t.run, t.resyncs, t.gap), (160, 9, 1, 26.0))

    def test_two_places(self):
        """Right behind an edit the text's last tokens also stand where the same edit was made before."""
        rng = random.Random(1)
        doc = rng.sample(range(1000, 60000), 400)
        head, tail_a, tail_b = doc[:20], doc[100:160], doc[200:260]
        body, other = doc[20:50], doc[50:80]
        old, new = 5, 6
        for second, held in ((body, 3), (other, 14)):
            # two records with `old` in them, and the answer: the first with `new` for `old`, then the second
            # as far as its `old`
            prompt = doc[300:400] + head + [old] + body + tail_a + [7] + head + [old] + second + tail_b + [8, 9]
            b_old = 100 + 112 + 20
            copy_new = len(prompt) + 20      # the answer's `new`
            t = _Text(MATCH, 2 * ROWS)
            text = prompt + head + [new] + body + tail_a + [7]
            t.update(text)
            self.assertEqual(t.src, b_old - 20)                   # on the second record
            text += head
            t.update(text)
            self.assertEqual((t.src, t.run), (b_old, MATCH + 20))
            text += [new]                                         # the edit; the answer has made it before
            t.update(text)
            lost_at = len(text) - 1
            self.assertEqual((t.src, t.lost_at, t.lost_src, t.resyncs), (-1, lost_at, b_old, 0))
            text += body[:held]                                   # which is where these tokens stand too
            t.update(text)
            self.assertEqual((t.src, t.lost_at, t.resyncs), (-1, lost_at, 0))
            text.append(body[held])
            t.update(text)
            if second is body:   # the fourth token of the record: back on the place it was following
                self.assertEqual((t.src, t.run, t.resyncs), (b_old + 5, 4, 1))
            else:                # the answer goes on like its first record: that place, sixteen tokens on
                self.assertEqual((t.src, t.run, t.resyncs), (copy_new + 16, MATCH, 1))
        # a place near the one the text was following counts at once (a threshold below LOCAL: the search
        # near the place needs LOCAL tokens)
        for between, held in ((20, False), (60, True)):
            source = doc[:20] + [old] + doc[100:100 + between] + [9] + doc[18:20] + [new] + doc[200:210] + [8, 9]
            there = 20 + 1 + between + 1 + 2 + 1     # behind that `new`: 24 or 64 tokens from doc[20]'s place
            t = _Text(3, 2 * ROWS)
            text = source + doc[:20]
            t.update(text)
            self.assertEqual(t.src, 20)
            text += [new]
            t.update(text)
            self.assertEqual((t.src, t.resyncs), (-1, 0) if held else (there, 1))
            text += doc[200:202]                                  # three tokens since the break
            t.update(text)
            self.assertEqual((t.src, t.resyncs), (there + 2, 1))

    def test_count(self):
        doc = random.Random(1).sample(range(1000, 60000), 900)
        prompt = len(doc) + 3
        ctl = SpecAdaptK(KD, RD, levels=LEVELS, match=MATCH)
        a = asked(doc + [7, 8, 9] + doc[:15], prompt)
        b = asked(doc + [7, 8, 9, 10, 11], prompt)
        reqs = {"a": a, "b": b}
        self.assertLessEqual(ctl.choose(ROWS, ["a"], reqs), KD)           # 15 tokens repeated
        a._all_token_ids.append(doc[15])
        self.assertEqual(ctl.choose(ROWS, ["a"], reqs), ROWS)             # 16: the most rows, until a break says less
        self.assertEqual(ctl.requests["a"].sent, (ctl.requests["a"].sent[0], ROWS))
        self.assertLessEqual(ctl.choose(ROWS, ["b", "a"], reqs), KD)      # a step has them when all its requests want them
        self.assertLessEqual(ctl.choose(ROWS, ["a", "b"], reqs), KD)
        self.assertLessEqual(ctl.choose(ROWS, ["b"], reqs), KD)
        ctl.choose(KD, ["a"], reqs)                                       # (two steps of the drafter's count)
        self.assertLessEqual(ctl.choose(KD, ["a"], reqs), KD)             # the schedule's limit wins
        self.assertEqual(ctl.choose(LOW, ["a"], reqs), LOW)               # also between the counts
        self.assertLessEqual(ctl.choose(ROWS, ["a"]), KD)                 # without the requests nothing is known
        self.assertLessEqual(ctl.choose(ROWS, ["gone"], reqs), KD)        # nor of a request that is not among them
        ctl.observe("a", ROWS, ROWS)                                      # a step of many rows counts as the drafter's most
        ctl.observe("a", ROWS, 3)
        self.assertEqual(max(ctl.requests["a"].n), 2)
        # a request that reads its prompt is not asked: it drafts nothing in this step
        c = asked(doc, len(doc), computed=100)
        reqs["c"] = c
        ctl = SpecAdaptK(KD, RD, levels=LEVELS, match=MATCH)
        self.assertEqual(ctl.choose(ROWS, ["c", "a"], reqs), ROWS)
        self.assertLessEqual(ctl.choose(ROWS, ["c"], reqs), KD)
        self.assertIsNone(ctl.requests["c"].text)
        # two requests on their sources share the many rows
        d = asked(doc + [7, 8, 9] + doc[300:340], prompt)
        reqs["d"] = d
        ctl = SpecAdaptK(KD, RD, levels=LEVELS, match=MATCH)
        self.assertEqual(ctl.choose(ROWS, ["a", "d"], reqs), ROWS)
        # the run broke, for a request that has not come back to its source before: the drafter's count
        a._all_token_ids.append(5)
        ctl = SpecAdaptK(KD, RD, levels=LEVELS, match=MATCH)
        ctl.choose(ROWS, ["a"], asked_before := {"a": asked(a._all_token_ids[:-1], prompt)})
        self.assertLessEqual(ctl.choose(ROWS, ["a"], reqs), KD)
        # without levels (the drafter drafts every token of a step) no request is looked at
        plain = SpecAdaptK(KD, RD, levels=(KD,), match=MATCH)
        self.assertEqual((plain.levels, plain.most), ((), KD))
        self.assertLessEqual(plain.choose(KD, ["a"], {"a": None}), KD)

    def test_rows_follow_the_runs(self):
        doc = random.Random(4).sample(range(1000, 60000), 2000)
        prompt = len(doc) + 3

        def steps(tail, prompt=prompt, sent=(KD, KD), kept=KD):
            """the count for a request whose text the scheduler saw grow step by step to the prompt and `tail`,
            and whose steps kept `kept` of the drafter's count (all of it, as a copy does)"""
            ctl = SpecAdaptK(KD, RD, levels=LEVELS, match=MATCH)
            r = asked(doc + [7, 8, 9], prompt)
            count = ctl.choose(ROWS, ["a"], {"a": r})
            for piece in tail:
                r._all_token_ids.extend(piece)
                ctl.requests["a"].sent = sent
                ctl.observe("a", KD, kept)
                count = ctl.choose(ROWS, ["a"], {"a": r})
            return count, ctl.requests["a"].text

        # runs of 30 tokens between two edits: the smaller count (a step of 48 rows would keep half of them)
        tail = [doc[0:16]]
        for i in range(1, 6):
            tail += [doc[30 * i - 14:30 * i] + [5], doc[30 * i + 1:30 * i + 16]]
        count, t = steps(tail)
        self.assertEqual((count, t.resyncs), (LOW, 5))
        self.assertTrue(25 < t.gap < 31, t.gap)
        # runs of 200: the most
        tail = [doc[0:16]]
        for i in range(1, 4):
            tail += [doc[200 * i - 184:200 * i] + [5], doc[200 * i + 1:200 * i + 16]]
        self.assertEqual(steps(tail)[0], ROWS)
        # runs of 7: the rows behind the drafter's would hold a token or two, so the drafter's count
        tail = [doc[0:16]]
        for i in range(2, 12):
            tail += [[5] + doc[8 * i + 1:8 * i + 8]]
        count, t = steps(tail)
        self.assertLessEqual(count, KD)
        self.assertTrue(t.src == 96 and t.resyncs == 10 and t.gap < 7.1, (t.src, t.resyncs, t.gap))
        # right after a break, a request that came back to its source before keeps the smaller count for PATIENCE
        # tokens: the worker drafts the drafter's tokens and the text behind them
        once = [doc[0:16], doc[16:100] + [5], doc[101:140], doc[140:150] + [5]]
        self.assertEqual(steps(once)[0], LOW)
        self.assertEqual(steps(once + [[6] * (PATIENCE - 1)])[0], LOW)
        self.assertLessEqual(steps(once + [[6] * PATIENCE])[0], KD)
        self.assertLessEqual(steps([doc[0:16], doc[16:100] + [5]])[0], KD)   # not one that never came back
        # nor one whose steps keep half of the drafter's count: the rows behind it are not reached. Lines that
        # resemble each other give such breaks and such places, and are no copy
        self.assertLessEqual(steps(once, kept=KD // 2)[0], KD)
        self.assertLessEqual(steps(once[:3], kept=KD // 2)[0], KD)            # also back on its source
        self.assertEqual(steps(once[:3])[0], ROWS)
        self.assertEqual(steps([doc[0:16], doc[16:100]], kept=KD // 2)[0], ROWS)   # a first source is taken as before
        # a repeat that is no copy: its 16 tokens stood earlier, the text went elsewhere, and four tokens repeat
        # near that place, as they do in any text with a pattern. The drafter's count, until the request has
        # followed that source for HELD tokens: then it is a copy that went on after an edit
        stray = [doc[0:16], [5, 6, 4], doc[20:24]]
        count, t = steps(stray)
        self.assertLessEqual(count, KD)
        self.assertEqual((t.src, t.resyncs, t.copied), (24, 1, 0))
        self.assertLessEqual(steps(stray + [doc[24:30] + [5]])[0], KD)        # nor right after its next break
        count, t = steps(stray + [doc[24:23 + HELD]])
        self.assertLessEqual(count, KD)
        self.assertEqual(t.copied, HELD - 1)
        count, t = steps(stray + [doc[24:24 + HELD]])
        self.assertEqual((count, t.copied), (LOW, HELD))
        self.assertEqual(steps(stray + [doc[24:24 + HELD] + [5]])[0], LOW)
        # a source in the prompt ends with it: the rows of a step end there, given what the two steps in flight
        # may have kept
        end = 2000
        for left, sent, want in ((200, (KD, KD), ROWS), (200, (ROWS, ROWS), ROWS), (152, (ROWS, ROWS), ROWS),
                                 (130, (ROWS, ROWS), LOW), (106, (ROWS, ROWS), LOW), (103, (ROWS, ROWS), 0),
                                 (60, (KD, KD), ROWS), (40, (KD, KD), LOW), (24, (KD, KD), LOW), (21, (KD, KD), 0)):
            count = steps([doc[end - left - 16:end - left]], sent=sent)[0]
            self.assertTrue(count == want or (want == 0 and count <= KD), (left, sent, count))
        # a source in the answer has no such end: a text that repeats what it wrote
        own = list(range(70000, 70040))
        count, t = steps([own, own, own[:30]], sent=(ROWS, ROWS))
        self.assertEqual((count, t.src, t.run), (ROWS, prompt + 70, MATCH + 30))

    def test_sampled_requests(self):
        doc = random.Random(2).sample(range(1000, 60000), 400)

        def request(temperature):
            r = asked(doc + [7, 8, 9] + doc[:60], len(doc) + 3, temperature)
            if temperature is None:
                r.sampling_params = None
            return r

        reqs = {"g": request(0.0), "s": request(0.7), "p": request(None)}
        # a drafter whose drafts carry probabilities: the count goes up in a step whose requests are all greedy
        # (a sampled request has no probabilities for the slots behind the drafter's)
        ctl = SpecAdaptK(KD, RD, levels=LEVELS, match=MATCH, greedy=True)
        self.assertEqual(ctl.choose(ROWS, ["g"], reqs), ROWS)
        self.assertLessEqual(ctl.choose(ROWS, ["s"], reqs), KD)
        self.assertLessEqual(ctl.choose(ROWS, ["g", "s"], reqs), KD)
        self.assertLessEqual(ctl.choose(ROWS, ["s", "g"], reqs), KD)
        self.assertEqual(ctl.choose(ROWS, ["g", "p"], reqs), ROWS)   # no sampling parameters: nothing is sampled
        self.assertIsNone(ctl.requests["s"].text)                    # and a sampled request's text is not followed
        # drafts without probabilities are verified one by one whatever the request
        ctl = SpecAdaptK(KD, RD, levels=LEVELS, match=MATCH)
        self.assertEqual(ctl.choose(ROWS, ["s"], reqs), ROWS)
        self.assertEqual(ctl.choose(ROWS, ["g", "s"], reqs), ROWS)

    def test_more_rows_pay(self):
        def gain(stretch, levels=LEVELS, runs=6):
            more = sum(copy_request(stretch, levels, seed=s) for s in range(runs))
            return more / sum(copy_request(stretch, (), seed=s) for s in range(runs))

        # against the drafter's count in every step, with the text in its rows where the text repeats
        self.assertGreater(gain(None), 2.2)       # a plain copy: 49 tokens a step instead of 8 (2.31)
        self.assertGreater(gain(1000), 2.0)       # an edit every 1000 tokens (2.15)
        self.assertGreater(gain(400), 1.7)        # every 400 (1.84)
        self.assertGreater(gain(120), 1.25)       # every 120 (1.33)
        for stretch in (60, 30, 12):              # runs too short for the rows to pay much, or at all:
            self.assertGreater(gain(stretch), 0.96)   # nothing is lost (1.02, 0.98, 1.00)
        self.assertEqual(gain(0), 1.0)            # nothing repeats: the same steps
        self.assertGreater(gain(None, (LOW,)), 1.8)    # one count of 24 rows (1.86)
        self.assertGreater(gain(120, (LOW,)), 1.35)    # (1.45)
        # serve.sh's counts, 24 and 63 rows; a row beyond FAR costs ROW_FAR
        most = (LOW, 63)
        self.assertGreater(gain(None, most), 2.55)     # 64 tokens a step (2.67)
        self.assertGreater(gain(1000, most), 2.3)      # (2.42)
        self.assertGreater(gain(400, most), 1.9)       # (1.98)
        self.assertGreater(gain(120, most), 1.3)       # (1.36)
        for stretch in (60, 30, 12):
            self.assertGreater(gain(stretch, most), 0.96)   # (1.12, 0.98, 1.00)
        # with the rows beyond FAR at ROW each, a long copy would still take them: 64 tokens for 5.3 steps' time
        ctl = SpecAdaptK(KD, RD, levels=most, match=MATCH)
        doc = random.Random(2).sample(range(1000, 60000), 900)
        long_copy = asked(doc + [7, 8, 9] + doc[:400], len(doc) + 3)
        self.assertEqual(ctl.choose(63, ["a"], {"a": long_copy}), 63)
        self.assertLess(ROW_FAR, ROW)
        self.assertLess(FAR, 63)


if __name__ == "__main__":
    unittest.main()
