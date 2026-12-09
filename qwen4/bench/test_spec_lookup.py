"""spec-lookup on the installed Qwen4 track (CUDA, no server): the drafts a request takes from its own text.

    python qwen4/bench/test_spec_lookup.py        # exit 0 = pass; needs a few MB on an idle card

1. `Lookup.overlay` against a plain Python model of it, step by step, over token histories that grow the way a
   request's text does: a target that goes on copying an earlier part of the text, with a token of its own now
   and then (in place of the text's, before it, or with some of the text left out), keeps the step's drafts that
   are its tokens and writes its next one. The drafter mostly has the target's tokens. Small vocabularies, so
   that text repeats all the time. Compared in every step: the drafts, the tokens that repeat, and what the
   request has noted (the case in which the two differed, the lead, the place its text had reached). With every
   draft count, steps of more rows than the drafter drafts, requests that are masked out of the batch, that
   sampled nothing in the step, that sample with a temperature (overlaid or not, by `greedy_only`), places that
   a new request takes over, and the three thresholds 1, 3 and 16.
2. Cases with a known answer: a document copied from its middle, a text that repeats with a short period (the
   drafts go round it), two earlier occurrences (the later one is taken), a repeat shorter than the threshold
   (the drafter's drafts stay), a history that fills the table.
3. A step with more draft rows than the drafter drafts tokens: the request's text fills the rows behind the
   drafter's, and a request that does not repeat has its last token there (a row of the next forward needs a
   token). Behind a step's rows every slot is -1, whatever an earlier step left there.
4. Who drafts the drafter's slots: the drafter until the text was right where the two differed, then whichever
   is ahead, by two cases at most; a case counts when the text reached it by the tokens both had.
5. After a break: four tokens that repeat near the place the text had reached put the request back on its text
   (a token replaced, tokens put in, tokens left out), three do not, and neither do four once the break is out of
   reach; among equal repeats the nearest place, then the later one. And the text behind the drafter's drafts
   starts where the drafter's last tokens lead.
6. What a call costs at 4k, 32k and 320k tokens of history (printed, not judged).

HQ_SPEC_LOOKUP's fields and the scheduler's side (which steps get more rows) are test_spec_adapt.py's, on CPU.
"""
import random
import sys
import time
from types import SimpleNamespace

import torch


class Reference:
    """`Lookup` in plain Python."""

    def __init__(self, reqs, L):
        self.max_depth, self.lead_most = L.MAX_DEPTH, L.LEAD_MOST
        self.local, self.local_depth, self.window, self.reach = L.LOCAL, L.LOCAL_DEPTH, L.WINDOW, L.REACH
        self.pending = [None] * reqs  # (text length, slot, where the text went on, the text's token, the drafter's)
        self.lead = [0] * reqs
        self.place = [None] * reqs    # (where the text went on, the text's length) in the last step that found it
        self.near_found = self.led_found = 0

    def add_request(self, req):
        self.pending[req], self.lead[req], self.place[req] = None, 0, None

    def find(self, tokens, min_match):
        """(the tokens that repeat, where the text went on from): the longest earlier occurrence of the last
        tokens, the latest one among equals; (0, 0) where fewer than `min_match` repeat"""
        n = len(tokens)
        best = (0, 0)
        for pos in range(1, n):
            m = 0
            while m < self.max_depth and pos - 1 - m >= 0 and tokens[pos - 1 - m] == tokens[n - 1 - m]:
                m += 1
            if m >= min_match and (m, pos) > best:
                best = (m, pos)
        return best

    def near(self, tokens, center, top):
        """the same within `window` of `center` (from 1, below `top`), for `local` tokens or more: the longest
        repeat, among equals the nearest to `center`, then the later one"""
        n = len(tokens)
        best = (0, 0, 0)
        for pos in range(max(1, center - self.window), min(top - 1, center + self.window) + 1):
            m = 0
            while m < self.local_depth and pos - 1 - m >= 0 and tokens[pos - 1 - m] == tokens[n - 1 - m]:
                m += 1
            if m >= self.local:
                best = max(best, (m, -abs(pos - center), pos))
        return best[0], best[2]

    def text(self, tokens, pos, k):
        period = max(len(tokens) - pos, 1)
        return [tokens[pos + j % period] for j in range(k)]

    def overlay(self, req, tokens, drafts, k, k_in, min_match):
        """(the drafts of the step, the tokens that repeat); `min_match` 0: the request is not overlaid in this
        step (it sampled nothing, or it samples with a temperature next to a drafter that hands on probabilities)"""
        n = len(tokens)
        own = list(drafts[:k_in]) + [tokens[-1] if n else 0] * (k - k_in)
        if req < 0:
            return own, 0
        if self.pending[req] is not None:
            length, slot, pos, text, draft = self.pending[req]
            period = max(length - pos, 1)
            if length + slot < n and all(tokens[pos + j % period] == tokens[length + j] for j in range(slot)):
                actual = tokens[length + slot]
                lead = self.lead[req] + (actual == text) - (actual == draft)
                self.lead[req] = max(-self.lead_most, min(self.lead_most, lead))
        self.pending[req] = None
        place = self.place[req] if min_match else None
        reach = place is not None and n - place[1] <= self.reach
        match, pos = self.find(tokens, min_match) if min_match else (0, 0)
        if match == 0 and reach:
            match, pos = self.near(tokens, place[0] + n - place[1], n)
            self.near_found += match > 0
        if match:
            self.place[req] = (pos, n)
        elif not reach:
            self.place[req] = None
        text = self.text(tokens, pos, k) if match else None
        if match:
            first = next((j for j in range(k_in) if text[j] != drafts[j]), None)
            if first is not None:
                self.pending[req] = (n, first, pos, text[first], drafts[first])
            if first is None or self.lead[req] > 0:
                return text, match
        if k > k_in and (match or reach):
            # the text behind the drafter's drafts, from where their last tokens lead
            both = list(tokens) + list(drafts[:k_in])
            led, at = self.near(both, (pos if match else place[0] + n - place[1]) + k_in, n + 1)
            self.led_found += led > 0
            if led:
                period = max(len(both) - at, 1)
                return own[:k_in] + [both[at + j % period] for j in range(k - k_in)], match
            if match:
                return own[:k_in] + text[k_in:], match
        return own, match


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable")
        return 0

    from vllm.v1.worker.gpu.spec_decode import hq_spec_lookup as L

    dev = torch.device("cuda")
    fails = []

    def check(name, ok, detail=""):
        print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
        if not ok:
            fails.append(name)

    def states(max_reqs, max_len):
        return SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=torch.zeros((max_reqs, max_len), dtype=torch.int32, device=dev)),
            total_len=SimpleNamespace(gpu=torch.zeros(max_reqs, dtype=torch.int32, device=dev)),
        )

    def put(st, req, tokens):
        st.all_token_ids.gpu[req, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32, device=dev)
        st.total_len.gpu[req] = len(tokens)

    # 1. histories that grow, against the plain model
    R, LEN = 6, 1000  # 1000: the last block of positions is a partial one
    rng = random.Random(0)
    # the threshold, whether only greedy requests are overlaid, the most draft rows of a step, the drafter's most
    for min_match, greedy_only, KMAX, KD in (
        (1, False, 8, 8), (3, False, 8, 8), (16, False, 8, 8), (1, True, 8, 8), (3, True, 8, 8), (16, True, 8, 8),
        (16, False, 24, 7), (3, True, 24, 7), (16, False, 48, 8),
    ):
        st = states(R, LEN)
        lookup = L.Lookup(st, R, LEN, KMAX, min_match, greedy_only, dev)
        ref = Reference(R, L)
        vocab = [2] * R
        hist = [[] for _ in range(R)]
        src = [None] * R  # where the request's text is being copied from, if it copies

        def start(req):
            """a new request in this place; most of them have taken up an earlier part of their text"""
            vocab[req] = rng.choice((2, 3, 5, 50))
            n = rng.choice((0, 1, 2, LEN) + (rng.randrange(101, 400), rng.randrange(101, LEN - 100)) * 3)
            a = [rng.randrange(vocab[req]) for _ in range(n)]
            src[req] = None
            if 100 < n < LEN and rng.random() < 0.9:
                at, m = rng.randrange(0, n // 2), rng.randrange(1, 48)
                a[n - m :] = a[at : at + m]
                src[req] = at + m
            hist[req] = a
            st.all_token_ids.gpu[req].fill_(-7)  # what lies behind a text's end is not part of it
            put(st, req, a)
            lookup.add_request(req)
            ref.add_request(req)

        def target(req, count):
            """the next tokens the target would write, each with where the copy goes on behind it: the copy goes
            on, and now and then the target writes a token of its own in place of the text's, or before it, or
            leaves some of the text out"""
            text, at, out = list(hist[req]), src[req], []
            while len(out) < count:
                if at is not None and at >= len(text):
                    at = None
                x = rng.random()
                if at is not None and 0.03 <= x < 0.04:
                    at += rng.randrange(1, 6)
                    continue
                if at is None or x < 0.03:
                    token = rng.randrange(vocab[req])
                    at = at if at is None or x >= 0.02 else at + 1
                else:
                    token, at = text[at], at + 1
                text.append(token)
                out.append((token, at))
            return out

        for req in range(R):
            start(req)
        wrong = rows = overlaid = ahead = ups = downs = 0
        first = ""
        for step in range(400):
            batch = rng.sample(range(R), rng.randrange(1, R + 1))
            if step % 3 == 0:
                batch[rng.randrange(len(batch))] = -1
            if KD < KMAX:  # a step of the drafter's count, or one for requests that repeat their text
                k = rng.choice((rng.randrange(1, KD + 1), KMAX, KMAX, rng.randrange(KD + 1, KMAX + 1)))
                k_in = min(k, KD)
            else:
                k = rng.randrange(1, KMAX + 1)
                k_in = rng.choice((k, k, max(1, k - 1), 1))
            sampled = [rng.choice((0, 1, 1, 1, 1, 2)) for _ in batch]
            temp = [rng.choice((0.0, 0.0, 0.0, 0.8)) for _ in range(R)]
            # the drafter mostly has the target's tokens (also where the target leaves the copy, which the
            # text does not have); now and then its drafts are tokens that occur nowhere
            truth, drafts = [], []
            for req in batch:
                truth.append(target(req, KMAX + 1) if req >= 0 else [(0, None)] * (KMAX + 1))
                if rng.random() < 0.85:
                    d = [t if rng.random() < 0.85 else rng.randrange(vocab[req] if req >= 0 else 2)
                         for t, _ in truth[-1][:KD]]
                else:
                    d = [100000 + rng.randrange(1000) for _ in range(KD)]
                drafts.append(d)
            out = lookup.overlay(
                torch.tensor(drafts, dtype=torch.int64, device=dev),
                torch.tensor(batch, dtype=torch.int32, device=dev),
                torch.tensor(sampled, dtype=torch.int32, device=dev),
                torch.tensor(temp, dtype=torch.float32, device=dev),
                k,
                k_in,
            )
            got, got_m, got_state = out.tolist(), lookup.matched[: len(batch)].tolist(), lookup.state.tolist()
            for b, req in enumerate(batch):
                text = hist[req] if req >= 0 else []
                own = req >= 0 and sampled[b] > 0 and not (greedy_only and temp[req] != 0.0)
                before = ref.lead[req] if req >= 0 else 0
                want, want_m = ref.overlay(req, text, drafts[b], k, k_in, min_match if own else 0)
                want += [-1] * (KMAX - k)
                rows += 1
                overlaid += want_m > 0
                state = ""
                if req >= 0:
                    ups += ref.lead[req] > before
                    downs += ref.lead[req] < before
                    ahead += want_m > 0 and ref.lead[req] > 0 and want[:k_in] != drafts[b][:k_in]
                    g = got_state[req]
                    noted = (g[5], tuple(g[:5]) if g[0] > 0 else None, tuple(g[6:8]) if g[7] > 0 else None)
                    if noted != (ref.lead[req], ref.pending[req], ref.place[req]):
                        state = f"; noted {noted}: want {(ref.lead[req], ref.pending[req], ref.place[req])}"
                if got[b] != want or got_m[b] != want_m or state:
                    wrong += 1
                    first = first or (
                        f"step {step} row {b} (request {req}, {len(text)} tokens, k {k} of which the drafter's "
                        f"{k_in}): got {got[b]} ({got_m[b]}), want {want} ({want_m}){state}"
                    )
            # the texts grow by the step's drafts that are the target's tokens, and the target's next one
            for b, req in enumerate(batch):
                if req < 0 or sampled[b] == 0:
                    continue
                grow = rng.random()
                if grow < 0.04 or len(hist[req]) + KMAX + 1 > LEN:
                    start(req)
                    continue
                if grow < 0.12:
                    continue  # its step is not in yet
                if grow < 0.17:
                    new = [rng.randrange(vocab[req]) for _ in range(3)]  # not what any draft said
                    src[req] = None if src[req] is None else src[req] + 3
                else:
                    kept = 0
                    while kept < k and got[b][kept] == truth[b][kept][0]:
                        kept += 1
                    new = [t for t, _ in truth[b][: kept + 1]]
                    src[req] = truth[b][kept][1]
                hist[req] = hist[req] + new
                put(st, req, hist[req])
        check(
            f"histories that grow, threshold {min_match}, {KMAX} rows of which the drafter's {KD}"
            f"{', greedy requests only' if greedy_only else ''}",
            wrong == 0 and overlaid >= 100 and ahead >= 20 and ups >= 20 and downs >= 5
            # a text is found near its place where it is not found anywhere (a threshold above LOCAL), and behind
            # the drafter's drafts mostly in steps of more rows than the drafter's
            and ref.near_found >= (20 if min_match > L.LOCAL else 0) and ref.led_found >= (40 if KD < KMAX else 5),
            f"{rows} rows, {overlaid} of them overlaid, the text in the drafter's slots in {ahead}, the lead up "
            f"{ups} times and down {downs}, the text found near its place {ref.near_found} times and behind the "
            f"drafter's drafts {ref.led_found}, {wrong} wrong{'; ' + first if first else ''}",
        )

    # 2. cases with a known answer
    LEN, KMAX = 4096, 8
    st = states(2, LEN)
    lookup = L.Lookup(st, 2, LEN, KMAX, 16, False, dev)
    idx = torch.tensor([0], dtype=torch.int32, device=dev)
    one = torch.ones(1, dtype=torch.int32, device=dev)
    temp = torch.zeros(2, dtype=torch.float32, device=dev)
    mine = torch.arange(900000, 900000 + KMAX, dtype=torch.int64, device=dev)[None]

    def drafts_of(tokens, k=KMAX):
        """the drafts of a new request with this text whose drafter has `mine`: its own text where it repeats,
        since a step of `k` slots that the drafter fills none of is the text's (as are the slots behind a
        drafter's)"""
        st.all_token_ids.gpu[0].fill_(-7)
        put(st, 0, tokens)
        lookup.add_request(0)
        out = lookup.overlay(mine, idx, one, temp, k, 0)
        return out[0, :k].tolist(), int(lookup.matched[0])

    doc = random.Random(1).sample(range(1000, 60000), 3000)
    got = drafts_of(doc + [7, 8, 9] + doc[100:140])
    check("a document copied from its middle", got == (doc[140:148], L.MAX_DEPTH), f"{got[1]} tokens repeat")
    got = drafts_of(doc + [7, 8, 9] + doc[100:140], k=3)
    check("the same with three drafts", got == (doc[140:143], L.MAX_DEPTH))
    got = drafts_of(doc[:500] + doc[480:500])
    check("a repeat that ends where the text ends goes round", got == (doc[480:488], 20), str(got[1]))
    got = drafts_of([11, 12, 13] * 30)
    check("a period of three", got == ([11, 12, 13, 11, 12, 13, 11, 12], L.MAX_DEPTH))
    got = drafts_of([5] * 40)
    check("a period of one", got == ([5] * 8, L.MAX_DEPTH))
    x = doc[:40]
    got = drafts_of(x + [1, 2, 3, 4, 5, 6, 7, 8] + x + [21, 22, 23, 24, 25, 26, 27, 28] + x)
    check("of two earlier occurrences, the later one", got == ([21, 22, 23, 24, 25, 26, 27, 28], L.MAX_DEPTH))
    got = drafts_of(doc[:200] + [9] + doc[50:65])
    check("fifteen tokens repeat, the threshold is sixteen: the last token in every slot",
          got == ([doc[64]] * KMAX, 0))
    got = drafts_of(doc[:200] + [9] + doc[50:66])
    check("sixteen do", got == (doc[66:74], 16))
    full = doc[:2000] + [3] * (LEN - 2000 - 40) + doc[1000:1040]
    got = drafts_of(full)
    check("a history that fills the table", len(full) == LEN and got == (doc[1040:1048], L.MAX_DEPTH))
    got = drafts_of(doc[:20] + doc[:20])
    check("the first tokens of a text", got == (doc[:8], 20))

    # 3. more draft rows than the drafter drafts tokens
    ROWS, KD = 24, 7
    st = states(2, LEN)
    wide = L.Lookup(st, 2, LEN, ROWS, 16, False, dev)
    block = torch.arange(700000, 700000 + 2 * KD, dtype=torch.int64, device=dev).view(2, KD)  # the drafter's width
    st.all_token_ids.gpu.fill_(-7)
    put(st, 0, doc + [7, 8, 9] + doc[100:140])
    put(st, 1, doc[:300])
    two = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    ones = torch.ones(2, dtype=torch.int32, device=dev)
    out = wide.overlay(block, two, ones, temp, ROWS, KD)
    check("a step of 24 draft rows: the drafter's seven, the text behind them",
          out[0].tolist() == block[0].tolist() + doc[147:164], str(tuple(out.shape)))
    check("and the request that does not repeat keeps the drafter's seven, its last token behind them",
          out[1].tolist() == block[1].tolist() + [doc[299]] * (ROWS - KD)
          and wide.matched[:2].tolist() == [L.MAX_DEPTH, 0])
    out = wide.overlay(block, two, ones, temp, 5, 5)
    check("a step of five rows through the same buffers: -1 behind them",
          out[0].tolist() == block[0, :5].tolist() + [-1] * (ROWS - 5)
          and out[1].tolist() == block[1, :5].tolist() + [-1] * (ROWS - 5))
    out = wide.overlay(block, two, torch.zeros(2, dtype=torch.int32, device=dev), temp, ROWS, KD)
    check("requests that sampled nothing in the step: the drafter's seven and the last token",
          out[0].tolist() == block[0].tolist() + [doc[139]] * (ROWS - KD)
          and out[1].tolist() == block[1].tolist() + [doc[299]] * (ROWS - KD)
          and int(out.min()) >= 0)
    check("nothing was learned from drafts that never met the text", wide.state[:, 5].tolist() == [0, 0])

    # 4. who drafts the drafter's slots
    X = 800000  # tokens that are in no text
    text = doc + [7, 8, 9] + doc[100:140]
    at = 140    # where in the document the text goes on

    def ask(drafter, greedy=True):
        """one step of request 0, whose drafter has these tokens: (the step's drafts, the lead after it)"""
        nonlocal X
        mine7 = list(drafter) + list(range(X, X + KD - len(drafter)))
        X += KD
        st.all_token_ids.gpu[0].fill_(-7)
        put(st, 0, text)
        t = torch.tensor([0.0 if greedy else 0.7, 0.0], dtype=torch.float32, device=dev)
        out = wide.overlay(torch.tensor([mine7], dtype=torch.int64, device=dev), idx, one, t, ROWS, KD)
        return out[0].tolist(), int(wide.state[0, 5]), mine7

    def goes_on(tokens, then=0):
        """the target's tokens: these, then `then` more of the document"""
        nonlocal text, at
        at += len(tokens)
        text = text + list(tokens) + doc[at : at + then]
        at += then

    wide.add_request(0)
    got, lead, mine7 = ask(doc[at : at + 2])  # the drafter has the text's next two tokens, then its own
    check("a new request: the drafter's seven first", (got, lead) == (mine7 + doc[at + 7 : at + 24], 0))
    goes_on(doc[at : at + 3])  # the target kept two drafts and wrote the text's third
    got, lead, mine7 = ask(doc[at : at + 1])
    check("the text was right where the two differed: its tokens in every slot from then on",
          (got, lead) == (doc[at : at + 24], 1))
    goes_on(doc[at : at + 2])
    got, lead, mine7 = ask([])
    check("and right again", (got, lead) == (doc[at : at + 24], 2))
    goes_on(doc[at : at + 1])
    got, lead, mine7 = ask([])
    check("it is ahead by two cases at most", (got, lead) == (doc[at : at + 24], L.LEAD_MOST) and L.LEAD_MOST == 2)
    goes_on([mine7[0]], then=16)  # the target wrote the drafter's token (an edit), then the document again
    got, lead, mine7 = ask(doc[at : at + 2])
    check("the drafter was right once: the text is still ahead",
          (got, lead, int(wide.matched[0])) == (doc[at : at + 24], 1, 16))
    goes_on(doc[at : at + 2] + [mine7[2]], then=16)
    got, lead, mine7 = ask(doc[at : at + 1])
    check("twice: the drafter's seven again", (got, lead) == (mine7 + doc[at + 7 : at + 24], 0))
    goes_on(doc[at : at + 1] + [X + 500], then=16)  # neither had this token
    got, lead, mine7 = ask(doc[at : at + 3])
    check("a token that neither had counts for neither", (got, lead) == (mine7 + doc[at + 7 : at + 24], 0))
    goes_on(doc[at : at + 2])  # the step ended before the slot in which they differed
    got, lead, mine7 = ask(doc[at : at + 2])
    check("a case the text has not reached is dropped", (got, lead) == (mine7 + doc[at + 7 : at + 24], 0))
    goes_on([X + 501] + doc[at + 1 : at + 3], then=16)  # the text's token in that slot, behind one neither had
    got, lead, mine7 = ask(doc[at : at + 4])
    check("as is one that the text did not reach by the tokens both had",
          (got, lead) == (mine7 + doc[at + 7 : at + 24], 0))
    goes_on(doc[at : at + 5])
    got, lead, mine7 = ask([], greedy=False)
    check("a request that samples learns too, here that the text was right", (got, lead) == (doc[at : at + 24], 1))
    goes_on([mine7[0]], then=16)  # the drafter's token, and after it another the drafter had: one case was noted
    goes_on([mine7[1]], then=16)
    got, lead, mine7 = ask(doc[at : at + 1])
    check("the request's next step counts the one case that was noted, whatever came after it",
          (got, lead) == (mine7 + doc[at + 7 : at + 24], 0))
    for _ in range(4):
        goes_on(doc[at : at + 1] + [mine7[1]], then=16)
        got, lead, mine7 = ask(doc[at : at + 1])
    check("the drafter is ahead by two cases at most", (got, lead) == (mine7 + doc[at + 7 : at + 24], -L.LEAD_MOST))
    wide.add_request(0)
    check("a new request in the same place starts even", wide.state[0].tolist() == [0] * L.STATE)
    # a drafter that hands probabilities to the rejection sampler: a sampled request keeps its drafts, a greedy
    # one is overlaid (and learns)
    greedy_only = L.Lookup(st, 2, LEN, ROWS, 16, True, dev)
    t = torch.tensor([0.7, 0.0], dtype=torch.float32, device=dev)
    put(st, 1, text)
    out = greedy_only.overlay(block, two, ones, t, ROWS, KD)
    check("next to a drafter with probabilities, only the greedy request takes its text",
          out[0].tolist() == block[0].tolist() + [text[-1]] * (ROWS - KD)
          and out[1].tolist() == block[1].tolist() + doc[at + 7 : at + 24]
          and greedy_only.matched[:2].tolist() == [0, 16] and greedy_only.state[:, 0].tolist() == [0, len(text)])

    # 5. after a break
    U = 600000   # tokens that are in no text
    base = doc + [7, 8, 9] + doc[100:140]  # on its text, which goes on at doc[140]

    def after(tail, drafter=None, rows=ROWS):
        """a new request with `base`, one step that finds its text, then the target's `tail` and one more step,
        whose drafter has `drafter` (tokens that are in no text when not given): (that step's drafts, the tokens
        that repeat, the place noted)"""
        st.all_token_ids.gpu[0].fill_(-7)
        put(st, 0, base)
        wide.add_request(0)
        agree = torch.tensor([doc[140 : 140 + KD]], dtype=torch.int64, device=dev)
        wide.overlay(agree, idx, one, temp, ROWS, KD)
        noted = wide.state[0, 6:8].tolist() == [140, len(base)] and int(wide.matched[0]) == L.MAX_DEPTH
        put(st, 0, base + list(tail))
        mine7 = list(range(U, U + KD)) if drafter is None else list(drafter)
        out = wide.overlay(torch.tensor([mine7], dtype=torch.int64, device=dev), idx, one, temp, rows, min(rows, KD))
        return out[0, :rows].tolist(), int(wide.matched[0]), wide.state[0, 6:8].tolist(), noted

    n0 = len(base)
    got = after([U + 100] + doc[141:146], doc[146:153])
    check("a token replaced, then five of the text: the text again, from behind them",
          got == (doc[146:170], 5, [146, n0 + 6], True), str(got[1:]))
    got = after([U + 100, U + 101, U + 102] + doc[140:145], doc[145:152])
    check("three tokens put in", got == (doc[145:169], 5, [145, n0 + 8], True), str(got[1:]))
    got = after(doc[150:155], doc[155:162])
    check("ten tokens left out", got == (doc[155:179], 5, [155, n0 + 5], True), str(got[1:]))
    got = after([U + 100] + doc[141:144])
    check("three tokens of the text are too few: the drafter's seven, the last token behind them, the place kept",
          got == (list(range(U, U + KD)) + [doc[143]] * (ROWS - KD), 0, [140, n0], True), str(got[1:]))
    got = after([U + 100] + doc[141:144], doc[144:151])
    check("but a drafter that goes on with the text leads to it: the text behind its drafts",
          got == (doc[144:168], 0, [140, n0], True), str(got[1:]))
    got = after(list(range(U + 200, U + 248)) + doc[140:145], doc[145:152])
    check("48 tokens put in: still within the window", got == (doc[145:169], 5, [145, n0 + 53], True), str(got[1:]))
    got = after(list(range(U + 200, U + 249)) + doc[140:145])
    check("49: not found", got[1:] == (0, [140, n0], True), str(got[1:]))
    got = after(doc[140:226] + [U + 100] + doc[227:236], doc[236:243])
    check("a break 96 tokens behind the place noted is within reach",
          got == (doc[236:260], 9, [236, n0 + 96], True), str(got[1:]))
    got = after(doc[140:227] + [U + 100] + doc[228:237])
    check("97 tokens behind it the place is dropped", got[1:] == (0, [0, 0], True), str(got[1:]))
    # among equal repeats: the same four tokens stand at two places of the text
    four = [U + 300, U + 301, U + 302, U + 303]
    keep = doc[200:214]
    doc[200:204], doc[210:214] = four, four
    base = doc + [7, 8, 9] + doc[100:140]
    got = after(list(range(U + 400, U + 463)) + four, doc[204:211])   # the place would be 207
    check("of two equal repeats near the place, the nearer one", got[:2] == (doc[204:228], 4), str(got[1:]))
    got = after(list(range(U + 400, U + 465)) + four, doc[214:221])   # 209
    check("at the same distance, the later one", got[:2] == (doc[214:238], 4), str(got[1:]))
    doc[200:214] = keep
    base = doc + [7, 8, 9] + doc[100:140]
    # the text behind the drafter's drafts, where the two differ and the drafter's are taken (a new request)
    put_in = [U + 500, U + 501] + doc[140:145]
    got = after([], put_in)
    check("a drafter that puts two tokens in: the text goes on behind its drafts from where they lead",
          got == (put_in + doc[145:162], L.MAX_DEPTH, [140, n0], True), str(got[1:]))
    got = after([], doc[143:150])
    check("one that leaves three out", got == (doc[143:167], L.MAX_DEPTH, [140, n0], True), str(got[1:]))
    got = after([], [U + 500] + doc[141:147])
    check("one that replaces a token: the text from behind its drafts, as it stood",
          got == ([U + 500] + doc[141:164], L.MAX_DEPTH, [140, n0], True), str(got[1:]))
    got = after([], doc[140:143] + [U + 500, U + 501, U + 502, U + 503])
    check("one whose last tokens lead nowhere: the text behind its drafts, as it stood",
          got == (doc[140:143] + [U + 500, U + 501, U + 502, U + 503] + doc[147:164], L.MAX_DEPTH, [140, n0], True),
          str(got[1:]))

    # 6. what a call costs
    for length in (4096, 32768, 327680):
        st = states(2, length)
        lookup = L.Lookup(st, 2, length, KMAX, 16, False, dev)
        gen = torch.Generator(device="cpu").manual_seed(0)
        for req in range(2):
            st.all_token_ids.gpu[req] = torch.randint(0, 50000, (length,), dtype=torch.int32, generator=gen).to(dev)
            st.total_len.gpu[req] = length
        # prose: nothing repeats; a copy: the last 64 tokens stand 1000 tokens earlier
        costs = []
        for name in ("no repeat", "a copy"):
            if name == "a copy":
                st.all_token_ids.gpu[:, length - 64 :] = st.all_token_ids.gpu[:, length - 1064 : length - 1000]
            for reqs in (1, 2):
                idx_n = torch.arange(reqs, dtype=torch.int32, device=dev)
                ones = torch.ones(reqs, dtype=torch.int32, device=dev)
                d = torch.zeros((reqs, KMAX), dtype=torch.int64, device=dev)
                for _ in range(20):
                    lookup.overlay(d, idx_n, ones, temp, KMAX)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(200):
                    lookup.overlay(d, idx_n, ones, temp, KMAX)
                torch.cuda.synchronize()
                costs.append(f"{name}, {reqs} request{'s' if reqs > 1 else ''} {(time.perf_counter() - t) / 200 * 1e6:.0f} us")
            if name == "a copy":
                hit = int(lookup.matched[0]) == L.MAX_DEPTH
        check(f"a call at {length} tokens of history", hit, "; ".join(costs))

    print("PASS" if not fails else f"FAIL: {len(fails)} check(s): {'; '.join(fails)}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
