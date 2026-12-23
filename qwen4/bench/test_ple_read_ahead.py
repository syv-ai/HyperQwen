"""Check ple-read-ahead on CPU: python qwen4/bench/test_ple_read_ahead.py

Needs the installed Qwen4 track, no GPU and no model. The span reader returns the file's bytes; a prompt's next
chunk read ahead stages the same rows as a direct read, whether the prediction was right, partly right or wrong or
its read failed; without the extension or io_uring the rows come through the page cache and nothing is read ahead.
Where io_uring is blocked (Docker's default seccomp profile, a build container) its cases are skipped.
"""
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as Disk

ROWS, WIDTH, SHARD, HEAD, TOKENS, HEADS = 50_000, 128, 12_500, 77, 64, 16


def io_uring():
    try:
        from vllm import hq_fs_spans
        return hq_fs_spans.read_spans_init(4, 8) == "io_uring"
    except (ImportError, OSError):
        return False


class PleReadAhead(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/var/tmp"))  # /tmp: no O_DIRECT
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "table.bin")
        self.table = np.random.default_rng(0).integers(0, 256, (ROWS, WIDTH), dtype=np.uint8)
        with open(self.path, "wb") as f:
            f.write(b"\0" * HEAD + self.table.tobytes())
        try:
            os.close(os.open(self.path, os.O_RDONLY | os.O_DIRECT))
        except OSError:
            self.skipTest("no O_DIRECT in this directory")

    def embedding(self, reader="auto"):
        """The disk embedding's host side, bound to the test file."""
        e = Disk.__new__(Disk)
        torch.nn.Module.__init__(e)
        host = torch.zeros(TOKENS, HEADS, WIDTH, dtype=torch.uint8)
        e.org_vocab_size, e._shard_size, e._pin_memory, e._dummy, e._bound = ROWS, SHARD, False, False, False
        e._planes = {"weight": (None, host)}
        e._distinct_rows = {"weight": torch.empty(TOKENS * HEADS, WIDTH, dtype=torch.uint8)}
        e._next_rows = {"weight": torch.empty(TOKENS * HEADS, WIDTH, dtype=torch.uint8)}
        e._next_ids = torch.empty(TOKENS, HEADS, dtype=torch.long)
        e._next_read, e._overlap = None, True
        e._reader, e._reader_threads, e._reader_queue_depth = reader, 4, 8
        e._fds, e._sources, e._direct_fds = {}, {}, {}
        mapped = torch.from_file(self.path, size=HEAD + ROWS * WIDTH, dtype=torch.uint8)
        e._shards = {"weight": {i: mapped[HEAD + i * SHARD * WIDTH:][:SHARD * WIDTH].view(SHARD, WIDTH)
                                for i in range(ROWS // SHARD)}}
        e.bind_file_shards()
        return e

    def step(self, e, ids, following=None):
        """One step of stage_host_rows on the host: ids is what runs, following what is predicted to run next."""
        e._gather_host_rows(ids)
        n = len(ids)
        self.assertTrue(np.array_equal(e._planes["weight"][1][:n].numpy(), self.table[ids.numpy()]))
        if following is not None:
            e.copy_next_ids_to_host(following)
            e.start_next_read(len(following))

    def ids(self, n=TOKENS):
        return torch.randint(0, ROWS, (n, HEADS))

    @unittest.skipUnless(io_uring(), "io_uring or the extension is not available here")
    def test_span_reader(self):
        from vllm import hq_fs_spans
        fd = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
        self.addCleanup(os.close, fd)
        for n in (1, 16, 20_000):
            ids = np.random.default_rng(n).integers(0, ROWS, n)
            ids[-1] = ROWS - 1  # ends at the end of the file, inside a block
            out = np.empty((n, WIDTH), np.uint8)
            hq_fs_spans.batch_read_spans(np.full(n, fd), HEAD + ids * WIDTH, WIDTH, out)
            self.assertTrue(np.array_equal(out, self.table[ids]))
        with self.assertRaises(OSError):
            hq_fs_spans.batch_read_spans(np.full(1, fd), np.array([HEAD + ROWS * WIDTH - 10]), WIDTH, out[:1])

    @unittest.skipUnless(io_uring(), "io_uring or the extension is not available here")
    def test_read_ahead_stages_the_same_rows(self):
        torch.manual_seed(0)
        e = self.embedding()
        self.assertTrue(e._overlap)
        a, b, c, d = (self.ids() for _ in range(4))
        partly = c.clone()
        partly[::2] = self.ids(TOKENS // 2)
        read, ahead, fail = e._read_rows, [], []

        def spy(name, shard, local, rows):
            if threading.current_thread() is not threading.main_thread():
                if fail:
                    raise OSError("injected")
                ahead.append(len(local))
            else:
                here.append(len(local))
            read(name, shard, local, rows)

        e._read_rows = spy
        here = []
        self.step(e, a, b)
        here = []
        self.step(e, b, partly)
        self.assertEqual(here, [])  # all of b came from the read ahead
        here = []
        self.step(e, c, a)
        self.assertTrue(0 < here[0] < c.unique().numel())  # partly right: only the rest is read
        self.step(e, d)  # wrong
        fail.append(True)
        self.step(e, a, b)
        self.step(e, b[:5])  # the read ahead failed
        self.assertEqual(len(ahead), 3)
        self.assertIsNone(e._next_read)

    def test_without_the_extension(self):
        with patch.dict(sys.modules, {"vllm.hq_fs_spans": None}):
            sys.modules["vllm"].__dict__.pop("hq_fs_spans", None)
            e = self.embedding()
            self.assertFalse(e._overlap or e._direct_fds)
            self.step(e, self.ids(), self.ids())
            self.step(e, self.ids())
            with self.assertRaises(ValueError):
                self.embedding("io_uring")

    def test_without_io_uring(self):
        class Pread:
            read_spans_init = staticmethod(lambda *a: "pread")
        with patch.dict(sys.modules, {"vllm.hq_fs_spans": Pread}), \
                patch.object(sys.modules["vllm"], "hq_fs_spans", Pread, create=True):
            e = self.embedding()
            self.assertFalse(e._overlap or e._direct_fds)
            self.step(e, self.ids(), self.ids())


if __name__ == "__main__":
    unittest.main()
