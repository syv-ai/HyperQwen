"""Check hisparse-per-group-offload and hisparse-per-group-offload-fixes on CPU:
python qwen4/bench/test_per_group_offload.py

Needs the installed Qwen4 track, no GPU. PerGroupCPUOffloadingSpec (PR #520) gives every offloaded KV cache group a
host pool of its own, so that a long chat's index and its GDN checkpoints can leave the card and come back. Checked
here: each pool numbers its own chunks and an offer keeps its order; an offer of chunks that are already stored is
answered with an empty output, not with the None that means "the store failed"; a pool that cannot store has its
keys retried and the other pools' are stored; a failed transfer frees its chunks; the budget share is checked; the
pools can be sized by the tokens and the states they hold; and under HiSparse a GDN layer's block is found a pool
block further on, not a page further on. Deferred loads keep their CPU chunks until the load or cancellation.
"""
import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import get_offloading_group_ids
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import OffloadingConnectorScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, HiSparseResidentManager, MambaManager
from vllm.v1.kv_cache_interface import (AttentionSpec, HiSparsePageSpec, KVCacheConfig, KVCacheGroup, KVCacheGroupRole,
                                        KVCacheLayerConfig, KVCacheLayout, KVCacheTensor, MambaSpec)
from vllm.v1.kv_offload.base import (CompletedTransfer, OffloadingSpec, ReqContext, StepEndContext, StoreTrigger,
                                     make_offload_key)
from vllm.v1.kv_offload.config import (OffloadingCacheConfig, OffloadingConfig, OffloadingGroupConfig,
                                       OffloadingModelConfig, OffloadingParallelConfig)
from vllm.v1.kv_offload.cpu import per_group_spec as pgs
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

TRIGGER = StoreTrigger.ON_COMPUTE


def key(i, group):
    return make_offload_key(str(i).encode(), group)


def ctx(name="r"):
    return ReqContext(req_id=name, kv_transfer_params=None)


def pool(chunks=4):
    return CPUOffloadingManager(num_chunks=chunks, cache_policy="lru", cache_policy_module_path=None,
                                enable_events=False, store_threshold=0, max_tracker_size=64_000)


class NoRoom:
    """A pool whose store fails."""

    def prepare_store(self, keys, req_context, *, trigger):
        return None


def done(manager, keys, c, success=True):
    manager.on_step_end(StepEndContext(transfers=[
        CompletedTransfer(keys=list(keys), req_context=c, trigger=TRIGGER, success=success)]))


class Pools(unittest.TestCase):
    def store(self, manager, keys, c):
        out = manager.prepare_store(keys, c, trigger=TRIGGER)
        self.assertIsNotNone(out)
        done(manager, out.keys_to_store, c)
        return out

    def test_deferred_load_survives_an_intervening_store(self):
        both = pgs.PerGroupCPUOffloadingManager({0: pool(1), 1: pool(1)}, 0, None)
        keys = [key(1, 0), key(1, 1)]
        other = [key(2, 0), key(2, 1)]
        self.store(both, keys, ctx("writer"))
        c = ctx("reader")
        self.assertIsNotNone(both.commit_hits(keys, c))
        # A second step can try to replace both hits before the drain.
        blocked = both.prepare_store(other, ctx("pressure"), trigger=TRIGGER)
        self.assertEqual(both.prepare_load(keys, c).block_ids.tolist(), [0, 0])
        self.assertEqual(blocked.keys_to_retry, other)
        inflight = both.prepare_store(other, ctx("in-flight"), trigger=TRIGGER)
        self.assertEqual(inflight.keys_to_retry, other)
        both.on_step_end(StepEndContext(transfers=[CompletedTransfer(keys, c, None)]))
        self.assertCountEqual(self.store(both, other, ctx("next")).evicted_keys, keys)

    def test_pins_survive_only_accepted_plans(self):
        mgr, c = pool(1), ctx()
        k = key(1, 0)
        self.store(mgr, [k], ctx("writer"))
        req = SimpleNamespace(status=RequestStatus.WAITING_FOR_REMOTE_KVS)
        status = SimpleNamespace(req=req, load_sources=mgr.commit_hits([k], c))
        connector = object.__new__(OffloadingConnectorScheduler)
        connector._req_status = {c.req_id: status}
        connector.manager = mgr
        connector._step_region = None
        connector._reset_fence = connector._block_id_to_pending_jobs = {}
        connector._current_batch_load_jobs = {}
        connector._current_batch_jobs_to_flush = set()
        connector._offloading_enabled = False
        connector._manager_results = SimpleNamespace()
        connector._update_req_states = MagicMock()
        output = SimpleNamespace(num_scheduled_tokens={}, scheduled_new_reqs=[],
                                 preempted_req_ids=(), finished_req_ids=())
        for state in (RequestStatus.WAITING_FOR_REMOTE_KVS, RequestStatus.WAITING):
            req.status = state
            connector.build_connector_meta(output)
            out = mgr.prepare_store([key(2, 0)], ctx("pressure"), trigger=TRIGGER)
            if state is RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.assertEqual(out.keys_to_retry, [key(2, 0)])
            else:
                self.assertEqual(out.evicted_keys, [k])

    def test_partial_recommit_release_and_refusal_free_every_pool(self):
        for action in ("empty", "miss", "finish", "subset", "load_subset", "reset"):
            with self.subTest(action=action):
                both = pgs.PerGroupCPUOffloadingManager({0: pool(1), 1: pool(1)}, 0, None)
                a, b = keys = [key(1, 0), key(1, 1)]
                self.store(both, keys, ctx("writer"))
                c = ctx()
                for _ in range(2):
                    self.assertIsNotNone(both.commit_hits([a, b, a], c))
                if action == "empty":
                    self.assertIsNone(both.commit_hits([], c))
                elif action == "miss":
                    self.assertIsNone(both.commit_hits([a, key(9, 1)], c))
                elif action == "finish":
                    both.on_request_finished(c)
                elif action == "reset":
                    both.reset_cache()
                    both.on_request_finished(c)
                else:
                    if action == "subset":
                        self.assertIsNotNone(both.commit_hits([a], c))
                    else:
                        both.prepare_load([a], c)
                    offer = [key(2, 0), key(2, 1)]
                    out = self.store(both, offer, ctx("pressure"))
                    self.assertEqual(out.keys_to_retry, offer[:1])
                    self.assertEqual(out.evicted_keys, [b])
                    if action == "load_subset":
                        both.on_step_end(StepEndContext(transfers=[CompletedTransfer([a], c, None)]))
                    both.on_request_finished(c)
                offer = [key(3, 0), key(3, 1)]
                self.assertEqual(self.store(both, offer, ctx("next")).keys_to_store, offer)

    def test_two_readers_share_a_chunk_until_both_release_it(self):
        mgr, k = pool(1), key(1, 0)
        self.store(mgr, [k], ctx("writer"))
        first, second = ctx("a"), ctx("b")
        for reader in (first, second):
            self.assertIsNotNone(mgr.commit_hits([k], reader))
        mgr.on_request_finished(first)
        blocked = mgr.prepare_store([key(2, 0)], ctx("pressure"), trigger=TRIGGER)
        self.assertEqual(blocked.keys_to_retry, [key(2, 0)])
        mgr.on_request_finished(second)
        self.assertEqual(self.store(mgr, [key(2, 0)], ctx("next")).evicted_keys, [k])

    def test_deferred_callback_does_not_open_a_scheduling_step(self):
        connector = object.__new__(OffloadingConnectorScheduler)
        connector.manager = MagicMock()
        connector._step_region = None
        request = SimpleNamespace(request_id="r")
        connector._req_status = {"r": SimpleNamespace(num_locally_computed_tokens=0, req_context=ctx())}
        blocks = SimpleNamespace(blocks=())
        # Core can drop an external hit. This path still releases its plan.
        connector.update_state_after_alloc(request, blocks, 0)
        self.assertIsNone(connector._step_region)
        lock = connector.manager.lock
        lock.__exit__.assert_called_once()
        connector._acquire_step()
        try:
            connector.update_state_after_alloc(request, blocks, 0)
            self.assertIsNotNone(connector._step_region)
            self.assertEqual(lock.__enter__.call_count, 2)
            self.assertEqual(lock.__exit__.call_count, 1)
        finally:
            connector._release_step()
        connector.manager.commit_hits.side_effect = RuntimeError("release failed")
        with self.assertRaisesRegex(RuntimeError, "release failed"):
            connector.update_state_after_alloc(request, blocks, 0)
        self.assertIsNone(connector._step_region)
        self.assertEqual(lock.__exit__.call_count, 3)

    def test_each_pool_numbers_its_own_chunks_and_the_offer_keeps_its_order(self):
        both = pgs.PerGroupCPUOffloadingManager({0: pool(), 1: pool()}, 0, None)
        alone = {0: pool(), 1: pool()}
        want = {}
        for n, offer in enumerate(([key(1, 0)], [key(2, 1), key(2, 0), key(3, 1)], [key(4, 0), key(5, 1)])):
            c = ctx(f"r{n}")
            out = self.store(both, offer, c)
            self.assertEqual(out.keys_to_store, offer)
            for g in (0, 1):
                mine = [k for k in offer if k[-1] == g]
                if mine:
                    one = alone[g].prepare_store(mine, c, trigger=TRIGGER)
                    alone[g].on_step_end(StepEndContext(transfers=[
                        CompletedTransfer(keys=mine, req_context=c, trigger=TRIGGER, success=True)]))
                    want.update(zip(mine, one.store_spec.block_ids.tolist()))
            self.assertEqual(out.store_spec.block_ids.tolist(), [want[k] for k in offer])
        # the two pools hand out the same chunk numbers: only the key's group tells them apart
        self.assertEqual(want[key(1, 0)], want[key(2, 1)])
        ask = [key(5, 1), key(1, 0), key(2, 1), key(4, 0)]
        c = ctx("load")
        self.assertEqual(both.prepare_load(ask, c).block_ids.tolist(), [want[k] for k in ask])

    def test_chunks_that_are_already_stored_are_an_empty_output_not_a_failure(self):
        both = pgs.PerGroupCPUOffloadingManager({0: pool(), 1: pool()}, 0, None)
        offer = [key(1, 0), key(1, 1)]
        self.store(both, offer, ctx("first"))
        out = both.prepare_store(offer, ctx("again"), trigger=TRIGGER)
        self.assertIsNotNone(out)
        self.assertEqual((out.keys_to_store, out.keys_to_retry, out.evicted_keys), ([], [], []))
        self.assertEqual(out.store_spec.block_ids.tolist(), [])
        out = both.prepare_store([], ctx("nothing"), trigger=TRIGGER)
        self.assertEqual((out.keys_to_store, out.keys_to_retry), ([], []))

    def test_a_pool_that_cannot_store_has_its_keys_retried(self):
        both = pgs.PerGroupCPUOffloadingManager({0: pool(), 1: NoRoom()}, 0, None)
        out = both.prepare_store([key(1, 1), key(1, 0), key(2, 1)], ctx(), trigger=TRIGGER)
        self.assertEqual(out.keys_to_store, [key(1, 0)])
        self.assertEqual(out.keys_to_retry, [key(1, 1), key(2, 1)])
        # every pool that was asked failed: the store failed
        self.assertIsNone(both.prepare_store([key(3, 1)], ctx("b"), trigger=TRIGGER))

    def test_a_full_pool_evicts_its_own_chunks_only(self):
        both = pgs.PerGroupCPUOffloadingManager({0: pool(8), 1: pool(2)}, 0, None)
        for n in range(4):
            c = ctx(f"r{n}")
            out = self.store(both, [key(n, 0), key(n, 1)], c)
            self.assertEqual(out.keys_to_store, [key(n, 0), key(n, 1)])
            self.assertTrue(all(k[-1] == 1 for k in out.evicted_keys), out.evicted_keys)
            both.on_request_finished(c)

    def test_a_failed_transfer_frees_its_chunks_in_both_pools(self):
        both = pgs.PerGroupCPUOffloadingManager({0: pool(), 1: pool()}, 0, None)
        offer = [key(1, 0), key(1, 1)]
        c = ctx("fails")
        out = both.prepare_store(offer, c, trigger=TRIGGER)
        done(both, out.keys_to_store, c, success=False)
        out = both.prepare_store(offer, ctx("again"), trigger=TRIGGER)
        self.assertEqual(out.keys_to_store, offer)


def offloading_config(cpu_bytes, share=None, pages=((16, None, 1024), (16, 1, 65536), (16, 1, 65536)), **more):
    extra = {"spec_name": "PerGroupCPUOffloadingSpec", **more}
    if cpu_bytes is not None:
        extra["cpu_bytes_to_use"] = cpu_bytes
    if share is not None:
        extra["mamba_budget_share"] = share
    return OffloadingConfig(
        groups=tuple(OffloadingGroupConfig(tokens_per_block=t, layer_names=(f"layer.{i}",), group_id=i,
                                           sliding_window_size_in_chunks=w, page_size_bytes=p)
                     for i, (t, w, p) in enumerate(pages)),
        worker_kv_bytes_per_block=8, enable_kv_cache_events=False, extra_config=extra, engine_id="test",
        model=OffloadingModelConfig(name="test", dtype="float16", max_model_len=4096),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(rank=0, world_size=1, local_world_size=1, tp_size=1, pp_size=1, pcp_size=1,
                                          dcp_size=1, data_parallel_index=0, data_parallel_size=1,
                                          data_parallel_rank_local=None, is_parallelism_agnostic=False),
        replicated_layout=False, canonical_layout=False)


class Budget(unittest.TestCase):
    def test_the_share_splits_the_bytes_between_the_index_and_the_checkpoints(self):
        with patch.object(pgs.logger, "warning") as warn:
            spec = pgs.PerGroupCPUOffloadingSpec(offloading_config(1 << 20))
            self.assertEqual(spec.group_num_chunks, [512, 4, 4])       # half for the index, a quarter per GDN group
            spec = pgs.PerGroupCPUOffloadingSpec(offloading_config(1 << 20, share=0.25))
            self.assertEqual(spec.group_num_chunks, [768, 2, 2])
            self.assertEqual(warn.call_count, 0)

    def test_a_share_outside_0_to_1_is_refused(self):
        for share in (0, 1, 1.5, -0.1):
            with self.assertRaises(ValueError, msg=share):
                pgs.PerGroupCPUOffloadingSpec(offloading_config(1 << 20, share=share))

    def test_a_pool_below_one_chunk_holds_one_and_says_so(self):
        with patch.object(pgs.logger, "warning") as warn:
            spec = pgs.PerGroupCPUOffloadingSpec(offloading_config(1 << 17))   # 32 KiB for each 64 KiB checkpoint
            self.assertEqual(spec.group_num_chunks, [64, 1, 1])
            self.assertEqual(warn.call_count, 2)

    def test_the_pools_by_tokens_and_states(self):
        with patch.object(pgs.logger, "warning") as warn:
            spec = pgs.PerGroupCPUOffloadingSpec(offloading_config(None, index_tokens=1000, window_states=6))
            self.assertEqual(spec.group_num_chunks, [63, 6, 6])        # 1000 tokens in chunks of 16, six states a group
            self.assertEqual(warn.call_count, 0)

    def test_tokens_and_states_come_together_and_without_the_bytes(self):
        for more in ({"index_tokens": 1000}, {"window_states": 6}, {"index_tokens": -1, "window_states": 6}):
            with self.assertRaises(ValueError, msg=more):
                pgs.PerGroupCPUOffloadingSpec(offloading_config(None, **more))
        with self.assertRaises(ValueError):
            pgs.PerGroupCPUOffloadingSpec(offloading_config(1 << 20, index_tokens=1000, window_states=6))
        with self.assertRaises(ValueError):
            pgs.PerGroupCPUOffloadingSpec(offloading_config(None, share=0.5, index_tokens=1000, window_states=6))
        with self.assertRaises(ValueError):
            pgs.PerGroupCPUOffloadingSpec(offloading_config(None))


BLOCKS, TOKENS = 6, 16


def hisparse_pool():
    """A block-outermost device pool as HiSparse lays it out: every group's layers are views into blocks of the
    largest page, here the index's 16,384 bytes, and the GDN layer's page is 320 of them."""
    index = AttentionSpec(block_size=TOKENS, num_kv_heads=4, head_size=64, dtype=torch.float16)
    gdn = MambaSpec(block_size=TOKENS, shapes=((4, 8), (16, 8)), dtypes=(torch.float16, torch.float16))
    block = index.page_size_bytes
    assert gdn.page_size_bytes < block
    groups = [KVCacheGroup.from_layers({"index": KVCacheLayerConfig(FullAttentionManager.config(), index)},
                                       role=KVCacheGroupRole.HISPARSE_INDEXER),
              KVCacheGroup.from_layers({"gdn": KVCacheLayerConfig(MambaManager.config(), gdn)})]
    config = KVCacheConfig(
        num_blocks=BLOCKS,
        kv_cache_tensors=[KVCacheTensor(size=block * BLOCKS, layers=["index"], layer_stride=block, block_stride=block),
                          KVCacheTensor(size=block * BLOCKS, layers=["gdn"], layer_stride=gdn.page_size_bytes,
                                        block_stride=block)],
        kv_cache_groups=groups)
    caches = allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout.BLNHC, [TOKENS, TOKENS])
    return dataclasses.replace(config, hisparse_host_num_blocks=4), caches, gdn.page_size_bytes


def registered(config, caches):
    spec = MagicMock(spec=OffloadingSpec)
    spec.replicated_layout = False
    spec.async_init = False
    spec.config = MagicMock()
    spec.config.replicated_layout = False
    spec.config.canonical_layout = False
    spec.config.parallel.rank = 0
    spec.config.parallel.local_world_size = 1
    vllm_config = MagicMock()
    for name in ("tensor_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size",
                 "cp_kv_cache_interleave_size", "world_size"):
        setattr(vllm_config.parallel_config, name, 1)
    vllm_config.parallel_config.rank = 0
    vllm_config.model_config.get_total_num_kv_heads.return_value = 4
    OffloadingConnectorWorker(spec=spec, vllm_config=vllm_config, kv_cache_config=config).register_kv_caches(caches)
    return spec.get_worker.call_args[0][0]


class Addresses(unittest.TestCase):
    def test_the_index_and_the_gdn_groups_are_offloaded_under_hisparse(self):
        config, _, _ = hisparse_pool()
        self.assertEqual(get_offloading_group_ids(config), (0, 1))

    def test_a_gdn_block_is_a_pool_block_further_on(self):
        config, caches, page = hisparse_pool()
        canonical = registered(config, caches)
        self.assertEqual(len(canonical.group_data_refs), 2)
        (ref,) = canonical.group_data_refs[1]
        self.assertEqual(ref.page_size_bytes, page)
        rows = canonical.tensors[ref.tensor_idx].tensor
        for b in range(BLOCKS):
            self.assertEqual(rows.data_ptr() + b * rows.stride(0), caches["gdn"][b].data_ptr(), b)
        # what a load writes to block 3 arrives in block 3 and nowhere else
        rows[3, :page] = 1
        gdn = caches["gdn"]
        self.assertTrue((gdn[3] != 0).all())
        self.assertFalse(gdn[:3].any() or gdn[4:].any())
        # the groups lie over each other in the pool, so the index sees block 3 change too, and no other block
        index = caches["index"]
        self.assertFalse(index[:3].any() or index[4:].any())



class ResidentImportAdmissionCap(unittest.TestCase):
    """HiSparseResidentManager must cap uncached post-import tail pages when apply_admission_cap=True."""

    def _manager(self, block_size=1472, max_in_flight=2048, max_model_len=524288):
        cfg = HiSparseResidentManager.config()
        max_adm = HiSparseResidentManager.max_admission_blocks(
            cfg, block_size, max_in_flight, max_model_len
        )
        spec = HiSparsePageSpec(block_size=block_size, page_size=1507328)
        group = KVCacheGroup(
            kv_cache_specs={"layer_3_resident": spec},
            manager_config=cfg,
            block_size=block_size,
        )
        pool = MagicMock()
        pool.null_block = MagicMock(block_id=0)
        return HiSparseResidentManager(
            kv_cache_group=group,
            block_pool=pool,
            enable_caching=False,
            kv_cache_group_id=2,
            scheduler_block_size=block_size,
            max_admission_blocks_per_request=max_adm,
        )

    def test_partial_external_hit_caps_tail_at_admission(self):
        mgr = self._manager()
        # 14.7K external hit on a 150K prompt: 92 uncached tail pages -> capped to 2 (+1 tail = 3)
        self.assertEqual(
            mgr.get_num_blocks_to_allocate("r", 150_000, (), 14_720, 0, 150_000, apply_admission_cap=True),
            3,
        )

    def test_partial_external_hit_uncapped_for_per_step_alloc(self):
        mgr = self._manager()
        self.assertEqual(
            mgr.get_num_blocks_to_allocate("r", 150_000, (), 14_720, 0, 150_000, apply_admission_cap=False),
            93,
        )

    def test_full_external_hit_and_short_tail_unchanged(self):
        mgr = self._manager()
        self.assertEqual(
            mgr.get_num_blocks_to_allocate("r", 14_720, (), 14_720, 0, 14_720, apply_admission_cap=True),
            1,
        )
        self.assertEqual(
            mgr.get_num_blocks_to_allocate("r", 15_720, (), 14_720, 0, 15_720, apply_admission_cap=True),
            2,
        )


if __name__ == "__main__":
    unittest.main()
