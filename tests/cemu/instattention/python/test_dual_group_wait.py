from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np

from vllm_adapter.serial_heads import HeadDevices, HeadStores


class GroupWaitTest(unittest.TestCase):
    def test_sharded_endpoints(self):
        from vllm_adapter.experiment import shard_endpoints
        from vllm_adapter.session import Config

        peers = shard_endpoints(4, "test")
        base = dict(fdm_directory="/mnt/fdm0/test", program_path="attention", aggregate_program="aggregate")
        self.assertEqual(Config(**base, additional_csds=peers).csd_count, 4)
        for invalid in (peers[:2], [peers[0], peers[1], peers[1]]):
            with self.assertRaises(ValueError):
                Config(**base, additional_csds=invalid)

    def test_kv_submissions_precede_both_waits_even_on_failure(self):
        history = []

        class Store:
            heads = 1
            decode_row_capacity = 32

            def write(self):
                history.append(("submit", self))

            def drain_writes(self):
                history.append(("wait", self))
                if self is stores[1]:
                    raise RuntimeError("failed CQE")

            @contextmanager
            def prepare_append(self, *args, **kwargs):
                yield self.write, (b"", None)
                history.append(("published", self))

        stores = [Store(), Store()]
        data = np.ones((1, 2, 4))
        with patch("_cemu_client.write_kv_shards_serial", lambda commands: [client.write() for client, *_ in commands]):
            with self.assertRaisesRegex(RuntimeError, "failed CQE"):
                HeadStores(stores, True).append_batch(0, 0, data, data)
        self.assertEqual(history, [("submit", stores[0]), ("submit", stores[1]),
                                   ("wait", stores[1]), ("wait", stores[0])])

    def test_quad_grouped_append_routes_each_batch_row_before_wait(self):
        history = []
        data = np.arange(2 * 40 * 4).reshape(1, 80, 4)

        class Store:
            heads = 10
            decode_row_capacity = 32

            @contextmanager
            def prepare_append(store, stream, token, keys, values, **kwargs):
                index = stores.index(store)
                expected = data.reshape(2, 40, 4)[:, index * 10:(index + 1) * 10].reshape(1, 20, 4)
                self.assertEqual(stream, 30)
                np.testing.assert_array_equal(keys, expected)
                np.testing.assert_array_equal(values, expected + 1)
                yield store.write, (b"", None)

            def write(store):
                history.append(("submit", store))

            def drain_writes(store):
                history.append(("wait", store))

        stores = [Store() for _ in range(4)]
        with patch("_cemu_client.write_kv_shards_serial", lambda commands: [client.write() for client, *_ in commands]):
            HeadStores(stores, True).append_batch(120, 1, data, data + 1, decode_rows=(0, 1))
        self.assertEqual(history, [("submit", store) for store in stores] + [("wait", store) for store in reversed(stores)])

    def test_quad_exec_barrier(self):
        self.check_exec_group(4)

    def test_exec_group_before_collect_and_no_partial_output_on_exec_failure(self):
        self.check_exec_group(2)

    def check_exec_group(self, count):
        history = []

        class Device:
            @contextmanager
            def prepared_group_decode(self, part, *args, **kwargs):
                history.append("prepare")
                yield part

            def execute_prepared_group(self, pairs):
                self.pair_count = len(pairs)
                history.append("exec_all")
                if failure:
                    raise RuntimeError("failed EXEC")

            def collect_decode(self, part):
                history.append("read")
                return part

        devices = [Device() for _ in range(count)]
        router = HeadDevices(devices, True)
        query = np.arange(16).reshape(2, 4, 2)
        for failure in (False, True):
            history.clear()
            output = np.full_like(query, -1)
            if failure:
                with self.assertRaisesRegex(RuntimeError, "failed EXEC"):
                    router.run_decode(query, 0, 1, query, batch_rows=[], output=output)
                self.assertTrue(np.all(output == -1))
                self.assertEqual(history, ["prepare"] * count + ["exec_all"])
            else:
                router.run_decode(query, 0, 1, query, batch_rows=[], output=output)
                np.testing.assert_equal(output, query)
                self.assertEqual(history, ["prepare"] * count + ["exec_all"] + ["read"] * count)
            self.assertEqual(devices[0].pair_count, count)
        self.assertEqual(router.decode_count, 1)
