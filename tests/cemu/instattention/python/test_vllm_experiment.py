import json
from pathlib import Path
import tempfile
import unittest

from experiments.config import load_experiment_config
from experiments.softmax_ratio import sparf_softmax_shapes
from opt_inputs import prepare_prompt
from vllm_adapter.experiment import validate_local_snapshot, write_b8_runtime
from vllm_adapter.llama_smoke import check_smoke


TEMPLATE = Path(__file__).resolve().parents[1] / "experiments/configs/opt13b_sparf_1csd.json"


class ExperimentTest(unittest.TestCase):
    def test_snapshot_distinguishes_download_cache_from_model_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            cache = root / ".cache/huggingface/download"
            cache.mkdir(parents=True)
            (cache / "old.incomplete").touch()
            with self.assertRaisesRegex(ValueError, "no local model weights"):
                validate_local_snapshot(root)
            (root / "model.safetensors").write_bytes(b"weights")
            validate_local_snapshot(root)
            partial = root / "model.safetensors.incomplete"
            partial.touch()
            with self.assertRaisesRegex(ValueError, "incomplete local model file"):
                validate_local_snapshot(root)
            partial.unlink()
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"layer": "missing.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "missing.safetensors"):
                validate_local_snapshot(root)

    def test_tinyllama_b16_context_and_bos_without_pad(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            checkpoint = dict(model_type="llama", num_hidden_layers=22, hidden_size=2048,
                              num_attention_heads=32, num_key_value_heads=4, intermediate_size=5632,
                              max_position_embeddings=2048, vocab_size=32000, bos_token_id=1)
            config.write_text(json.dumps(checkpoint))
            prompt, _ = prepare_prompt(root, 16, 1024, 16)
            self.assertEqual(prompt.shape, (16, 1024))
            self.assertTrue((prompt[:, 0] == 1).all())
            runtime = root / "runtime.json"
            write_b8_runtime(TEMPLATE, root, runtime, prompt_length=1024, batch_size=16)
            experiment = load_experiment_config(runtime)
            self.assertEqual((experiment.model.num_layers, experiment.model.num_kv_heads,
                              experiment.model.head_dim), (22, 4, 64))
            self.assertEqual(list(experiment.workload.batch_sizes), [16])
            config.write_text(json.dumps(dict(checkpoint, pad_token_id=1)))
            with self.assertRaisesRegex(ValueError, "unpadded"):
                prepare_prompt(root, 16, 1024, 16)

    def test_opt_runtime_preserved_and_llama_uses_distinct_ratio_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            runtime = root / "runtime.json"
            config.write_text(json.dumps(dict(model_type="opt", num_hidden_layers=40,
                                              num_attention_heads=40, hidden_size=5120,
                                              ffn_dim=20480, max_position_embeddings=2048)))
            write_b8_runtime(TEMPLATE, root, runtime)
            self.assertEqual(runtime.read_bytes(), TEMPLATE.read_bytes())
            write_b8_runtime(TEMPLATE, root, runtime, batch_size=16)
            b16 = load_experiment_config(runtime)
            self.assertEqual(list(b16.workload.batch_sizes), [16])
            self.assertEqual((b16.workload.prompt_length, b16.workload.decode_length), (1024, 16))
            write_b8_runtime(TEMPLATE, root, runtime, prompt_length=512, batch_size=32)
            short = load_experiment_config(runtime).workload
            self.assertEqual((list(short.batch_sizes), short.prompt_length, short.decode_length),
                             ([32], 512, 16))
            write_b8_runtime(TEMPLATE, root, runtime, 256)
            experiment = load_experiment_config(runtime)
            self.assertEqual(experiment.workload.prompt_length, 256)
            self.assertEqual(experiment.model.num_kv_heads, 40)
            with self.assertRaisesRegex(ValueError, "context"):
                write_b8_runtime(TEMPLATE, root, runtime, 2048)
            config.write_text(json.dumps(dict(model_type="opt", num_hidden_layers=12,
                                              num_attention_heads=12, hidden_size=768,
                                              ffn_dim=3072, max_position_embeddings=2048)))
            write_b8_runtime(TEMPLATE, root, runtime)
            small = load_experiment_config(runtime).model
            self.assertEqual((small.num_layers, small.num_kv_heads, small.head_dim), (12, 12, 64))
            config.write_text(json.dumps(dict(model_type="llama", num_hidden_layers=32,
                                              num_attention_heads=32, num_key_value_heads=8,
                                              hidden_size=4096, intermediate_size=14336,
                                              max_position_embeddings=131072)))
            write_b8_runtime(TEMPLATE, root, runtime)
            experiment = load_experiment_config(runtime)
            model = experiment.model
            self.assertEqual((model.num_layers, model.num_query_heads, model.num_kv_heads,
                              model.head_dim, model.dtype), (32, 32, 8, 128, "float16"))
            self.assertEqual(experiment.instcsd, load_experiment_config(TEMPLATE).instcsd)
            shapes = sparf_softmax_shapes([8], model.num_query_heads, 1024, 16, 8)
            self.assertEqual({width for width, _ in shapes}, {256})
            for length in (256, 1024, 2048):
                write_b8_runtime(TEMPLATE, root, runtime, length)
                workload = load_experiment_config(runtime).workload
                self.assertEqual((workload.prompt_length, workload.decode_length), (length, 16))
                self.assertEqual(list(workload.batch_sizes), [8])

    def test_smoke_requires_matching_tokens_and_device_work(self):
        output = dict(prompt_token_ids=[128000, 42], token_ids=[1, 2, 3, 4])
        drain = dict(attention_exec_count=96, statistics=dict(
            client_append_commands=128, sealed=1, failed=0))
        native = dict(outputs=[output])
        cemu = dict(outputs=[dict(output)], drain=[drain])
        check_smoke(native, cemu, 32)
        cemu["outputs"][0]["token_ids"] = [4, 3, 2, 1]
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_smoke(native, cemu, 32)
        cemu["outputs"][0] = output
        drain["attention_exec_count"] = 0
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            check_smoke(native, cemu, 32)
