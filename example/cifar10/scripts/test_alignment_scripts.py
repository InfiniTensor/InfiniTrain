"""Unit tests for strict alignment verification, trace diagnostics, and B1 benchmarking."""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from model_configs import save_infinitrain_state_dict
import benchmark_pytorch as bp
from check_depthwise_scale import scale_residual
import diagnose_activation_replay as replay
import diagnose_bn_inputs as bn_inputs
import diagnose_cpu_rollout as rollout
import export_pytorch_ref as exp
import run_paired_bench as rpb
import verify_alignment as va
from verify_bench_matrix import verify_pair


def _write_minimal_bundle(
    ref_dir: Path,
    act_dir: Path,
    *,
    ref_tensors: dict[str, torch.Tensor] | None = None,
    act_tensors: dict[str, torch.Tensor] | None = None,
    ref_losses: list[float] | None = None,
    act_losses: list[float] | None = None,
    schema: list[dict[str, object]] | None = None,
    write_ref_meta: bool = True,
    write_act_meta: bool = True,
    num_steps: int | None = None,
) -> None:
    ref_dir.mkdir(parents=True, exist_ok=True)
    act_dir.mkdir(parents=True, exist_ok=True)

    if ref_tensors is None:
        ref_tensors = {
            "train_logits": torch.tensor([[1.0, -0.5, 0.25]], dtype=torch.float32),
            "eval_logits": torch.tensor([[0.8, -0.2, 0.1]], dtype=torch.float32),
            "loss": torch.tensor(1.25, dtype=torch.float32),
            "grad.w": torch.tensor([1.0, 2.0], dtype=torch.float32),
            "step1_param.w": torch.tensor([0.9, 1.8], dtype=torch.float32),
            "step1_bn.bn.running_mean": torch.tensor([0.1, -0.1], dtype=torch.float32),
            "step1_bn.bn.running_var": torch.tensor([1.0, 1.1], dtype=torch.float32),
            "step1_bn.bn.num_batches_tracked": torch.tensor(1, dtype=torch.int64),
        }
    if act_tensors is None:
        act_tensors = {k: v.clone() for k, v in ref_tensors.items()}

    save_infinitrain_state_dict(ref_dir / "ref_step0.bin", ref_tensors)
    save_infinitrain_state_dict(act_dir / "actual_step0.bin", act_tensors)

    if schema is None:
        schema = [
            {"key": "w", "kind": "parameter", "shape": [2], "dtype": "float32"},
            {
                "key": "bn.running_mean",
                "kind": "buffer",
                "shape": [2],
                "dtype": "float32",
            },
            {
                "key": "bn.running_var",
                "kind": "buffer",
                "shape": [2],
                "dtype": "float32",
            },
            {
                "key": "bn.num_batches_tracked",
                "kind": "buffer",
                "shape": [],
                "dtype": "int64",
            },
        ]

    if ref_losses is None:
        ref_losses = [1.25, 1.20, 1.15]
    if act_losses is None:
        act_losses = list(ref_losses)

    if write_ref_meta:
        meta: dict[str, object] = {
            "model": "tiny_test",
            "device": "cpu",
            "num_steps": len(ref_losses) if num_steps is None else num_steps,
            "step_losses": ref_losses,
            "state_dict_schema": schema,
        }
        (ref_dir / "ref_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
    if write_act_meta:
        act_meta = {
            "model": "tiny_test",
            "device": "cpu",
            "step_losses": act_losses,
        }
        (act_dir / "actual_meta.json").write_text(
            json.dumps(act_meta, indent=2), encoding="utf-8"
        )


class TestStrictAlignmentValidator(unittest.TestCase):
    def test_loss_trend_reversal_inside_relative_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref, act = Path(tmp) / "ref", Path(tmp) / "act"
            for losses, expected in (
                ([1.25, 1.251], False),
                ([1.25, 1.249], True),
                ([1.25, 1.25], False),
            ):
                _write_minimal_bundle(
                    ref, act, ref_losses=[1.25, 1.248], act_losses=losses
                )
                ok, rows, steps = va.verify_model_alignment(ref, act, "cpu")
                self.assertEqual(ok, expected)
                self.assertTrue(all(r["passed"] for r in steps))
                self.assertEqual(va.summarize_records(rows, steps)["strict_passed"], ok)

    def test_evaluate_rule_strict_default_rejects_near_zero_rel_l2(self) -> None:
        # Official rule: rel_l2 <= 1e-4 must FAIL even when max_abs <= 1e-6.
        passed, rule = va.evaluate_rule(
            max_abs=1e-8, rel_l2=1.5, threshold_cfg={"rel_l2": 1e-4}
        )
        self.assertFalse(passed)
        self.assertNotIn("or max_abs", rule)

        # Engineering diagnostic mode explicitly opt-in.
        eng_passed, eng_rule = va.evaluate_rule(
            max_abs=1e-8,
            rel_l2=1.5,
            threshold_cfg={"rel_l2": 1e-4},
            allow_zero_ref_atol=True,
        )
        self.assertTrue(eng_passed)
        self.assertIn("max_abs<=", eng_rule)

    def test_evaluate_rule_boundaries_and_nonfinite(self) -> None:
        # Exact threshold equality passes; slightly above fails.
        self.assertTrue(va.evaluate_rule(1e-4, 0.0, {"max_abs": 1e-4})[0])
        self.assertFalse(va.evaluate_rule(1e-4 + 1e-12, 0.0, {"max_abs": 1e-4})[0])
        self.assertTrue(va.evaluate_rule(0.0, 1e-3, {"rel_l2": 1e-3})[0])
        self.assertFalse(va.evaluate_rule(0.0, 1e-3 + 1e-12, {"rel_l2": 1e-3})[0])

        # CUDA logits dual threshold: both max_abs and rel_l2 must pass.
        cuda_cfg = {"max_abs": 1e-3, "rel_l2": 1e-4}
        self.assertTrue(va.evaluate_rule(1e-3, 1e-4, cuda_cfg)[0])
        self.assertFalse(va.evaluate_rule(1e-3 + 1e-9, 1e-5, cuda_cfg)[0])
        self.assertFalse(va.evaluate_rule(1e-5, 1e-4 + 1e-9, cuda_cfg)[0])

        # Non-finite or negative errors must always fail.
        for bad in (float("nan"), float("inf"), float("-inf"), -1e-6):
            self.assertFalse(va.evaluate_rule(bad, 0.0, {"max_abs": 1e-4})[0])
            self.assertFalse(va.evaluate_rule(0.0, bad, {"rel_l2": 1e-4})[0])

    def test_compute_error_stats_rejects_nonfinite_and_empty(self) -> None:
        a = torch.tensor([1.0, float("nan")], dtype=torch.float32)
        b = torch.tensor([1.0, 2.0], dtype=torch.float32)
        with self.assertRaises(ValueError):
            va.compute_error_stats(a, b)
        with self.assertRaises(ValueError):
            va.compute_error_stats(b, a)
        with self.assertRaises(ValueError):
            va.compute_error_stats(torch.tensor([float("inf")]), torch.tensor([1.0]))
        with self.assertRaises(ValueError):
            va.compute_error_stats(torch.empty(0), torch.empty(0))

    def test_missing_train_or_eval_logits_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for missing_key in ("train_logits", "eval_logits"):
                ref_dir = Path(tmp) / f"ref_{missing_key}"
                act_dir = Path(tmp) / f"act_{missing_key}"
                ref_t = {
                    "train_logits": torch.tensor([[1.0, 0.0]]),
                    "eval_logits": torch.tensor([[1.0, 0.0]]),
                    "loss": torch.tensor(0.5),
                    "grad.w": torch.tensor([1.0, 2.0]),
                    "step1_param.w": torch.tensor([0.9, 1.8]),
                    "step1_bn.bn.running_mean": torch.tensor([0.0, 0.0]),
                    "step1_bn.bn.running_var": torch.tensor([1.0, 1.0]),
                }
                del ref_t[missing_key]
                act_t = {k: v.clone() for k, v in ref_t.items()}
                _write_minimal_bundle(
                    ref_dir, act_dir, ref_tensors=ref_t, act_tensors=act_t
                )
                with self.assertRaises((KeyError, ValueError)):
                    va.verify_model_alignment(ref_dir, act_dir, "cpu")

    def test_missing_grads_on_both_sides_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "ref"
            act_dir = Path(tmp) / "act"
            tensors = {
                "train_logits": torch.tensor([[1.0, 0.0]]),
                "eval_logits": torch.tensor([[1.0, 0.0]]),
                "loss": torch.tensor(0.5),
                "step1_param.w": torch.tensor([0.9, 1.8]),
                "step1_bn.bn.running_mean": torch.tensor([0.0, 0.0]),
                "step1_bn.bn.running_var": torch.tensor([1.0, 1.0]),
            }
            _write_minimal_bundle(
                ref_dir, act_dir, ref_tensors=tensors, act_tensors=tensors
            )
            with self.assertRaises((KeyError, ValueError)):
                va.verify_model_alignment(ref_dir, act_dir, "cpu")

    def test_missing_meta_or_empty_loss_or_nan_loss_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Missing actual_meta.json must not silently skip multi-step check.
            r1, a1 = Path(tmp) / "r1", Path(tmp) / "a1"
            _write_minimal_bundle(r1, a1, write_act_meta=False)
            with self.assertRaises((FileNotFoundError, ValueError)):
                va.verify_model_alignment(r1, a1, "cpu")

            # Empty step_losses must raise ValueError.
            r2, a2 = Path(tmp) / "r2", Path(tmp) / "a2"
            _write_minimal_bundle(r2, a2, ref_losses=[], act_losses=[])
            with self.assertRaises(ValueError):
                va.verify_model_alignment(r2, a2, "cpu")

            # Non-finite step_losses must raise ValueError.
            r3, a3 = Path(tmp) / "r3", Path(tmp) / "a3"
            _write_minimal_bundle(
                r3, a3, ref_losses=[1.0, 1.0], act_losses=[1.0, float("nan")]
            )
            with self.assertRaises(ValueError):
                va.verify_model_alignment(r3, a3, "cpu")

    def test_near_zero_ref_grad_fails_strict_but_marks_engineering_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir, act_dir = Path(tmp) / "ref", Path(tmp) / "act"
            ref_t = {
                "train_logits": torch.tensor([[1.0, 0.0]]),
                "eval_logits": torch.tensor([[1.0, 0.0]]),
                "loss": torch.tensor(0.5),
                "grad.w": torch.tensor([1e-9, -1e-9], dtype=torch.float32),
                "step1_param.w": torch.tensor([0.9, 1.8]),
                "step1_bn.bn.running_mean": torch.tensor([0.0, 0.0]),
                "step1_bn.bn.running_var": torch.tensor([1.0, 1.0]),
            }
            act_t = {k: v.clone() for k, v in ref_t.items()}
            act_t["grad.w"] = torch.tensor([-1e-9, 1e-9], dtype=torch.float32)
            _write_minimal_bundle(
                ref_dir, act_dir, ref_tensors=ref_t, act_tensors=act_t
            )
            passed, records, _ = va.verify_model_alignment(ref_dir, act_dir, "cpu")
            self.assertFalse(passed)
            grad_rec = [r for r in records if r.name == "grad.w"][0]
            self.assertFalse(grad_rec.passed)
            self.assertTrue(grad_rec.engineering_passed)
            self.assertGreater(grad_rec.rel_l2, 1.0)
            self.assertLess(grad_rec.max_abs, 1e-6)
            self.assertTrue(math.isfinite(grad_rec.ref_l2))
            self.assertLess(grad_rec.ref_l2, 1e-8)

    def test_cli_exit_codes_0_1_2(self) -> None:
        script = SCRIPTS_DIR / "verify_alignment.py"
        with tempfile.TemporaryDirectory() as tmp:
            # Case 0: exact PASS -> exit 0
            r0, a0 = Path(tmp) / "r0", Path(tmp) / "a0"
            j0 = Path(tmp) / "out0.json"
            _write_minimal_bundle(r0, a0)
            p0 = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "align",
                    "--ref-dir",
                    str(r0),
                    "--actual-dir",
                    str(a0),
                    "--device",
                    "cpu",
                    "--json-out",
                    str(j0),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p0.returncode, 0, p0.stderr)
            payload0 = json.loads(j0.read_text(encoding="utf-8"))
            self.assertTrue(payload0["passed"])
            self.assertTrue(payload0["strict_passed"])
            self.assertTrue(payload0["engineering_passed"])

            # Case 1: numeric exceed -> exit 1 with complete JSON
            r1, a1 = Path(tmp) / "r1", Path(tmp) / "a1"
            j1 = Path(tmp) / "out1.json"
            ref_t = {
                "train_logits": torch.tensor([[1.0, 0.0]]),
                "eval_logits": torch.tensor([[1.0, 0.0]]),
                "loss": torch.tensor(0.5),
                "grad.w": torch.tensor([1.0, 2.0]),
                "step1_param.w": torch.tensor([0.9, 1.8]),
                "step1_bn.bn.running_mean": torch.tensor([0.0, 0.0]),
                "step1_bn.bn.running_var": torch.tensor([1.0, 1.0]),
            }
            act_t = {k: v.clone() for k, v in ref_t.items()}
            act_t["grad.w"] = torch.tensor([1.05, 2.0])
            _write_minimal_bundle(r1, a1, ref_tensors=ref_t, act_tensors=act_t)
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "align",
                    "--ref-dir",
                    str(r1),
                    "--actual-dir",
                    str(a1),
                    "--device",
                    "cpu",
                    "--json-out",
                    str(j1),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 1, p1.stderr)
            payload1 = json.loads(j1.read_text(encoding="utf-8"))
            self.assertFalse(payload1["passed"])
            self.assertFalse(payload1["strict_passed"])

            # Case 2: missing file -> exit 2 (structural/runtime error)
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "align",
                    "--ref-dir",
                    str(Path(tmp) / "nonexistent"),
                    "--actual-dir",
                    str(a0),
                    "--device",
                    "cpu",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 2, p2.stderr)


class TestA2TraceProbeAndB1Bench(unittest.TestCase):
    def test_conv_replay_resets_upstream_drift_and_removes_hooks(self):
        nn = torch.nn
        model = nn.Sequential(
            nn.Conv2d(1, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU6(),
            nn.Conv2d(1, 1, 1, bias=False),
            nn.BatchNorm2d(1),
        ).eval()
        x = torch.ones(1, 1, 1, 2)
        nn.init.ones_(model[0].weight)
        nn.init.constant_(model[3].weight, 2.0)
        before = model(x)
        actual = {
            "bn_input.1": 3 * x,
            "trace.1": 4 * x,
            "bn_input.4": 8 * x,
            "trace.4": 5 * x,
        }
        rows = [{"name": "1"}, {"name": "4"}]
        bn_inputs.replay_convolutions(model, x, actual, rows)
        self.assertEqual([r["replay_conv_max_abs"] for r in rows], [2.0, 0.0])
        with self.assertRaisesRegex(ValueError, "Unexpected BN order"):
            bn_inputs.replay_convolutions(model, x, actual, rows[::-1])
        self.assertTrue(torch.equal(before, model(x)))

    def test_bn_gate_replay_tracks_positions_not_just_counts(self):
        trace = torch.tensor([0.0, 1.0, 6.0, 5.0])
        output = torch.tensor([1.0, 1.0, 5.0, 5.0])
        same = torch.tensor([0.0, 0.0, 5.0, 5.0])
        row = bn_inputs.compare_gates(trace, output, same, capped=True)
        self.assertEqual(row["flips"], 2)
        self.assertEqual(row["same_input_flips"], 2)
        self.assertEqual(row["persistent_flips"], 1)
        row = bn_inputs.compare_gates(trace, output, same, capped=False)
        self.assertEqual(row["persistent_flips"], 0)

    def test_bn_replay_separates_input_and_variance_drift(self):
        bn = torch.nn.BatchNorm2d(1, momentum=0.25)
        initial = bn.running_var.clone()
        observed = torch.tensor([[[[1.0, 3.0]]]])
        reference = 2 * observed
        bn(reference)
        actual = torch.tensor([1.25])
        _, row = bn_inputs.compare_bn(bn, initial, reference, observed, actual)
        self.assertEqual(row["population_var_max_abs"], 3.0)
        self.assertEqual(row["unbiased_var_max_abs"], 6.0)
        self.assertEqual(row["running_var_max_abs"], 1.5)
        self.assertEqual(row["same_input_running_var_max_abs"], 0.0)
        self.assertEqual(row["fp64_running_var_max_abs"], 0.0)
        self.assertEqual(bn.running_var.item(), 2.75)
        for invalid in (torch.empty(0), torch.zeros(2), torch.tensor([float("nan")])):
            with self.assertRaises(ValueError):
                bn_inputs.maximum(actual, invalid)

    def test_rollout_rejects_incomplete_or_incompatible_runs(self):
        ref = dict(device="cpu", model="mobilenetv2", num_steps=2, step_losses=[1, 2])
        rollout.check_losses(ref, ref)
        for change in (
            dict(step_losses=[]),
            dict(step_losses=[1]),
            dict(step_losses=[1, float("nan")]),
            dict(model="resnet18"),
            dict(device="cuda"),
        ):
            with self.assertRaises(ValueError):
                rollout.check_losses(ref, {**ref, **change})

    def test_rollout_matches_torch_sgd_with_bn_and_weight_decay(self):
        for momentum in (0.0, 0.9):
            meta = dict(lr=0.1, momentum=momentum, weight_decay=0.0005)
            param = torch.nn.Parameter(torch.linspace(-2, 2, 33))
            opt = torch.optim.SGD([param], **meta)
            state = {"w": param.detach().clone(), "count": torch.tensor(0)}
            buffers = {}
            for step, grad in enumerate((0.9, -0.80999994, 0.25), start=1):
                param.grad = torch.full_like(param, grad)
                actual = {"grad.w": param.grad, "step1_bn.count": torch.tensor(step)}
                rollout.update_cpu(state, buffers, actual, meta, False)
                opt.step()
                self.assertTrue(torch.equal(state["w"], param))
                self.assertEqual(state["count"].item(), step)
                if momentum:
                    self.assertTrue(
                        torch.equal(buffers["w"], opt.state[param]["momentum_buffer"])
                    )
                else:
                    self.assertFalse(buffers)
            with self.assertRaisesRegex(ValueError, "Invalid gradient"):
                rollout.update_cpu(
                    state, buffers, {"grad.w": torch.ones(1)}, meta, True
                )

    def test_repeated_loss_never_replaces_original_reference(self):
        row = replay.loss_comparison(2, 4.0, 6.0, 5.0, 5.0)
        self.assertAlmostEqual(row["rollout_rel"], 0.5)
        self.assertAlmostEqual(row["repeat_rel"], 0.25)
        self.assertEqual(row["matched_rel"], 0)

    def test_depthwise_scale_identity_and_saturation(self):
        conv = torch.nn.Conv2d(2, 2, 1, groups=2, bias=False).double()
        x = torch.tensor([[[[0.0, 1.0]], [[0.0, 6.0]]]], dtype=torch.float64)
        weight = torch.ones_like(conv.weight)
        # Var([0, 1]) = 0.25, so eps / (var + eps) = 0.5.
        before = torch.tensor([1.0, 9.0])
        after = torch.tensor([2.0, 2.0])
        row = scale_residual(x, weight, conv, 0.25, before, after)
        self.assertEqual((row["checked"], row["saturated"]), (1, 1))
        self.assertEqual(row["rel_l2"], 0)
        for invalid in (x * 0 + 6, x * float("nan")):
            with self.assertRaises(ValueError):
                scale_residual(invalid, weight, conv, 0.25, before, after)

    def test_replay_preserves_forward_and_replaces_only_derivative(self) -> None:
        x = torch.tensor([-0.1, 0.0, 1.0, 5.9, 6.0, 6.1], requires_grad=True)
        actual = torch.tensor([0.1, 0.0, 1.0, 6.0, 5.9, 6.0])
        output = torch.nn.functional.relu6(x)
        value, flips = replay.replay_activation(x, output, actual, True)
        self.assertTrue(torch.equal(output, value))
        self.assertEqual(flips, 3)
        value.sum().backward()
        self.assertEqual(x.grad.tolist(), [1, 0, 1, 0, 1, 0])
        for bad in (actual[:1], actual + 1, actual * float("nan")):
            with self.assertRaises(ValueError):
                replay.replay_activation(x, output, bad, True)

    def test_replay_matches_fused_and_standalone_calls_and_removes_hooks(self):
        model = torch.nn.Sequential(
            torch.nn.BatchNorm2d(1), torch.nn.ReLU(), torch.nn.ReLU()
        )
        x = torch.tensor([[[[-1.0, 1.0]]]])
        with self.assertRaisesRegex(ValueError, "Missing or repeated"):
            replay.replay_forward(model, x, {})
        trace = {"0": x.relu(), "2": x.relu()}
        logits, layers = replay.replay_forward(model, x, trace)
        self.assertTrue(torch.equal(logits, model(x)))
        self.assertEqual([row["name"] for row in layers], ["0", "2"])
        self.assertEqual(sum(row["flips"] for row in layers), 0)

    def test_diagnose_layer_trace_detects_relu_flip_and_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref_trace = tmp_dir / "ref_trace.bin"
            act_trace = tmp_dir / "act_trace.bin"
            ref_sd = {
                "fwd.000.conv1": torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32),
                "fwd.001.bn1": torch.tensor([0.5, 1e-6, -0.5], dtype=torch.float32),
                "bwd.001.bn1": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
                "fwd.002.relu": torch.tensor([6.000001, 1.0]),
                "fwd.003.features.0.2:ReLU6": torch.tensor([6.0, 0.0]),
                "bwd.002.relu": torch.tensor([1.0]),
            }
            act_sd = {
                "fwd.000.conv1": ref_sd["fwd.000.conv1"].clone(),
                # Flip second element across 0 boundary without exceeding fwd_atol=1e-4
                "fwd.001.bn1": torch.tensor([0.5, -1e-6, -0.5], dtype=torch.float32),
                "bwd.001.bn1": torch.tensor([0.1, 0.25, 0.3], dtype=torch.float32),
                "fwd.002.relu": torch.tensor([5.999999, 1.0]),
                "fwd.003.features.0.2:ReLU6": torch.tensor([5.999999, 1e-6]),
                "bwd.002.relu": torch.tensor([1.5]),
            }
            save_infinitrain_state_dict(ref_trace, ref_sd)
            save_infinitrain_state_dict(act_trace, act_sd)
            rep = va.diagnose_layer_trace(ref_trace, act_trace)
            self.assertIsNone(rep["first_forward_divergence"])
            self.assertIsNotNone(rep["first_activation_mask_flip"])
            first = rep["first_activation_mask_flip"]
            self.assertEqual(first["name"], "fwd.003.features.0.2:ReLU6")
            self.assertEqual(first["relu6_mask_flips"], 2)
            self.assertIsNotNone(rep["first_backward_divergence"])
            self.assertEqual(rep["first_backward_divergence"]["name"], "bwd.002.relu")

    def test_export_model_alignment_hashes_and_layer_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ref_r18"
            meta = exp.export_model_alignment(
                model_name="resnet18",
                device_str="cpu",
                batch_size=1,
                image_size=32,
                num_steps=2,
                lr=0.1,
                momentum=0.9,
                weight_decay=5e-4,
                seed=42,
                output_dir=out_dir,
                dump_layer_trace=True,
            )
            self.assertEqual(len(meta["init_weights_sha256"]), 64)
            self.assertEqual(len(meta["inputs_sha256"]), 64)
            self.assertTrue(meta["layer_trace_exported"])
            self.assertTrue((out_dir / "ref_layer_trace.bin").exists())

    def test_benchmark_pytorch_cpu_constant_and_random_modes(self) -> None:
        rec_const = bp.run_benchmark(
            model_name="resnet18",
            device_str="cpu",
            dtype_str="float32",
            batch_size=2,
            image_size=32,
            warmup_steps=1,
            bench_steps=2,
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4,
            allow_tf32=False,
            input_mode="constant",
            seed=42,
        )
        self.assertTrue(rec_const["finite_ok"])
        self.assertTrue(rec_const["param_updated"])
        self.assertEqual(
            rec_const["deterministic_algorithms"],
            torch.are_deterministic_algorithms_enabled(),
        )
        self.assertEqual(rec_const["updated_steps"], 2)
        self.assertEqual(rec_const["skipped_steps"], 0)
        self.assertFalse(rec_const["grad_scaler"])
        self.assertFalse(rec_const["allow_tf32"])
        self.assertEqual(rec_const["input_mode"], "constant")

        rec_rand_a = bp.run_benchmark(
            model_name="resnet18",
            device_str="cpu",
            dtype_str="float32",
            batch_size=2,
            image_size=32,
            warmup_steps=1,
            bench_steps=1,
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4,
            allow_tf32=False,
            input_mode="random",
            seed=7,
        )
        bundle = tempfile.TemporaryDirectory()
        self.addCleanup(bundle.cleanup)
        root = Path(bundle.name)
        rec_rand_b = bp.run_benchmark(
            model_name="resnet18",
            device_str="cpu",
            dtype_str="float32",
            batch_size=2,
            image_size=32,
            warmup_steps=1,
            bench_steps=1,
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4,
            allow_tf32=False,
            input_mode="random",
            seed=7,
            export_bench_dir=root,
        )
        data = replay.load_infinitrain_state_dict(root / "inputs.bin")
        state = replay.load_infinitrain_state_dict(root / "init_weights.bin")
        self.assertEqual(
            bp._tensor_pair_sha256(data["step_0.input"], data["step_0.target"]),
            rec_rand_b["input_sha256"],
        )
        self.assertEqual(
            exp.compute_state_dict_sha256(state), rec_rand_b["init_weights_sha256"]
        )
        self.assertEqual(state["bn1.num_batches_tracked"].item(), 0)
        actual = rec_rand_b | dict(framework="infinitrain", shared_bundle=True)
        verify_pair(rec_rand_b, actual, root)
        for change in (
            dict(shared_bundle=False),
            dict(batch_size=4),
            dict(updated_steps=0, skipped_steps=1),
        ):
            with self.assertRaises(ValueError):
                verify_pair(rec_rand_b, actual | change, root)
        for key in ("input_sha256", "init_weights_sha256"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_pair(rec_rand_b | {key: "wrong"}, actual, root)
        self.assertEqual(rec_rand_a["last_loss"], rec_rand_b["last_loss"])
        self.assertEqual(rec_rand_a["input_sha256"], rec_rand_b["input_sha256"])
        self.assertNotEqual(rec_rand_a["input_sha256"], rec_const["input_sha256"])

    def test_paired_bench_gate_keep_reject_and_noisy(self) -> None:
        # Clear >=3% gain, low baseline noise, 5/5 wins -> KEEP
        keep = rpb.evaluate_paired_runs(
            [100.0, 100.5, 99.8, 100.2, 100.1],
            [105.0, 105.2, 104.9, 105.5, 105.1],
        )
        self.assertEqual(keep["verdict"], "KEEP")
        self.assertTrue(keep["keep"])
        self.assertEqual(keep["wins"], 5)

        # Small gain (<3%) -> REJECT
        reject_small = rpb.evaluate_paired_runs(
            [100.0, 100.2, 99.9, 100.1, 100.0],
            [101.5, 101.4, 101.6, 101.2, 101.3],
        )
        self.assertEqual(reject_small["verdict"], "REJECT")
        self.assertFalse(reject_small["keep"])

        # Only 3/5 wins despite median >= 3% -> REJECT
        reject_wins = rpb.evaluate_paired_runs(
            [100.0, 100.0, 100.0, 100.0, 100.0],
            [104.0, 104.0, 104.0, 99.0, 99.5],
        )
        self.assertEqual(reject_wins["verdict"], "REJECT")
        self.assertEqual(reject_wins["wins"], 3)

        # High baseline variance (>5%) exceeding gain -> NOISY_DIAGNOSE
        noisy = rpb.evaluate_paired_runs(
            [95.0, 105.0, 100.0, 98.0, 102.0],
            [104.0, 109.0, 105.0, 103.0, 107.0],
        )
        self.assertEqual(noisy["verdict"], "NOISY_DIAGNOSE")
        self.assertFalse(noisy["keep"])

    def test_paired_gain_uses_matching_pairs(self) -> None:
        base = [100, 100, 100, 102, 102]
        cand = [102, 102, 105, 104, 104]
        for higher in (True, False):
            a, b = (base, cand) if higher else (cand, base)
            result = rpb.evaluate_paired_runs(a, b, higher_is_better=higher)
            self.assertAlmostEqual(result["median_gain"], 0.02)
            self.assertEqual(result["verdict"], "REJECT")

    def test_paired_bench_invalid_records(self) -> None:
        valid = dict(
            images_per_sec=100,
            finite_ok=True,
            bench_steps=3,
            updated_steps=3,
            skipped_steps=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            output = Path(tmp) / "output.jsonl"
            cmd = f"cp {shlex.quote(str(path))} {{jsonl}}"
            for change in (
                dict(updated_steps=2, skipped_steps=1),
                dict(updated_steps=2),
                dict(bench_steps=0, updated_steps=0),
                dict(skipped_steps=False),
                dict(param_updated=False),
                dict(finite_ok=False),
                dict(last_loss=float("nan")),
                dict(images_per_sec=float("inf")),
                dict(images_per_sec=0),
            ):
                path.write_text(json.dumps(valid | change))
                with self.subTest(change=change, mode="eval"), self.assertRaises(
                    ValueError
                ):
                    rpb._load_metric_series(path, "images_per_sec")
                with self.subTest(change=change, mode="run"), self.assertRaises(
                    ValueError
                ):
                    rpb._execute_bench_command(cmd, output, None)
            path.write_text(
                json.dumps(valid)
                + "\n"
                + json.dumps(dict(images_per_sec=100, bench_steps=3))
            )
            with self.assertRaises(ValueError):
                rpb._load_metric_series(path, "images_per_sec")
            longer = valid | dict(bench_steps=4, updated_steps=4)
            path.write_text(json.dumps(valid) + "\n" + json.dumps(longer))
            with self.assertRaisesRegex(ValueError, "Inconsistent bench_steps"):
                rpb._load_metric_series(path, "images_per_sec")
            path.write_text(json.dumps(valid))
            output.write_text(json.dumps(longer))
            other = f"cp {shlex.quote(str(output))} {{jsonl}}"
            for a, b in ((cmd, other), (other, cmd)):
                with self.assertRaisesRegex(ValueError, "Inconsistent bench_steps"):
                    rpb.run_paired_commands(a, b, pairs=1)

    def test_paired_bench_command_runner_offline(self) -> None:
        cmd_a = (
            f"{sys.executable} -c "
            "\"import json,sys; open(sys.argv[1],'w').write(json.dumps({'images_per_sec':100.0,'finite_ok':True})+'\\n')\" "
            "{jsonl}"
        )
        cmd_b = (
            f"{sys.executable} -c "
            "\"import json,sys; open(sys.argv[1],'w').write(json.dumps({'images_per_sec':106.0,'finite_ok':True})+'\\n')\" "
            "{jsonl}"
        )
        report = rpb.run_paired_commands(cmd_a, cmd_b, pairs=5)
        self.assertEqual(report["evaluation"]["verdict"], "KEEP")
        self.assertAlmostEqual(report["evaluation"]["median_gain"], 0.06, places=6)
        self.assertIn("git_sha", report["provenance"])


if __name__ == "__main__":
    unittest.main()
