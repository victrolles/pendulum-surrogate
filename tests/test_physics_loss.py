import json
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from pendulum_surrogate.dataset import PendulumDataset
from pendulum_surrogate.model import PendulumModel
from pendulum_surrogate.simulation import _simulate_on_grid
from pendulum_surrogate.train_sweep import train_run
from pendulum_surrogate.trainer import physical_residual_loss, train


def make_dataset(path: Path, *, time_step=0.02) -> Path:
    conditions = ((2.0, 3.0, 0.4, 0.7, 1.2), (1.5, 1.0, 0.1, -0.3, 0.2))
    states = [np.stack(_simulate_on_grid(*case, np.arange(4) * 0.02), axis=1)
              for case in conditions]
    metadata = {"num_samples": 1}
    if time_step is not None:
        metadata["time_step"] = time_step
    np.savez(
        path,
        parameters=np.array([case[:3] for case in conditions]),
        states=np.array(states),
        train=np.array([0, 1]),
        val_seen=np.array([2]),
        val_unseen=np.array([3, 4, 5]),
        metadata=json.dumps(metadata),
    )
    return path


def synchronous_loader(dataset, **kwargs):
    kwargs.pop("prefetch_factor", None)
    kwargs.update(num_workers=0, pin_memory=False)
    return DataLoader(dataset, **kwargs)


class PhysicalResidualLossTests(unittest.TestCase):
    def test_stationary_equilibrium_has_zero_loss(self):
        inputs = torch.tensor([[2.0, 3.0, 0.4, 0.0, 0.0]], dtype=torch.float64)
        self.assertEqual(physical_residual_loss(inputs, inputs[:, 3:], 0.02).item(), 0)

    def test_consistent_with_simulator_and_converges_with_time_step(self):
        case = (2.0, 3.0, 0.4, 0.7, 1.2)
        inputs = torch.tensor([case], dtype=torch.float64)
        losses = []
        for dt in (0.02, 0.01):
            theta, omega = _simulate_on_grid(*case, np.array([0.0, dt]))
            outputs = torch.tensor([[theta[-1], omega[-1]]], dtype=torch.float64)
            losses.append(physical_residual_loss(inputs, outputs, dt).item())
        self.assertLess(losses[0], 1e-9)
        self.assertLess(losses[1], losses[0] / 20)
        perturbed = outputs + 0.1
        self.assertGreater(physical_residual_loss(inputs, perturbed, 0.01).item(), 1e-3)

    def test_gradients_reach_predicted_angle_and_velocity(self):
        inputs = torch.tensor([[2.0, 3.0, 0.4, 0.7, 1.2]], dtype=torch.float64)
        outputs = torch.tensor([[0.8, 0.9]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda prediction: physical_residual_loss(inputs, prediction, 0.02),
            (outputs,),
        ))
        physical_residual_loss(inputs, outputs, 0.02).backward()
        self.assertTrue(torch.isfinite(outputs.grad).all())
        self.assertTrue((outputs.grad.abs() > 0).all())

    def test_invalid_time_steps_are_rejected(self):
        inputs = torch.tensor([[2.0, 3.0, 0.4, 0.0, 0.0]])
        for dt in (0, -0.02, float("nan"), float("inf")):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                physical_residual_loss(inputs, inputs[:, 3:], dt)


class TrainingTests(unittest.TestCase):
    def run_training(self, dataset_path, model_dir, **options):
        history = []
        with patch("pendulum_surrogate.trainer.DataLoader", side_effect=synchronous_loader), \
             patch("torch.cuda.is_available", return_value=False):
            checkpoint = train(
                dataset_path, model_dir=model_dir, hidden_size=8, num_hidden_layers=1,
                num_epochs=1, seed=42,
                on_epoch=lambda epoch, total, losses: history.append((total, losses)),
                **options,
            )
        return checkpoint, history[-1]

    def test_disabled_loss_never_evaluates_physics_or_requires_time_step(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = make_dataset(root / "dataset.npz", time_step=None)
            with patch("pendulum_surrogate.trainer.physical_residual_loss",
                       side_effect=AssertionError("Physics must stay disabled")):
                checkpoint, (total, losses) = self.run_training(dataset, root / "models")
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(total, losses["train_data"])
            self.assertNotIn("train_physics", losses)

    def test_enabled_loss_combines_components_and_keeps_validation_data_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = make_dataset(root / "dataset.npz")
            checkpoint, (total, losses) = self.run_training(
                dataset_path, root / "models", physics_aware_loss=True, physics_loss_weight=0.25,
            )
            self.assertGreater(losses["train_physics"], 0)
            self.assertAlmostEqual(total, losses["train_data"] + 0.25 * losses["train_physics"], places=6)
            model = PendulumModel(hidden_size=8, num_hidden_layers=1)
            model.load_state_dict(torch.load(checkpoint, weights_only=True))
            dataset = PendulumDataset(dataset_path)
            inputs, targets = dataset[2]
            with torch.no_grad():
                mse = torch.nn.functional.mse_loss(model(inputs[None]), targets[None]).item()
            self.assertAlmostEqual(losses["val_seen"], mse, places=6)

    def test_zero_physics_weight_preserves_supervised_update(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = make_dataset(root / "dataset.npz")
            baseline, baseline_losses = self.run_training(dataset, root / "baseline")
            enabled, enabled_losses = self.run_training(
                dataset, root / "enabled", physics_aware_loss=True, physics_loss_weight=0,
            )
            self.assertEqual(baseline_losses[0], enabled_losses[0])
            first = torch.load(baseline, weights_only=True)
            second = torch.load(enabled, weights_only=True)
            for name in first:
                self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_invalid_physics_options_and_missing_time_step_are_rejected(self):
        for options in (
            {"physics_aware_loss": "false"},
            {"physics_loss_weight": -1},
            {"physics_loss_weight": float("inf")},
            {"physics_loss_weight": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                train("unused.npz", **options)
        with TemporaryDirectory() as directory:
            for dt in (None, 0, -0.02):
                dataset = make_dataset(Path(directory) / "dataset.npz", time_step=dt)
                with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "time_step"):
                    train(dataset, physics_aware_loss=True)


class SweepIntegrationTests(unittest.TestCase):
    def test_sweep_passes_settings_and_records_components_without_wandb_network(self):
        for enabled in (None, False, True):
            with self.subTest(enabled=enabled), TemporaryDirectory() as directory, chdir(directory):
                dataset = make_dataset(Path(directory) / "dataset.npz")
                config = {
                    "dataset_path": str(dataset), "num_epochs": 1,
                    "relative_error_floor": 0.1, "hidden_size": 8, "num_hidden_layers": 1,
                    "learning_rate": 0.001, "train_batch_size": 8, "eval_batch_size": 8, "seed": 42,
                }
                if enabled is not None:
                    config.update(physics_aware_loss=enabled, physics_loss_weight=0.25)
                run = SimpleNamespace(
                    config=config, id="test", define_metric=Mock(), log=Mock(), summary={},
                )

                def fake_train(dataset, **kwargs):
                    losses = {"train_data": 1.0, "val_seen": 0.2, "val_unseen": 0.3}
                    total = 1.0
                    if kwargs["physics_aware_loss"]:
                        losses["train_physics"] = 2.0
                        total += kwargs["physics_loss_weight"] * 2.0
                    kwargs["on_epoch"](1, total, losses)
                    return Path("checkpoint.pth")

                with patch("pendulum_surrogate.train_sweep.train", side_effect=fake_train) as training, \
                     patch("pendulum_surrogate.train_sweep.evaluate", return_value={
                         "theta_relative_error_pct": 1.0, "omega_relative_error_pct": 2.0,
                     }), \
                     patch("pendulum_surrogate.train_sweep.wandb.Image"), \
                     patch("pendulum_surrogate.train_sweep.wandb.Html"):
                    train_run(run)
                self.assertIs(training.call_args.kwargs["physics_aware_loss"], enabled is True)
                self.assertEqual(training.call_args.kwargs["physics_loss_weight"],
                                 0.1 if enabled is None else 0.25)
                report = json.loads(Path("runs/test/metrics.json").read_text())
                self.assertEqual(report["summary"]["train_data_loss"], 1.0)
                self.assertEqual(report["config"]["physics_aware_loss"], enabled is True)
                logged = run.log.call_args_list[0].args[0]
                self.assertEqual(logged["loss/train_data"], 1.0)
                self.assertEqual("loss/train_physics" in logged, enabled is True)
                self.assertEqual("train_physics_loss" in report["summary"], enabled is True)


if __name__ == "__main__":
    unittest.main()
