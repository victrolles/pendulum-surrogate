import json
from collections.abc import Sequence
from enum import Enum
from itertools import product
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import scipy
from tqdm import tqdm

from .simulation import _simulate_on_grid, time_grid


class Method(str, Enum):
    fixed_sampling = "fixed_sampling"
    random_sampling = "random_sampling"


def generate_dataset(
    dataset_dir: str | Path = "datasets",
    method: Method | str = Method.fixed_sampling,
    num_samples: int = 1000,
    range_l: Sequence[float] = (1.0, 2.0),
    range_m: Sequence[float] = (1.0, 2.0),
    range_b: Sequence[float] = (0.1, 0.2),
    range_theta0: Sequence[float] = (0.0, np.pi / 2),
    range_omega0: Sequence[float] = (0.0, 1.0),
    duration: float = 10.0,
    framerate: float = 50.0,
    *,
    seed: int | None = None,
    val_fraction: float = 0.2,
    split_seed: int = 42,
    t: np.ndarray | None = None,
) -> Path:
    """Save physical parameters, state trajectories and JSON metadata in an NPZ.

    Fixed sampling uses the Cartesian product of the supplied values. Random
    sampling draws num_samples trajectories independently and uniformly from
    each [min, max] range. A single value fixes that parameter in either mode.
    A random seed is recorded even when the caller leaves it unspecified.
    When provided, the uniform time grid t overrides duration and framerate.
    """
    method = Method(method)
    ranges = {
        "l": np.asarray(range_l, dtype=float),
        "m": np.asarray(range_m, dtype=float),
        "b": np.asarray(range_b, dtype=float),
        "theta0": np.asarray(range_theta0, dtype=float),
        "omega0": np.asarray(range_omega0, dtype=float),
    }
    for name, values in ranges.items():
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"range_{name} must contain one or more finite values.")
    if np.any(ranges["l"] <= 0) or np.any(ranges["m"] <= 0):
        raise ValueError("Pendulum length and mass must be positive.")

    if method is Method.fixed_sampling:
        if seed is not None:
            raise ValueError("seed is only used for random_sampling.")
        num_samples = prod(len(values) for values in ranges.values())
        combinations = product(*ranges.values())
    else:
        if isinstance(num_samples, bool) or not isinstance(num_samples, (int, np.integer)) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer for random_sampling.")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("seed must be a nonnegative integer.")
        num_samples = int(num_samples)
        for name, values in ranges.items():
            if values.size > 2 or values[0] > values[-1]:
                raise ValueError(f"range_{name} must be a fixed value or [min, max] for random_sampling.")
        lows = [values[0] for values in ranges.values()]
        highs = [values[-1] for values in ranges.values()]
        seed_sequence = np.random.SeedSequence(seed)
        seed = int(seed_sequence.entropy)
        rng = np.random.Generator(np.random.PCG64(seed_sequence))
        combinations = rng.uniform(lows, highs, size=(num_samples, len(ranges)))

    if t is None:
        t = time_grid(duration, framerate)
    else:
        t = np.asarray(t, dtype=float)
        if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all():
            raise ValueError("t must contain at least two finite times.")
        steps = np.diff(t)
        if np.any(steps <= 0) or not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
            raise ValueError("t must be strictly increasing and uniformly spaced.")

    num_steps = len(t) - 1
    duration = float(t[-1] - t[0])
    time_step = duration / num_steps
    if num_steps < 2:
        raise ValueError("Each trajectory needs at least two transitions for train and val_seen.")
    if type(val_fraction) not in (int, float) or not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one.")
    if type(split_seed) is not int or split_seed < 0:
        raise ValueError("split_seed must be a nonnegative integer.")
    split_rng = np.random.default_rng(split_seed)
    seen = np.asarray(list(combinations))
    occupied = {tuple(row) for row in seen.astype(np.float32)}
    if len(occupied) != len(seen):
        raise ValueError("Duplicate training configurations at float32 precision.")
    lows = np.array([v.min() for v in ranges.values()])
    highs = np.array([v.max() for v in ranges.values()])
    if np.array_equal(lows.astype(np.float32), highs.astype(np.float32)):
        raise ValueError("Generating val_unseen requires at least one nonconstant parameter range.")
    unseen = []
    for _ in range(100):
        candidates = split_rng.uniform(lows, highs, size=(num_samples - len(unseen), 5))
        for row in candidates:
            key = tuple(row.astype(np.float32))
            if key not in occupied:
                unseen.append(row)
                occupied.add(key)
        if len(unseen) == num_samples:
            break
    else:
        raise ValueError("Could not draw enough distinct unseen configurations within the ranges.")

    val_steps = min(num_steps - 1, max(1, round(val_fraction * num_steps)))
    train = np.empty((num_samples, num_steps - val_steps), dtype=np.int64)
    val_seen = np.empty((num_samples, val_steps), dtype=np.int64)
    val_unseen = np.empty_like(val_seen)
    for i in range(num_samples):
        steps = split_rng.permutation(num_steps)
        train[i] = i * num_steps + np.sort(steps[val_steps:])
        val_seen[i] = i * num_steps + np.sort(steps[:val_steps])
        val_unseen[i] = (num_samples + i) * num_steps + np.sort(steps[:val_steps])

    configurations = np.concatenate((seen, unseen))
    parameters = configurations[:, :3].copy()
    states = np.empty((len(configurations), len(t), 2))
    for index, (l, m, b, theta0, omega0) in enumerate(tqdm(configurations)):
        theta, omega = _simulate_on_grid(l, m, b, theta0, omega0, t)
        if len(theta) != len(t) or len(omega) != len(t):
            raise ValueError("Simulation did not return a state at every requested time.")
        if not np.isfinite(theta).all() or not np.isfinite(omega).all():
            raise ValueError("Simulation returned a non-finite state.")
        states[index, :, 0] = theta
        states[index, :, 1] = omega

    num_transitions = len(configurations) * num_steps
    metadata = {
        "schema_version": 3,
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "num_unseen_trajectories": num_samples,
        "method": method.value,
        "seed": seed,
        "random_generator": "PCG64" if seed is not None else None,
        "num_samples": num_samples,
        "ranges": {name: values.tolist() for name, values in ranges.items()},
        "start_time": float(t[0]),
        "duration": duration,
        "framerate": 1 / time_step,
        "time_step": time_step,
        "num_points": len(t),
        "num_transitions": num_transitions,
        "partition_sizes": {"train": train.size, "val_seen": val_seen.size, "val_unseen": val_unseen.size},
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    output_path = dataset_dir / f"pendulum_dataset_{num_transitions}_{uuid4().hex}.npz"
    with TemporaryDirectory(dir=dataset_dir) as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        np.savez_compressed(
            temp_path, parameters=parameters, states=states, train=train.ravel(),
                            val_seen=val_seen.ravel(), val_unseen=val_unseen.ravel(),
                            metadata=json.dumps(metadata, allow_nan=False)
        )
        temp_path.replace(output_path)
    print(f"Dataset saved to {output_path}")
    return output_path
