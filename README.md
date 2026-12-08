## Pendulum model and damping

The simulator uses the following equations, with gravity `g = 9.81 m/s^2`:

$$
\dot{\theta} = \omega,\qquad
\dot{\omega} = -\frac{g}{\ell}\sin\theta - \frac{b\ell^2}{m}\omega.
$$

Here `l` is the length in meters, `m` is the mass in kilograms, and `b` is an
experimental damping parameter in **`kg/(m^2*s)`** (kilograms divided by square
meters and seconds). The effective damping rate is `gamma = b*l^2/m`, in `1/s`.
At fixed mass and `b`, doubling the length multiplies this rate by four.
For nonnegative `b`, the damping term opposes motion and dissipates mechanical
energy.

The equivalent viscous force coefficient in `F = -b_force*v` is
`b_force = b*l^2`, in `kg/s`. The equivalent viscous torque coefficient in
`torque = -b_torque*omega` is `b_torque = b*l^4`, in `kg*m^2/s`.

This interpretation preserves the existing numerical equation and parameter
values used for experiments. Correcting the documented unit requires no dataset
regeneration or model retraining.

## Physics-aware training

Sweep configurations can compare the original data-only training with
physics-aware training:

```yaml
parameters:
  physics_aware_loss: {values: [false, true]}
  physics_loss_weight: {value: 0.1}
```

Use `physics_aware_loss: {value: true}` to enable it for every run, or
`{value: false}` to keep data-only training. Omitting this setting also defaults
to `false`. Comparing both values doubles the configurations in a grid sweep;
random sweeps keep their existing `run_cap`.

With physics enabled, `trainer.physical_residual_loss` checks each predicted
transition using the trapezoidal approximation:

$$
a(\theta,\omega)=-\frac{g}{\ell}\sin\theta-\frac{b\ell^2}{m}\omega,
$$

$$
r_\theta=\hat\theta_{n+1}-\theta_n
  -\frac{\Delta t}{2}(\omega_n+\hat\omega_{n+1}),\qquad
r_\omega=\hat\omega_{n+1}-\omega_n
  -\frac{\Delta t}{2}\left[a(\theta_n,\omega_n)
    +a(\hat\theta_{n+1},\hat\omega_{n+1})\right].
$$

The objective is `loss_data + physics_loss_weight * loss_physics`, where
`loss_physics` is the mean squared residual over both channels and the batch.
Residuals use state increments, with the same channel weighting as the existing
data MSE, rather than dividing by `dt`. The time step comes from the dataset's
`time_step` metadata; no new dataset fields or model inputs are needed.
The approximation introduces a small residual even for accurate simulations,
so `physics_loss_weight` controls a trade-off rather than imposing exact equality.

W&B logs the total objective as `loss/train` and the unweighted components as
`loss/train_data` and `loss/train_physics` (the latter when enabled).
The saved `metrics.json` records these components as well. Validation losses
`loss/val_seen` and `loss/val_unseen` remain data-only MSE so both training modes
can be compared on the same metric.

## Usage

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

```powershell
python -m pendulum_surrogate.generate_dataset --yaml configs/dataset_1_sample.yaml
python -m pendulum_surrogate.generate_dataset --yaml configs/dataset.yaml
```

```powershell
wandb sweep --project pendulum-surrogate configs/sweep_single.yaml
wandb sweep --project pendulum-surrogate configs/sweep_single_v2.yaml
wandb agent --count 1 ENTITY/pendulum-surrogate/SWEEP_ID
```

```powershell
wandb sweep --project pendulum-surrogate configs/sweep.yaml
wandb agent --count 12 ENTITY/pendulum-surrogate/SWEEP_ID
```

```powershell
python -m pendulum_surrogate.runner --mode simulate --duration 10 --framerate 50
python -m pendulum_surrogate.runner --mode infer --duration 10 --framerate 50 --model_path PATH_TO_CHECKPOINT
python -m pendulum_surrogate.runner --mode infer --duration 20 --framerate 30 --model_path saved_runs\ko9ez1lx\model_600.pth
python -m pendulum_surrogate.runner --mode evaluate --duration 10 --framerate 50 --model_path PATH_TO_CHECKPOINT
python -m pendulum_surrogate.runner --mode evaluate --duration 20 --framerate 30 --model_path saved_runs\ko9ez1lx\model_600.pth
```

The runner works without a graphical display. It creates `Media/` in the current
directory and saves `simulation.png`, `inference.png`, or `comparison.png`
according to the selected mode. Running a mode again replaces its PNG.

First training : 1 combination dataset

```powershell
python -m pendulum_surrogate.generate_dataset --yaml configs/dataset_1_sample.yaml

wandb sweep --project pendulum-surrogate configs/sweep_single_v2.yaml

python -m pendulum_surrogate.runner --mode infer --duration 20 --framerate 30 --model_path saved_runs\ko9ez1lx\model_600.pth

python -m pendulum_surrogate.runner `
    --mode evaluate `
    --duration 20 `
    --framerate 30 `
    --model_path saved_runs\ko9ez1lx\model_600.pth `
    --l 1.0 `
    --m 1.0 `
    --b 0.1 `
    --theta0 1.5707963267948966 `
    --omega0 0.0
```

Second training : 162 combinations fixed dataset

```powershell
python -m pendulum_surrogate.generate_dataset --yaml configs\dataset\dataset_fixed_small.yaml

wandb sweep --project pendulum-surrogate configs/sweep/sweep_fixed_small.yaml

python -m pendulum_surrogate.runner --mode infer --duration 20 --framerate 30 --model_path saved_runs\ko9ez1lx\model_600.pth

python -m pendulum_surrogate.runner `
    --mode evaluate `
    --duration 20 `
    --framerate 30 `
    --model_path saved_runs\ko9ez1lx\model_600.pth `
    --l 1.0 `
    --m 1.0 `
    --b 0.1 `
    --theta0 1.5707963267948966 `
    --omega0 0.0
```

Third training : 2048 combinations random dataset

```powershell
python -m pendulum_surrogate.generate_dataset --yaml configs/dataset/dataset_random_medium.yaml

wandb sweep --project pendulum-surrogate configs/sweep/sweep_random_medium.yaml

python -m pendulum_surrogate.runner \
    --mode evaluate \
    --duration 20 \
    --framerate 30 \
    --model_path saved_runs/d6zta8ci/model_1228800.pth \
    --hidden_size 1024 \
    --num_hidden_layers 4 \
    --l 1.0 \
    --m 1.0 \
    --b 0.1 \
    --theta0 1.5707963267948966 \
    --omega0 0.0
```

Third training : 2058 combinations fixed dataset

```powershell
python -m pendulum_surrogate.generate_dataset --yaml configs/dataset/dataset_fixed_medium.yaml

wandb sweep --project pendulum-surrogate configs/sweep/sweep_fixed_medium.yaml

python -m pendulum_surrogate.runner `
    --mode evaluate `
    --duration 20 `
    --framerate 30 `
    --model_path saved_runs\ko9ez1lx\model_600.pth `
    --l 1.0 `
    --m 1.0 `
    --b 0.1 `
    --theta0 1.5707963267948966 `
    --omega0 0.0
```
