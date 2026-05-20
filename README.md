# SO3LR Vibrational Analysis

NVT molecular dynamics simulation using the [SO3LR universal force field](https://github.com/general-molecular-simulations/so3lr) and [JAX-MD](https://github.com/google/jax-md), with built-in vibrational density of states (VDOS) analysis via the velocity autocorrelation function (VACF).

## Features

- NVT ensemble with Nosé-Hoover Chain thermostat
- Optional periodic boundary conditions (PBC)
- Optional geometry minimization (FIRE) before MD
- Trajectory output in XYZ format
- Velocity storage as NumPy array (`.npy`)
- Power Spectral Density (VDOS) from VACF written to `.dat` file
- All simulation parameters in one place at the top of the script

## Installation

We recommend using a conda environment:

```bash
conda create -n so3lr python=3.12
conda activate so3lr

# Install JAX (CPU version; for GPU replace with jax[cuda12])
pip install jax[cpu]

# Install remaining dependencies
pip install -r requirements.txt
```

> **Note:** `jax_enable_x64` (double precision) is enabled by default in the
> script. JAX must be configured before any JAX computation, so do not move
> or remove the `jax.config.update` call at the top of the script.

## Usage

```bash
python nvt_jaxmd.py -i your_structure.xyz
```

### Input file

Any XYZ or extXYZ file readable by ASE. For PBC simulations the file must
contain a valid cell (e.g. written by VASP, CP2K, or ASE with `pbc=True`).
For isolated molecules (peptides, clusters) set `USE_PBC = False`.

### Key parameters

All parameters are set at the top of `nvt_jaxmd.py`:

| Parameter | Default | Description |
|---|---|---|
| `USE_PBC` | `True` | Periodic boundary conditions |
| `TEMPERATURE_K` | `300.0` | Target temperature [K] |
| `DT_PS` | `0.0005` | Time step [ps] (= 0.5 fs) |
| `TAU_STEPS` | `100` | Nosé-Hoover coupling (steps) |
| `N_CYCLES` | `200` | Outer MD loops |
| `STEPS_PER_CYCLE` | `50` | Steps per loop (total = N×S) |
| `MINIMIZE` | `True` | Run FIRE minimization first |
| `WRITE_EVERY_N_CYCLES` | `10` | Trajectory write frequency |
| `LR_CUTOFF` | `12.0` | Long-range cutoff [Å] |

## Output files

| File | Description |
|---|---|
| `positions_traj.xyz` | Atomic positions trajectory (XYZ) |
| `velocities_traj.npy` | Velocity array, shape `(n_frames, N, 3)` [Å/fs] |
| `final_positions.xyz` | Last frame geometry (XYZ) |
| `psd.dat` | Power spectral density: columns `freq [ps⁻¹]`, `PSD` |
| `<input>.log` | Full simulation log (mirror of stdout) |

## Vibrational analysis

The VDOS is computed from the VACF of all atoms over the stored trajectory:

VDOS(ω) = FFT[ Σ_{atoms,dims} VACF(v) ]

Frequencies in `psd.dat` are in **ps⁻¹**. To convert to wavenumbers (cm⁻¹):

```python
import numpy as np
data = np.loadtxt("psd.dat")
freq_cm = data[:, 0] * 33.356   # 1 ps⁻¹ = 33.356 cm⁻¹
psd     = data[:, 1]
```

Frequency resolution improves with more frames (`N_CYCLES ↑`).
The Nyquist limit rises by writing more often (`WRITE_EVERY_N_CYCLES ↓`).

## Citation

If you use this script, please cite the SO3LR paper:

```bibtex
@article{so3lr2024,
  title   = {A universal equivariant graph neural network for the elasticity of amorphous solids},
  author  = {Bigi et al.},
  journal = {arXiv},
  year    = {2024},
  url     = {https://github.com/general-molecular-simulations/so3lr}
}
```

and JAX-MD:

```bibtex
@article{jaxmd2020,
  title   = {JAX M.D.: A Framework for Differentiable Physics},
  author  = {Schoenholz, Samuel S. and Cubuk, Ekin D.},
  journal = {NeurIPS},
  year    = {2020}
}
```

## License

MIT