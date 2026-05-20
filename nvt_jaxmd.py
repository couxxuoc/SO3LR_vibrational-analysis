"""
nvt_jaxmd.py
============
NVT Molecular Dynamics simulation using the SO3LR universal force field
and JAX-MD as the simulation engine.

Usage:
  python nvt_jaxmd.py -i atoms.xyz

Output files:
  positions_traj.xyz   -- atom positions at every write step
  velocities_traj.xyz  -- atom velocities at every write step
  final_positions.xyz  -- last frame positions only

Requirements:
  pip install so3lr jax-md ase
"""

# ============================================================
# IMPORTANT: must be called before any JAX computation.
# ============================================================
import jax
#jax.config.update('jax_enable_x64', True)

import argparse
import time
import sys

import jax.numpy as jnp
import jax_md
from jax_md import units
import numpy as np
from ase import Atoms
from ase.io import read, write

from so3lr import So3lrPotential, to_jax_md


# ============================================================
#  SIMULATION PARAMETERS  -- edit these before running
# ============================================================

# --- Periodic boundary conditions ---
# Set True for crystals/boxes with a defined cell.
# Set False for isolated molecules in vacuum.
USE_PBC              = True

# --- Geometry minimization ---
MINIMIZE             = True     # set False to skip
MIN_CYCLES           = 10       # number of outer FIRE cycles
MIN_STEPS            = 10       # FIRE steps per cycle
MIN_DT_START         = 0.05     # FIRE starting step size [fs in metal units]
MIN_DT_MAX           = 0.1      # FIRE max step size

# --- Thermostat & time step ---
TEMPERATURE_K        = 300.0    # target temperature [K]
DT_PS                = 0.0005   # MD time step [ps] (= 0.5 fs)
TAU_STEPS            = 100      # Nose-Hoover tau in units of dt steps

# --- Simulation length ---
N_CYCLES             = 50000      # number of outer loops
STEPS_PER_CYCLE      = 50       # MD steps per loop
                                 # Total = N_CYCLES * STEPS_PER_CYCLE

# --- SO3LR potential ---
LR_CUTOFF            = 12.0     # long-range cutoff [Ang]
                                 # Short-range cutoff is fixed inside SO3LR weights

# --- Neighbor list ---
CAPACITY_MULTIPLIER  = 1.25     # pre-allocate extra neighbor slots
BUFFER_SR            = 1.25     # short-range buffer multiplier
BUFFER_LR            = 1.25     # long-range buffer multiplier

# --- Output ---
WRITE_EVERY_N_CYCLES = 10       # write trajectory every N cycles
POS_TRAJ_FILE        = "positions_traj.xyz"
VEL_TRAJ_FILE        = "velocities_traj.npy"
FINAL_POS_FILE       = "final_positions.xyz"

# --- Misc ---
RANDOM_SEED          = 42


# ============================================================
#  UNIT SYSTEM
# ============================================================
# SO3LR uses the LAMMPS "metal" unit system:
#   length  : Angstrom
#   time    : ps
#   energy  : eV
#   mass    : amu
#   temp    : K
# jax_md.units.metal_unit_system() gives conversion factors to
# JAX-MD's internal dimensionless representation.
unit = units.metal_unit_system()

# Convert user-facing parameters to JAX-MD internal units
DT   = jnp.float32(DT_PS * unit['time'])
KT   = jnp.float32(TEMPERATURE_K * unit['temperature'])
TAU  = jnp.float32(TAU_STEPS * DT)   # thermostat timescale = tau_steps * dt


# ============================================================
#  HELPERS
# ============================================================

def load_xyz(filepath):
    atoms          = read(filepath)
    positions      = jnp.array(atoms.get_positions(),      dtype=jnp.float32)
    atomic_numbers = jnp.array(atoms.get_atomic_numbers(), dtype=jnp.int32)
    masses         = jnp.array(atoms.get_masses(),         dtype=jnp.float32)
    species        = atoms.get_chemical_symbols()

    has_cell = np.any(atoms.pbc) and np.any(np.array(atoms.get_cell()) != 0)

    if USE_PBC and has_cell:
        cell = np.array(atoms.get_cell())
        if np.allclose(cell, np.eye(3) * cell[0, 0]):
            box = jnp.array([cell[0, 0]], dtype=jnp.float32)  # cubic scalar
        else:
            box = jnp.array(cell, dtype=jnp.float32)          # general 3x3
    elif USE_PBC and not has_cell:
        # No cell in file: build a cubic box large enough that periodic
        # images cannot interact (pad by 2 * LR_CUTOFF on each side).
        print("  WARNING: USE_PBC=True but no cell found in file. "
              "Building a large cubic box automatically.")
        pos_np  = np.array(atoms.get_positions())
        extent  = float(pos_np.max() - pos_np.min()) + 4 * LR_CUTOFF + 10.0
        box = jnp.array([extent], dtype=jnp.float32)
    else:
        box = None

    return positions, atomic_numbers, masses, species, box, atoms


def write_frame(fh, positions_np, species, comment=""):
    """Append one XYZ frame to an open file handle."""
    fh.write(f"{len(species)}\n{comment}\n")
    for sym, (x, y, z) in zip(species, positions_np):
        fh.write(f"{sym:4s}  {x:14.8f}  {y:14.8f}  {z:14.8f}\n")


def positions_to_real(positions, box, fractional_coordinates):
    """Convert positions to real-space Angstrom for writing."""
    if fractional_coordinates and box is not None:
        return np.array(jax_md.space.transform(box, positions))
    return np.array(positions)

def autocorr(x):
    """
    Compute the normalized autocorrelation of a 1D signal using FFT.

    Uses zero-padding to the next power of 2 for efficiency, avoiding circular
    correlation artefacts. The result is normalized by the variance and length,
    so autocorr[0] = 1 for a stationary signal.

    Parameters
    ----------
    x : 1D array-like
        Input time series (e.g. velocity of one atom along one dimension).

    Returns
    -------
    corr : 1D ndarray, length len(x)
        Normalized autocorrelation from lag 0 to lag n-1.
    """
    n = len(x)
    ext_size = 2 * n - 1
    fsize = 2 ** np.ceil(np.log2(ext_size)).astype('int')
    xp = x - np.mean(x)
    var = np.var(x)
    cf = np.fft.fft(xp, fsize)
    sf = cf.conjugate() * cf
    corr = np.fft.ifft(sf).real
    corr = corr / var / n
    return corr[:n]


def fftauto(vM, timestep_ps):
    """
    Compute PSD from 3D velocity array (multiple atoms, all Cartesian dimensions).

    For each spatial dimension (x, y, z) and each atom, computes the VACF via
    autocorr(), sums over atoms and dimensions, then FFTs to obtain the PSD.

    Parameters
    ----------
    vM : 3D ndarray, shape (nstep, natoms, 3)
        Atomic velocities over time [Ang/fs].
    timestep_ps : float
        Time between stored frames in ps (= DT_PS * STEPS_PER_CYCLE * WRITE_EVERY_N_CYCLES).

    Returns
    -------
    freq : 1D ndarray, length nstep//2
        Positive frequencies in 1/ps.
    psd : 1D ndarray, length nstep//2
        Magnitude of the FFT of the summed VACF (the PSD).
    """
    n_atom = vM.shape[1]
    n_dim  = vM.shape[2]
    vacf3  = np.zeros((n_dim, len(vM)))

    for dim in range(n_dim):
        vacf2 = np.zeros((n_atom, len(vM)))
        for e in range(n_atom):
            vacf2[e] = autocorr(vM[:, e, dim])
        vacf3[dim] = vacf2.sum(axis=0)

    vacf1 = vacf3.sum(axis=0)
    fftc1 = np.fft.fft(vacf1)
    psd   = np.absolute(fftc1)
    freq  = np.fft.fftfreq(len(vM), d=timestep_ps)
    return freq[:len(vM) // 2], psd[:len(vM) // 2]

# ============================================================
#  MAIN
# ============================================================

def main():
     # --- 1. Parse command-line arguments ---
    parser = argparse.ArgumentParser(description="NVT MD with SO3LR + JAX-MD")
    parser.add_argument("-i", "--input", required=True,
                        help="Input XYZ file (e.g. atoms.xyz)")
    args = parser.parse_args()
    # --- 2. Set up logging to file (must come after args is defined) ---

    log_file = open(args.input.replace(".xyz", ".log"), "w", buffering=1)  # line-buffered

    class Tee:
        """Write to both stdout and a log file simultaneously."""
        def __init__(self, *files):
            self.files = files
        def write(self, data):
            for f in self.files:
                f.write(data)
        def flush(self):
            for f in self.files:
                f.flush()

    sys.stdout = Tee(sys.stdout, log_file)

    print("=" * 65)
    print("  SO3LR NVT Molecular Dynamics")
    print("=" * 65)
    print(f"  Input           : {args.input}")
    print(f"  PBC             : {USE_PBC}")
    print(f"  Temperature     : {TEMPERATURE_K} K")
    print(f"  Time step       : {DT_PS*1000:.2f} fs  ({DT_PS} ps)")
    print(f"  Tau (NHC)       : {TAU_STEPS} steps")
    print(f"  Total MD steps  : {N_CYCLES * STEPS_PER_CYCLE}")
    print("=" * 65)

    # ----------------------------------------------------------
    # 1. Load geometry
    # ----------------------------------------------------------
    positions, atomic_numbers, masses, species, box, ase_atoms = load_xyz(args.input)
    n_atoms = positions.shape[0]
    print(f"\nLoaded {n_atoms} atoms from '{args.input}'")
    if box is not None:
        print(f"Box: {np.array(box)}")

    # ----------------------------------------------------------
    # 2. Space: displacement and shift functions
    # ----------------------------------------------------------
    # fractional_coordinates=True is required when passing box to neighbor
    # list updates. In fractional coords positions live in [0,1)^3 and
    # the box rescales them to real space internally.
    if USE_PBC and box is not None:
        fractional_coordinates = True
        displacement, shift = jax_md.space.periodic_general(
            box=box, fractional_coordinates=fractional_coordinates
        )
        # Convert real-space positions [Ang] -> fractional [0,1)
        positions = positions / box
        print("Using periodic boundary conditions (fractional coordinates).")
    else:
        fractional_coordinates = False
        displacement, shift = jax_md.space.free()
        box = None
        print("Using free boundary conditions (no PBC).")

    # ----------------------------------------------------------
    # 3. SO3LR potential + neighbor lists via to_jax_md
    # ----------------------------------------------------------
    # to_jax_md is the official SO3LR/JAX-MD integration layer.
    # It returns both neighbor list functions AND the energy function,
    # all pre-configured with the correct SR/LR cutoffs for SO3LR.
    print("\nInitializing SO3LR potential and neighbor lists ...")
    neighbor_fn, neighbor_fn_lr, energy_fn = to_jax_md(
        potential=So3lrPotential(
            lr_cutoff=LR_CUTOFF,
            dtype=jnp.float32,   # change to jnp.float64 for double precision
        ),
        displacement_or_metric=displacement,
        box_size=box,
        species=atomic_numbers,
        capacity_multiplier=CAPACITY_MULTIPLIER,
        buffer_size_multiplier_sr=BUFFER_SR,
        buffer_size_multiplier_lr=BUFFER_LR,
        minimum_cell_size_multiplier_sr=1.0,
        disable_cell_list=(box is None),    # must disable for free BC
        fractional_coordinates=fractional_coordinates,
    )

    # JIT-compile the energy and force functions up front
    energy_fn = jax.jit(energy_fn)
    force_fn  = jax.jit(jax_md.quantity.force(energy_fn))

    # Allocate neighbor lists on the initial positions
    nbrs    = neighbor_fn.allocate(positions,    box=box)
    nbrs_lr = neighbor_fn_lr.allocate(positions, box=box)

    # ----------------------------------------------------------
    # 4. Geometry minimization (optional)
    # ----------------------------------------------------------
    if MINIMIZE:
        print(f"\nRunning FIRE minimization "
              f"({MIN_CYCLES} cycles x {MIN_STEPS} steps) ...")

        fire_init, fire_apply = jax_md.minimize.fire_descent(
            energy_fn, shift,
            dt_start=MIN_DT_START,
            dt_max=MIN_DT_MAX,
            n_min=2,
        )
        fire_apply = jax.jit(fire_apply)

        fire_state = fire_init(
            positions,
            box=box,
            neighbor=nbrs.idx,
            neighbor_lr=nbrs_lr.idx,
        )

        @jax.jit
        def step_fire_fn(i, carry):
            fire_state, nbrs, nbrs_lr = carry
            fire_state = fire_apply(
                fire_state,
                neighbor=nbrs.idx,
                neighbor_lr=nbrs_lr.idx,
                box=box,
            )
            # Note: SR neighbor update uses 'neighbor=', LR uses 'neighbor_lr='
            nbrs = nbrs.update(
                fire_state.position, neighbor=nbrs.idx, box=box
            )
            nbrs_lr = nbrs_lr.update(
                fire_state.position, neighbor_lr=nbrs_lr.idx, box=box
            )
            return fire_state, nbrs, nbrs_lr

        print(f"  {'Cycle':>5}  {'E (eV)':>14}  {'Fmax (eV/Ang)':>14}")
        print("  " + "-" * 38)
        for i in range(MIN_CYCLES):
            fire_state, nbrs, nbrs_lr = jax.lax.fori_loop(
                0, MIN_STEPS, step_fire_fn, (fire_state, nbrs, nbrs_lr)
            )
            E    = float(energy_fn(fire_state.position,
                                   neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx,
                                   box=box))
            Fmax = float(jnp.abs(force_fn(fire_state.position,
                                          neighbor=nbrs.idx,
                                          neighbor_lr=nbrs_lr.idx,
                                          box=box)).max())
            print(f"  {i:5d}  {E:14.4f}  {Fmax:14.4f}")

        positions = fire_state.position
        # Reallocate neighbor lists from the relaxed geometry
        nbrs    = neighbor_fn.allocate(positions, box=box)
        nbrs_lr = neighbor_fn_lr.allocate(positions, box=box)
        print("Minimization done.")

    # ----------------------------------------------------------
    # 5. NVT Nose-Hoover Chain integrator
    # ----------------------------------------------------------
    print(f"\nInitializing NVT thermostat (T={TEMPERATURE_K} K) ...")

    nvt_init_fn, step_nvt_fn = jax_md.simulate.nvt_nose_hoover(
        energy_fn, shift, dt=DT, kT=KT, tau=TAU,
    )
    step_nvt_fn = jax.jit(step_nvt_fn)

    key   = jax.random.PRNGKey(RANDOM_SEED)
    state = nvt_init_fn(
        key, positions,
        box=box,
        neighbor=nbrs.idx,
        neighbor_lr=nbrs_lr.idx,
        kT=KT,
        mass=masses * unit['mass'],   # convert amu to JAX-MD metal mass units
    )

    # Fix float32/float64 NHC chain mass dtype mismatch (see earlier discussion)
    state = state.set(chain=state.chain.set(
        mass=state.chain.mass.astype(jnp.float32)
    ))

    # Use jax_md.quantity.temperature -- no need to reimplement this
    T_init = float(
        jax_md.quantity.temperature(momentum=state.momentum, mass=state.mass)
        / unit['temperature']
    )
    print(f"  Initial T = {T_init:.1f} K")

    # ----------------------------------------------------------
    # 6. JIT-compiled inner MD loop
    # ----------------------------------------------------------
    @jax.jit
    def run_n_steps(state, nbrs, nbrs_lr):
        """Run STEPS_PER_CYCLE NVT steps as one compiled XLA block."""

        def one_step(i, carry):
            state, nbrs, nbrs_lr = carry
            state = step_nvt_fn(
                state,
                neighbor=nbrs.idx,
                neighbor_lr=nbrs_lr.idx,
                kT=KT,
                box=box,
            )
            # SR and LR neighbor lists use different keyword for update
            nbrs = nbrs.update(
                state.position, neighbor=nbrs.idx, box=box
            )
            nbrs_lr = nbrs_lr.update(
                state.position, neighbor_lr=nbrs_lr.idx, box=box
            )
            return state, nbrs, nbrs_lr

        return jax.lax.fori_loop(0, STEPS_PER_CYCLE, one_step,
                                 (state, nbrs, nbrs_lr))

    # ----------------------------------------------------------
    # 7. Main MD loop
    # ----------------------------------------------------------
    total_steps = N_CYCLES * STEPS_PER_CYCLE
    print(f"\nStarting MD: {N_CYCLES} x {STEPS_PER_CYCLE} = {total_steps} steps\n")
    print(f"  {'Cycle':>6}  {'Time (ps)':>10}  {'T (K)':>8}  "
          f"{'Epot (eV)':>14}  {'Wall (s)':>8}")
    print("  " + "-" * 58)

    # Allocate velocity storage array: one frame per write event
    n_write_frames = N_CYCLES // WRITE_EVERY_N_CYCLES
    vel_store = np.zeros((n_write_frames, n_atoms, 3), dtype=np.float32)
    write_idx = 0

    pos_fh     = open(POS_TRAJ_FILE, "w")
    total_wall = 0.0

    for cycle in range(N_CYCLES):
        t0 = time.time()

        state, nbrs, nbrs_lr = jax.block_until_ready(
            run_n_steps(state, nbrs, nbrs_lr)
        )

        # Reallocate neighbor list if it overflowed (forces would be wrong)
        if nbrs.did_buffer_overflow:
            print(f"  WARNING cycle {cycle+1}: SR neighbor list overflow! "
                  "Reallocating.")
            nbrs = neighbor_fn.allocate(state.position, box=box)
        if nbrs_lr.did_buffer_overflow:
            print(f"  WARNING cycle {cycle+1}: LR neighbor list overflow! "
                  "Reallocating.")
            nbrs_lr = neighbor_fn_lr.allocate(state.position, box=box)

        elapsed     = time.time() - t0
        total_wall += elapsed
        sim_time_ps = (cycle + 1) * STEPS_PER_CYCLE * DT_PS

        # jax_md built-in functions for kinetic temperature and potential energy
        T_inst = float(
            jax_md.quantity.temperature(momentum=state.momentum, mass=state.mass)
            / unit['temperature']
        )
        E_pot = float(energy_fn(state.position,
                                neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx,
                                box=box))

        print(f"  {cycle+1:6d}  {sim_time_ps:9.4f}ps  "
              f"{T_inst:8.1f}  {E_pot:14.6f}  {elapsed:8.2f}")

        if (cycle + 1) % WRITE_EVERY_N_CYCLES == 0:
            pos_real = positions_to_real(state.position, box, fractional_coordinates)

            # Safely get a (N,) mass array regardless of what shape state.mass has
            mass_np = np.array(state.mass).flatten()
            if mass_np.size == 1:
                mass_np = np.broadcast_to(mass_np, (n_atoms,))

            mom_np     = np.array(state.momentum)          # (N, 3)
            vel_ang_fs = mom_np / mass_np[:, None] / 1000.0  # (N, 3) in Ang/fs

            # Store velocity frame in numpy array
            vel_store[write_idx] = vel_ang_fs
            write_idx += 1

            step_n = (cycle + 1) * STEPS_PER_CYCLE
            write_frame(pos_fh, pos_real, species,
                        comment=(f"step={step_n} time={sim_time_ps:.4f}ps "
                                f"T={T_inst:.2f}K Epot={E_pot:.6f}eV"))
        
    pos_fh.close()

    # Save velocity trajectory as numpy binary (much faster than text for large arrays)
    np.save(VEL_TRAJ_FILE, vel_store)
    print(f"\n  Velocity array shape : {vel_store.shape}  -> {VEL_TRAJ_FILE}")

    # Compute and save Power Spectral Density from the VACF
    # The PSD frequency resolution is 1 / (n_frames * frame_dt_ps) and the Nyquist limit is 1 / (2 * frame_dt_ps).
    # To get better frequency resolution, increase N_CYCLES; to push the Nyquist higher, decrease WRITE_EVERY_N_CYCLES.
    
    # The time step between stored frames (in ps)
    frame_dt_ps = DT_PS * STEPS_PER_CYCLE * WRITE_EVERY_N_CYCLES
    freq, psd = fftauto(vel_store, timestep_ps=frame_dt_ps)

    psd_file = "psd.dat"
    np.savetxt(psd_file,
            np.column_stack([freq, psd]),
            header="freq_per_ps   PSD",
            fmt="%.6e")
    print(f"  PSD saved            : {psd_file}  "
        f"(freq range: 0 -- {freq.max():.2f} ps^-1)")

    print(f"\nMD finished. Total wall time: {total_wall:.1f} s "
          f"({total_wall/60:.1f} min)")

    # ----------------------------------------------------------
    # 8. Write final positions
    # ----------------------------------------------------------
    final_pos_real = positions_to_real(state.position, box, fractional_coordinates)

    # Build a proper 3x3 cell for ASE regardless of how box is stored
    if box is not None:
        box_np = np.array(box)
        if box_np.ndim == 0 or box_np.shape == (1,):
            # Scalar/length-1 cubic box -> 3x3 diagonal
            L = float(box_np.flat[0])
            cell_3x3 = np.eye(3) * L
        elif box_np.shape == (3,):
            # Orthorhombic [Lx, Ly, Lz] -> 3x3 diagonal
            cell_3x3 = np.diag(box_np)
        else:
            # Already 3x3
            cell_3x3 = box_np
    else:
        cell_3x3 = None

    final_atoms = Atoms(
        symbols=species,
        positions=final_pos_real,
        cell=cell_3x3,
        pbc=USE_PBC and box is not None,
    )
    write(FINAL_POS_FILE, final_atoms)

    print(f"\n  Positions trajectory : {POS_TRAJ_FILE}")
    print(f"  Final positions      : {FINAL_POS_FILE}")
    print("Done.")


if __name__ == "__main__":
    main()
