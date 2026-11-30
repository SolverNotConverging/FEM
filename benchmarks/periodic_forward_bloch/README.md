# Independent one-way Bloch verification

This benchmark verifies complex effective indices of a 2D grounded-slab
leaky-wave cell. It extracts right-decaying Bloch multipliers from the
two-face transfer problem and compares them with FEM's forward Bloch modes
and a Floquet-harmonic radiation boundary.

For the 20 GHz grounded-slab cell, the transfer result differs from the
exact Floquet-harmonic radiation boundary by `1.9e-6` in complex effective
index.

The runner prints the compared indices and errors. To use an existing mesh,
first generate the example archive and then pass `--archive`. The option also
accepts a path to another saved example mesh.

```sh
python -m benchmarks.periodic_forward_bloch.periodic_forward_bloch
python examples/periodic/2d_leaky_wave_antenna.py
python -m benchmarks.periodic_forward_bloch.periodic_forward_bloch --archive
```

[Periodic solver guide](../../docs/solvers/periodic.rst) · [Benchmark index](../README.md)
