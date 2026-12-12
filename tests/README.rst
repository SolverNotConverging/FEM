FEM tests
=========

Run ``python -m pytest`` from the repository root after ``uv sync --locked``.
The test group includes Qt and PyVista. Test modules mirror the package
in ``tests/common/``, ``tests/eigenfrequency/``,
``tests/electrostatics/``, ``tests/waveguide/``, ``tests/periodic/``,
``tests/scattering/`` and ``tests/antenna/``; cross-family checks live directly
in ``tests/``.
``tests/conftest.py`` selects the Agg and offscreen Qt backends, so no display is
needed. Gmsh needs its platform runtime libraries; Linux typically needs libGLU.

CI runs ``python -m pytest -m "not slow"`` with single-threaded OpenBLAS.
Run ``python -m pytest -m slow`` locally for the larger antenna and scattering
solves, periodic-mode comparisons, and microstrip calculation. A manual CI
run with ``extended_physics`` splits the antenna and other reference problems
into separate jobs, each limited to 90 minutes, 6 GiB and two CPUs.

Fast cross-family checks::

    python -m pytest tests/test_documentation.py tests/test_public_api.py tests/test_examples.py tests/common

Lifecycle and archive checks::

    python -m pytest tests/test_lifecycle.py tests/test_archive_contract.py

Run the 1D/2D examples (opens no windows; writes to temporary folders) or set
``FEM_RUN_EXAMPLES=all`` to include the ``3d_*`` scripts::

    FEM_RUN_EXAMPLES=1 python -m pytest tests/test_examples.py

The ordinary suite masks CUDA and SPARTA. Installed PARDISO remains available.
CI checks the default SciPy environment separately from the PARDISO job.
Set ``FEM_TEST_CUDA=1`` for real CUDA devices or ``FEM_TEST_SPARTA=1`` on
supported ARM hardware. To include both automatic and explicit CUDA paths::

    FEM_TEST_CUDA=1 python -m pytest tests/test_cuda_solvers.py tests/common/test_gpu.py tests/common/test_gpu_resident.py tests/common/test_hybrid.py tests/common/test_eigenvalue_regressions.py tests/eigenfrequency tests/periodic/test_mode_contracts.py tests/waveguide/test_cutoff.py -v

This runs CPU/CUDA agreement checks for every solver family and the shared GPU
eigensolver; verify that the tests pass rather than skip. A fresh
``CUPY_CACHE_DIR`` also exercises kernel compilation.

Generated documentation::

    python scripts/generate_api_reference.py --check
    python scripts/check_documentation.py

Analytical checks live in `benchmarks <../benchmarks/README.md>`_; run them when
changing numerical methods.
