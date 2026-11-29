Plane-wave scattering examples
==============================

Run either script from the repository root after installing FEM::

    python examples/scattering/2d_dielectric_cylinder.py
    python examples/scattering/3d_copper_sphere.py

The `2D cylinder <2d_dielectric_cylinder.py>`_ example saves one Matplotlib
figure and a reloadable result per polarization (``TE.h5`` and ``TM.h5``). Each figure contains the incident, total and
scattered field and the angular scattering width in metres.

The `3D sphere <3d_copper_sphere.py>`_ example applies the copper surface
impedance at 3 GHz. It opens a VTK viewer and writes a ParaView collection
containing complex electric fields on tetrahedra and bistatic RCS in m² on a
radial surface. It also saves ``results.h5`` for the FEM viewer. Files are under ``outputs/<example>/`` beside each script.

The cylinder starts with ``Fine`` to sample the dielectric interior. The sphere starts
with ``Normal`` and curvature-based sizing on its surface. Both use a five-layer PML.
The cylinder allows three updates to check successive backscatter widths and
then compare PML layers at fixed physical resolution. The sphere uses the
field residual and allows two updates.

See the `solver guide <../../docs/solvers/scattering.rst>`_ for incidence,
materials, mesh convergence and CUDA selection.

To view a saved run, open `view_result.py <post_processing/view_result.py>`_,
set ``RESULT_FOLDER`` to its output folder, and run the file in your editor.
Use ``RESULT_FILE`` to select the HDF5 result within that folder.
