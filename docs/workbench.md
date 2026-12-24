# 3D antenna workbench

Install FEM with the [`viewer` extra](getting_started.md#install) and run
`fem gui [path]` on a desktop with OpenGL support. Omit the path to start
with a blank antenna, or supply an editable antenna JSON project, an antenna
HDF5 result or saved port modes. From a checkout, run
`python examples/antenna/launch_gui.py` to start with the microstrip-fed
patch already loaded.

## Try a round-wire dipole

Choose **File → Round-wire dipole** or run `fem gui --example dipole`.
The two PEC arms span 470 mm from tip to tip. A cylindrical 50 Ω lumped
port fills the 4 mm gap. Select **Ports → Feed** to inspect both contacts.
Edit `radius` or `gap` under **Parameters** to change the wire and feed
together. The surrounding domain, PML and far-field monitor follow the model.

![Cylindrical port fitted to both circular wire ends in the dipole example](../shared_images/antenna-dipole-feed.png)

Choose **Build mesh**, inspect the mesh, then **Compute** to sweep five
frequencies from about 270 to 330 MHz. Open **Results → 1D polar cut** and
compare the XY and XZ planes. A z-directed dipole radiates most strongly
broadside and weakly along its axis. The initial mesh is deliberately coarse.
Refine it before drawing conclusions about matching or resonance.

## Try the microstrip-fed patch

1. Choose **File → Microstrip-fed patch**, then **View → Fit solids**
   (**Ctrl+1**). **Ctrl+0** brings the full air domain back into view.
2. In **Geometry**, select **Patch** and **Feed line**. Both are sheets
   of **Patch metal** with surface impedance 0.05 + 0.02j Ω. Each follows
   the top of **Laminate**, a 1.6 mm FR-4 layer on a copper ground plane.
   Edit `hs` to move both sheets. The radiator measures 25.6 × 37 mm.
   The `strip`, `clearance` and `inset` parameters control the 3 mm line,
   the 1 mm clearance on each side and the 8.4 mm depth of the notch.
   **Ctrl+Z** undoes an edit.
3. Choose **Ports → Feed**, enter **2.45** in **Preview (GHz)** and click
   **Calculate port modes**. Inspect the field between the strip and
   ground. The preview starts with electric field magnitude. Choose
   **Quantity → real** for arrows or check **Mesh** to see the local
   refinement. Mode 1 drives the model. The other two modes are retained
   in the port termination. The 45 × 20 mm YZ grid marks the numerical
   aperture of the unshielded microstrip. Its lower edge sits on the
   copper ground and its position follows the board edge at `port_x = -A/2`.
   To check the effect of the finite window, increase `port_w` and `port_h`
   to 54 and 24 mm, recalculate and compare the field and effective index.
4. Return to the model. **Study → Frequency sweep** covers 2.35 to
   2.55 GHz in five samples. Choose **Mesh → Build mesh** (**F6**) and
   inspect the line, notch and port in **3D Mesh** or **2D Section**.
5. Press **F5**, choose a new HDF5 path and inspect S11 in **Results**.
   The example starts with a **Coarse** mesh and zero refinements
   so the workflow runs quickly. Compare finer meshes and more frequency
   samples before drawing conclusions about resonance or losses.

**File → Lumped-fed patch** keeps a separate 50 Ω gap-fed example with
a 3.0–3.4 GHz sweep. Its solid radiator uses **Patch metal** on every exposed
face. Both examples assign the material in Geometry. Existing saved
projects retain their individual face overrides.

![Electric field magnitude of the fundamental microstrip mode at 2.45 GHz](../shared_images/antenna-port-mode.png)

## Place a solid

The **Model Builder** lists the model in construction order. Select a node
to display its **Settings** next to **Graphics**.

1. Select a built-in material under **Materials** or choose **Add material**.
   For a new dielectric, enter its name and relative permittivity, set the
   loss tangent and relative permeability as needed, then choose **Apply**.
   The active material is used for new objects. Changing it leaves
   objects already placed in the model untouched.
2. Choose **Geometry → Block**. Set **Width**, **Depth** and **Height** in mm.
   **Base** determines whether **x**, **y**, **z** locate the minimum corner
   or the centre. A cylinder uses radius, height and the centre of its lower
   face, extending along positive Z. A sphere uses its radius and centre.
3. Inspect the amber preview and the cross at the reference point.
   **Build** applies the feature and regenerates dependent objects.
   **Cancel** or **Esc** discards the edit. Click a feature in the tree to
   see its settings again. Double-click a custom material to edit its properties.
4. Under **Physics**, review **Physics settings** and **PML**.
   Build a mesh and choose **File → Save**
   to keep the model as a `.fem.json` project.

The **Materials** tab shows the active material, its properties and the
objects that use it. Select a custom material to edit it. Delete becomes
available when no feature, profile or boundary uses that material.
Built-in materials are read-only. Switch to **Geometry** to place the
next object using the active material.

In an **Antenna** project, the last solid in **Geometry** supplies the
material wherever solids overlap. To make a bore, place a PEC cylinder and
then a smaller Vacuum cylinder inside it. The second cylinder replaces
metal only in their shared volume. No subtraction is needed.

Right-click a step in **Geometry** or **History** and choose **Move earlier**
or **Move later** to change the order. Operations must follow their inputs.
Editing dimensions keeps the step in place. Hiding the vacuum reveals the
walls of the bore and leaves the mesh materials unchanged. Use **Ctrl+Z**
to undo a change of order.

Use **Add parameter** to define dimensions before placement. For example,
set `A = 50`, `B = 25`, `hs = 1.5` and `th = 0.1`. Create a block with size
`A`, `B`, `th+hs`, base **Center** and position `0`, `0`, `(th+hs)/2`.
Its bottom stays on the XY plane when either thickness changes.

Use mm for lengths, GHz for frequency and degrees for rotation.
Expressions accept numbers, parameter names, parentheses and
`+`, `-`, `*`, `/`, `**`. Parameter names must be ASCII Python identifiers.
Omit unit suffixes. Double-click expressions in the **Parameters** table to edit them.

## Build profiles and layers

Choose the material first. Under **Geometry**, add a **Work plane** and
enter its signed offset from the origin. Use **Apply** to keep the plane.
The two profile coordinates and the extrusion direction depend on the plane.

| Plane | u | v | Offset and extrusion axis |
| --- | --- | --- | --- |
| XY | x | y | +z |
| XZ | x | z | +y |
| YZ | y | z | +x |

Select **Rectangle**, **Circle** or **Polygon**. Enter dimensions and a
position, or one `u, v` vertex pair per line for a polygon. The polygon
closes automatically. Coordinates and dimensions can reference parameters.
Check the highlighted profile and choose **Apply**. Profiles are reusable
construction geometry. Use them to build a sheet or extrude a solid.

Choose **Extrude** and check the profile and material. Set **Start from**
to the plane, enter an offset and a positive thickness, then choose **Build**.
For another layer, select the next material and use **Add layer**. Choose
a profile on the same work plane and set **Start from** to the top of an
earlier extrusion. Zero offset keeps the layers touching. A positive offset
leaves a gap. The top position updates whenever the supporting layer moves
or changes thickness. The same profile can serve several materials.

## Edit the construction sequence

Select a solid and use **Translate**, **Rotate** about global Z, **Unite**,
**Subtract** or **Intersect**. For a through hole, add a cylinder that extends
past both faces of the block. Select the block and choose **Subtract** with
the cylinder as the **Tool**. Each operation replaces its inputs with one
connected solid. Review the resulting material before choosing **Build**.
Hiding a solid changes its visibility only. Use **Ctrl+Z** and **Ctrl+Y** to
undo and redo changes.

Older projects with min/max brick or cylinder bounds retain their original
expressions. Mouse placement remains available under **Geometry → Grid tools**.
Pick two corners for a brick, or the centre and rim for a cylinder. Hold
**Shift** to snap to the XY grid, then check the Z limits before building.

## Compare meshes and run a study

1. Choose **File → Two-port waveguide**. Inspect the dimensions of the
   dielectric-filled guide in the **Parameters** table and open **Mesh**.
   **Geometry order** controls the shape of curved edges and faces. Choose
   Q1 (linear), Q2 (quadratic, default) or Q3 (cubic) independently of the
   field order. The mesh preview and section views follow the curved
   element geometry. Mesh lines mark the original element boundaries.
2. Choose **Build mesh** (**F6**) to generate the first tetrahedral mesh.
   Choose a different preset or enter a new maximum size such as `7` mm,
   then build again. Manual presets use fractions of the longest domain side.
   The mesher treats size as a target. Inspect the measured edge lengths.
3. Select a row under **Compare meshes** or a mesh in the tree. **3D Mesh**
   opens by default. Rotate the meshed objects to inspect their surfaces.
   Toggle **Full domain** to see the exterior of the entire physical mesh,
   including the surrounding air. If no separate object surfaces exist,
   this exterior is shown directly. Choose **2D Section** and select XY,
   YZ or XZ. Move the slider or type a coordinate in mm to inspect the
   interior. Each view remembers its own camera.
   Compare the node count, number
   of tetrahedra, edge lengths and minimum mean-ratio quality. A regular
   tetrahedron has quality 1 and a collapsed one has quality 0.
4. The first build selects the initial study mesh. Later builds are previews.
   Choose **Use for study** or select a mesh in **Study → Mesh selection**.
   The study row is bold. Set **Max. refinements** to zero for a fixed mesh
   or apply a positive limit with **Use for study** to allow refinement.
5. Choose **Compute** (**F5**) and an output path such as `guide.h5`. The
   worker rebuilds the selected initial mesh and checks its coordinates,
   connectivity and material tags against the preview before solving. A mismatch
   stops the run. Computing without a preview builds the current settings directly.
   The result opens in **Results**. **Results → Final mesh** shows the mesh used
   for the returned solution, including any refinement.

The project and exported Python store the selected mesh settings. Comparison
meshes are held in memory for this session. Geometry, parameter, port and
material changes clear the alternatives. Rebuild them after reopening a project.

![Coarse mesh on the microstrip-fed patch, refined at the board edge](../shared_images/antenna-mesh.png)

For antenna studies, **Physics-controlled** sizing uses a wavelength target
based on the chosen density and element order. The panel shows the frequency
used for sizing and the target elements per wavelength. A sweep uses its
highest frequency for the initial mesh. Compare this mesh with another
preset or switch to **Manual size** to specify a maximum size in mm.

Meshing and solving run in a separate process. Use **Stop** to cancel a job.
A failed or cancelled job leaves the previous result file intact. The examples
start with zero refinements. Check mesh convergence before using the results.

## Choose a solver backend

Open **Study 1** in the tree or select the **Study** tab. The **Solver backend**
menu appears above the mesh selection. New projects start with **Auto**. The solver
uses the assembled problem size and the available hardware to choose a
backend. Changing it preserves your candidate meshes and updates the
exported Python script. **Physics → Physics settings** uses the same choice.
Unavailable backends are greyed out. Hover over one to see why.
Opening a saved project preserves its explicit choice. If that choice is
unavailable here, select Auto or another enabled backend before computing.
The independent 2D port preview selects its backend automatically.

**File → New antenna** starts a blank [antenna model](solvers/antenna.rst).
The waveguide, dipole and patch examples use the same driven solver. For cavity
resonances, use the [eigenfrequency solver](solvers/eigenfrequency.rst) in
Python. Open saved results from any solver with `fem view result.h5`.

### Choose a material model

The templates use a vacuum background. Material fields accept parameter
expressions. Dielectric properties are isotropic and constant across a sweep.

| Type | Inputs | Use |
| --- | --- | --- |
| Dielectric | Positive relative permittivity and permeability, nonnegative loss tangent | Bulk regions in cavities and antennas. A loss tangent of zero gives a lossless medium. |
| Conductor | Conductivity in S/m and relative permeability, both positive | Antenna metal with surface impedance calculated at each frequency. Assumes a thick, smooth good conductor. |
| Impedance | Resistance and reactance in Ω | Constant nonzero surface impedance for an antenna. Resistance must be nonnegative. |

In antenna models, expand **Materials → Metals** for Copper, Aluminium,
Gold, Molybdenum, Palladium, Silver, Tungsten and Zinc. Select a metal to
see its conductivity and permeability. If an older project already has a
custom material with a newly reserved name, the workbench adds a unique
`(custom)` suffix and preserves its values and assignments.

The FR-4 example uses εr = 4.4 and tan δ = 0.02. Use the values for your
laminate when modelling your own board. **Results** reports bulk material
loss separately from conductor loss when these values are available.

### Set the antenna radiation box

Open **Physics → PML** to inspect the outer box and automatic far-field
monitor. Under **Placement**, **Automatic** fits a perfectly matched layer
(PML) around all solids and ports. The vacuum gap to its inner face is λ₀/4.
The layer extends another λ₀/3 outwards on all six sides. For a sweep, λ₀
is the free-space wavelength at the **lowest** frequency. The initial mesh
uses the **highest** frequency.

Choose **Distance**, **Thickness** or **Thickness and distance** to override
the gap, layer thickness or both with positive values or expressions in mm.
Any remaining dimension stays automatic. Older antenna projects retain
**Fixed bounds**. These six coordinates include the PML. In this mode,
leaving thickness blank uses λ₀/3 at the solver frequency, which is the
upper end of a sweep.

### Place an impedance sheet or solid

Choose **Materials → Add material**, set **Type** to **Impedance** and enter
resistance and reactance in ohms. Apply the material, then open **Geometry**.
You can also use built-in **Copper** for frequency-dependent impedance or
**PEC** for an ideal conductor.

- For a solid, place a block, cylinder, sphere or extrusion. The solver excludes
  the metal interior from the field mesh and applies the material to every
  exposed surface, including curved walls and the inside of a bore.
- For a rectangular sheet, set exactly one **Block** size to zero. For example,
  set the height to zero for an XY sheet. A positive height makes it a solid again.
- For a sheet from a profile, create a rectangle, circle or polygon on a
  work plane and select **Geometry → Sheet**. Set **Start from** to the plane
  or the top of an earlier layer on that plane. Use zero offset for a patch
  that follows the top of its substrate.

A sheet applies the same boundary condition separately on both sides.
Fields can go around the rim. If one side touches a solid conductor, only
the exposed side participates in the solve. Later sheets replace overlapping
areas in the same plane. To embed a sheet in dielectric, place the dielectric
first. A later volume replaces the part of a sheet inside it.

### Override a single face

To change just one face of a solid, choose **Geometry → Faces → Pick face**
and click the planar conductor face in the 3D model. Alternatively, choose
**Geometry → Faces → Override face impedance** and select the conductor
and face by name. Select
copper or a custom impedance and apply it. Other faces retain the conductor's
original condition. A face assignment appears in the tree and is highlighted
when selected.

Face names use global coordinates. For example, `z+` is the upper face of a
box. Supported targets include box sides, extrusion caps and exposed parts
of these faces after a subtraction. The face must remain axis-aligned and
exposed. Curved walls, oblique faces and new interior cut surfaces cannot
receive individual assignments. See the antenna guide for the corresponding
per-face loss metadata in the saved results.

### Configure excitation and frequency

Click **Ports** in the model tree to open **Add lumped port** and
**Add waveguide port**. Use **Defined ports** or select a port in the tree
to edit an existing feed. The **Physics** toolbar also offers both types.

Both port types accept amplitude in √W and phase in degrees. A zero
amplitude makes the port passive. Choose a placement **Method** in Settings.

- **Physics → Waveguide port** follows the end of the guide filling.
  Use **Cylinder end** for a circular bore or **Block face** for a
  rectangular bore. When both are available, choose **Solid face**.
  Select the vacuum or dielectric solid and its face, or use **Pick face**
  in Graphics. The aperture and position follow that face. For manual
  placement, choose **Coordinates**, enter the normal and plane position,
  then set the four limits of a **Rectangle** or the centre and radius of
  a **Circle** in mm. Choose the excitation **Mode** starting
  at 1. Set **Modes per port** under **Physics → Physics settings**.
- For an unshielded feed, set **Port type → Microstrip** in the waveguide
  port editor. Enter the plane at the end of the substrate with free space
  behind it. Keep the strip inside the window, with one entire edge on
  ground and room for the field to decay above and to both sides of the
  strip. **Port rear flux** in Results gives the power absorbed by the
  numerical termination on the air side of the window.
- **Physics → Lumped port** defines a rectangular or cylindrical gap.
  Enter the reference impedance in ohms. Both ends must touch conductors.
  - With **Coordinates**, choose a direction and enter six bounds for a
    rectangular gap. For **Cylinder**, enter the two axial limits, the
    transverse centre and the radius in mm.
  - With **Between faces**, select the lower and upper conductors and the
    lower conductor's positive face, or use **Pick two faces**. Both ends
    follow the geometry. For **Cylinder**, **Automatic** fits the aperture
    to the smaller of two coaxial ends or to the available area where a
    round end faces a flat pad. Choose **Custom** to set the centre and
    radius yourself. The entire disk must fit on both terminals.

Waveguide face links require a complete axis-aligned rectangular face or
circular end, including matching extrusions. Lumped links can use flat
rectangular or circular terminals. A sheet can feed a gap along its normal.
For a cut solid, use coordinates that match the exposed aperture.

For a frequency range choose **Study → Frequency sweep**, set **Linear sweep**,
then enter the start and stop in GHz and at least two samples. Both endpoints
are included. Choose **Apply**. The solver evaluates all samples on one final
mesh, including any requested adaptive refinement. To run just one sample,
choose **Single frequency** instead.

### Preview waveguide modes

1. Choose **File → Circular waveguide** and select **Input** under **Ports**
   in the Model Builder. This example uses a 13 mm radius vacuum bore at 8 GHz.
2. Set **Preview (GHz)** at the top of Settings or keep the study frequency.
   For a sweep the default is the stop frequency.
   Choose **Calculate port modes**. FEM builds the 3D mesh and solves
   the eigenmode problem on the selected cross-section only. You can check
   one end while the other still has an incorrect aperture.
3. In **Port Modes**, select a mode and inspect its electric and magnetic
   fields. Choose **Save modes…** to keep this preview as a separate HDF5
   file. The preview frequency leaves the study settings unchanged.
4. Choose **Use mode** to set the displayed mode as the port excitation.
   Check the amplitude and phase, then choose **Apply**. A preview can
   also be calculated while editing a port, before applying the placement.

An existing rectangular port keeps its coordinates when you open a saved
project. For a circular guide, edit it, choose **Cylinder end**, select
the inner cylinder and choose **z−** or **z+**. Repeat for the opposite end.
Use zero amplitude for a passive output.

For a hollow guide **preview**, the filling can end flush with the conducting wall.
The port must span the full opening and have a conducting rim. For a
**driven solve**, recess each port end into the metal so it has conducting
backing. The example leaves 0.5 mm of metal beyond each end. For an
open-ended radiator, leave the radiating end open and put the drive at
the backed end only. **File → Open-ended waveguide** builds this antenna.
Select **Feed** to preview it, then press **F5** and choose **Directivity**
in the result viewer to see its radiation pattern.

Below cutoff the viewer still displays evanescent modes. A driven waveguide
port needs a propagating mode. For instance, a 9 mm radius vacuum bore at
8 GHz is below the first cutoff. Try a 12 GHz preview or increase the radius.

## Inspect far-field patterns

Open **File → Open-ended waveguide** and compute, or reopen an antenna
HDF5 result with a far-field monitor. For a sweep, select the case to view.

- **Results → 3D far field** shows the radiation pattern. Choose **Directivity**,
  **Gain** or **Realized gain**. Toggle **Show structure** to show or hide the
  conductors and dielectric regions stored in the result. The viewer centres
  and uniformly scales the antenna to fit the dimensionless plot. The scale
  has no effect on the field values. The surrounding vacuum and PML are omitted.
- **Results → 1D polar cut** plots a full circle at 1° intervals. Choose
  **XY**, **XZ**, **YZ** or **Custom**. In XY, 0° is +X and 90° is +Y.
  Vertical cuts start at +Z, with 90° along +X for XZ or +Y for YZ.
  **Custom** rotates this vertical plane around Z, with azimuth measured
  from +X toward +Y. Choose **dBi** or **linear** to change the radial
  scale. The chart identifies the peak in that cut. Move the pointer
  over the plot to read the sampled value, including below the display floor.

The standalone viewer opened by `result.show()` or `fem view patch.h5`
has the same **3D far field** and **1D polar cut** toolbar actions.
Both views use the saved far-field data. Changing the plane does not rerun
the 3D simulation.

![Directivity and the patch structure in the antenna workbench](../shared_images/antenna-workbench-results.png)

## Reopen results and export Python

**File → Open** accepts projects and FEM archives. **Open results** loads
an HDF5 snapshot into the [result viewer](getting_started.md#view-results)
without changing the editable project.
Previously saved fields still describe the earlier run. Save the JSON
project separately to keep parameter expressions and construction history.
An antenna sweep opens on **Frequency sweep**. Switch to **S-parameters**
or a field component and choose a case to inspect an individual frequency.
For models with face assignments, the summary shows total surface loss.
Open **Solve details** to see the loss on each assigned face in watts.

Review the **Python** tab, then choose **File → Export Python**. Run the
export with FEM installed and choose a new output path.

```sh
python patch.py --output replay.h5 --view
```

Omit `--view` for a batch solve without Qt. The script defaults to an HDF5
file beside the script with the same stem and refuses to overwrite it.

For a script exported from **Two-port waveguide**, use `--port-modes NAME`
to save only the selected port's modes. The optional `--frequency-ghz`
overrides the preview frequency.

```sh
python waveguide.py --port-modes input --frequency-ghz 8 --output input-modes.h5 --view
```
