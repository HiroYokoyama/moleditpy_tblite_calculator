# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

Bugs that produced wrong results without any visible error are marked
**Wrong results**, with the versions they affected and what to redo. Several
of them looked plausible on screen, so files and figures made with an affected
version are worth checking.

## 0.5.5 — 2026-12-26

### Fixed

- The tooltip of **Load results…** named a `.json` file; the file is `.pmetbl`.

## 0.5.4 — 2026-12-25

### Fixed

- Orbital cubes (0.5.3 and earlier): values below 1e-99, found far from the
  atoms of a large molecule, ran into the next column, so the cube could not
  be read, and the orbital shown before stayed in the view. Such values are
  now written as 0. A cube that cannot be read clears the view and is
  calculated again at the next Show. Save again any cube file that another
  program refuses.

## 0.5.3 — 2026-12-23

### Wrong results

- A project, XYZ or input file saved while a vibration was playing contained
  the displaced geometry (by up to the amplitude, 0.3 A by default). Play and
  Save GIF now draw a copy. Save again any file written during Play.
- Opening a `.pmetbl` file, or the molecule of a loaded run, changed only the 3D structure: the 2D
  drawing and the file name of the open project stayed, so the next save
  wrote both structures into that project. It now opens as a new document,
  after the usual question about unsaved changes. Check projects saved right
  after loading a run of another molecule.
- Load results took an isomer with the same element order (o- and m-xylene)
  for the saved molecule and could put the coordinates on the wrong bonds.
- A long linear molecule that was slightly bent (diacetylene) lost a bending
  mode, which made the ZPE too low. Atoms up to 0.05 A off the axis (was
  0.01) now count as linear. Repeat frequencies of linear molecules that
  list 3N-6 instead of 3N-5 modes.
- The report of a vertical IP/EA run named the method, electric field and
  spin polarisation set in the dialog, although IPEA1-xTB ran without them.
  The numbers were right.
- Show orbital drew the orbital of the last run over another or an edited
  molecule. It is refused now. Cube files were right.

### Fixed

- Molecules loaded from XYZ without chemistry checks (any d- or f-block metal)
  can be calculated; Run stopped with "Failed to read molecule". Such a file
  gives no charge or spin, so Run shows the values and asks first.
- Optimization of an ion in an electric field converges. The field pushed
  the whole ion, so the forces never vanished. Optimization and frequency
  runs now leave that net force out; a single point still reports it.
- Loading results while a mode was playing put the old geometry back.
- Logs asks before it replaces existing `.csv` and `.molden` files.

## 0.5.2 — 2026-12-20

- Sync canonical `mo_engine.py` across the MoleditPy analyzer plugins: optimize `CubeWriter.write` bulk float formatting (~3–3.5× faster `.cube` file output, 100% byte-identical) and add shared-basis multi-orbital evaluation (`evaluate_mos_on_grid` / `BatchCalcWorker`).

## 0.5.1 — 2026-12-18

- Save results is now a menu with two items: **Results file (.pmetbl)…**
  saves the run to reopen later, and **Logs (report, orbital CSV,
  Molden)…** saves the files for reading or for other programs. Before,
  one button wrote all four files together.

## 0.5.0 — 2026-12-18

- New: Save results also writes `<name>.pmetbl`, the whole run as JSON:
  the molecule (MOL block, bonds included), settings, and the full
  result including MO coefficients, normal modes and the optimisation
  trace. Open it with Load results…, MoleditPy's File > Open, or by
  dragging it onto the window: the molecule goes back into the editor
  and every tab is filled again, with orbital plots and mode animation
  working as after a run. Nothing is recalculated.
- New: Save plot… writes the optimisation graph or the IR spectrum as
  PNG or SVG, or its data as CSV.
- New: Save GIF… writes the selected vibration as an animated GIF, with
  the options of the other MoleditPy analyzers (FPS, transparent
  background, high quality adaptive palette).
- New: Arrow scale setting for the displacement arrows.
- The Orbitals tab lists the highest orbital at the top and the lowest
  at the bottom, like an energy-level diagram (alpha block above beta
  for spin-polarized runs), and scrolls to the HOMO. Saved files keep
  the ascending order.
- Optimisation results now record the maximum force of every step.
- No change to the calculations.

## 0.4.1 — 2026-12-18

- The dialog puts the settings in a left column and the results on the
  right. Before, on a 1080p screen, the settings took most of the
  height: the summary rows overlapped and the optimisation and IR plots
  were too small to read. The settings column scrolls when it does not
  fit.
- Scrolling the settings column no longer changes the spin box or combo
  box under the mouse; a field takes the wheel only after you click it.
- Long summary values wrap instead of being cut off; the full text is
  also in the tooltip.

## 0.4.0 — 2026-12-18

- New: Save results… writes a run to disk. tblite runs inside MoleditPy
  and wrote nothing before, so results only lived in the dialog. Three
  files are written under the chosen name:
  - `<name>.txt`: a text report with the settings, summary, per-atom
    charges, energies and forces, orbitals, Wiberg bond orders,
    optimisation steps, frequencies with IR intensities, and the final
    geometry;
  - `<name>_orbitals.csv`: orbital energies and occupations;
  - `<name>.molden`: the basis and MO coefficients, which open in Molden
    Analyzer, Jmol, Avogadro, Multiwfn or PySCF. It is written only
    after the basis passes the same check as the orbital plots, and each
    shell is written normalised, so readers that renormalise contracted
    functions and readers that do not both get the same orbitals.
    PySCF's Molden reader is used in the tests to confirm this.
- No change to the calculations.

## 0.3.0 — 2026-12-18

- New: molecular orbital plots. In the Orbitals tab, select an orbital
  and press Show (or double-click it) to draw its +/- isosurfaces in the
  3D view; Save cube… writes it as a Gaussian cube file. Isovalue,
  opacity, colours, grid points and margin are adjustable, and
  spin-polarized runs plot alpha and beta orbitals separately. The
  orbitals are evaluated with the same engine as the ORCA / Gaussian /
  GAMESS / Molden Result Analyzers.
- tblite does not report its basis set, so the plugin rebuilds the
  GFN2 / GFN1 / IPEA1 basis from tblite 0.8.0's own parameter tables and
  checks it against tblite's overlap matrix before drawing anything. If
  a tblite release ever changes the basis or its conventions, plotting
  is refused with a message instead of showing a wrong orbital. The
  rebuilt basis matches tblite for every element from H to Rn under all
  three methods, including the sign of every p and d function.
- No change to energies or any other result.

## 0.2.1 — 2026-12-16

- Fixed frequencies of nearly linear molecules losing a bending mode.
- Fixed the result display stopping on spin-polarized runs; the
  orbital table lists alpha then beta orbitals.
- Citation section asks for the paper of the method used along with
  this plugin's DOI.

## 0.2.0 — 2026-12-16

- The results are now shown as a summary panel instead of a text box: the
  energy stands out on top, the other values are laid out in a grid with
  labels, and a Copy button copies the summary as plain text. The panel
  is shared with the AIMNet2 and OrbMol Calculators, so all three read the
  same way. No change to the calculation.
- New modes: geometry optimisation, frequencies, and optimisation plus
  frequencies, using tblite through ASE (LBFGS / BFGS / FIRE). The
  optimisation shows a live step table and convergence graph and can be
  cancelled; the optimised coordinates go back to the editor as one undo
  step. Frequencies come with ZPE and IR intensities, and the new
  Vibrations tab plays the selected mode in the 3D view and draws the
  spectrum. ASE is only needed for these modes; single points and IP / EA
  work as before.

## 0.1.6 — 2026-12-14

- Metadata release: added CITATION.cff so Zenodo records list the
  correct author. No code or behaviour changes.

## 0.1.5 — 2026-12-14

- Metadata release: README now carries the Zenodo concept DOI badge, so the shipped package README does too. No code or behaviour changes.

## 0.1.4 — 2026-12-14

- Metadata release: Zenodo DOI archiving enabled. No code or behaviour changes.

## 0.1.3 — 2026-12-13

- **Wrong results, 0.1.0 to 0.1.2: vertical IP / EA for open-shell systems (`multiplicity > 1`) computed excited higher-spin ion states.** Removing or adding an electron used `multiplicity + 1` unconditionally, so a doublet radical (such as methyl radical or OH) evaluated triplet cation and triplet anion states instead of closed-shell singlet ions, shifting IP and EA by several eV. Closed-shell references (`multiplicity == 1`) continue to use doublet ions (`2`), while open-shell references (`multiplicity > 1`) now use `multiplicity - 1`. Re-run vertical IP / EA calculations for any open-shell species.

## 0.1.2 — 2026-11-30

- **Wrong results, 0.1.0 and 0.1.1: Wiberg bond orders of open-shell systems were scrambled.** tblite's post-processing getter misassembles the spin-polarised bond-order array, and its first slice is a non-symmetric matrix: a methyl radical reported an H–H bond order of 0.996 and lost a C–H bond. The bond orders are now decoded from the raw buffer, which holds the true symmetric matrix for both closed- and open-shell runs. Re-check any open-shell bond orders reported by the earlier versions.
- **Wrong results, 0.1.0 and 0.1.1: dipole and quadrupole moments of charged species depended on where the molecule was drawn.** tblite reports the moments in the frame it is given, so the same ion at a different position gave different numbers. The geometry is now recentred on the centre of mass before the calculation, and the reported moments use that frame. Energies, forces, charges and bond orders were not affected.
- Charge and multiplicity derivation now counts implicit hydrogens. The electron total was previously counted from graph atoms only, so a molecule without explicit hydrogens reconciled to the wrong parity — a methyl radical was derived as a singlet. The dialog's missing-hydrogen guard had kept this path unreachable in the released versions, and explicit-hydrogen molecules were unaffected.
- A manually entered charge/multiplicity combination with impossible parity is now rejected with a warning before the run, instead of tblite erroring for one parity and silently adjusting the spin polarisation for the other.
- IP/EA mode now disables the electric-field and spin-polarisation controls instead of silently ignoring them; the vertical IP/EA protocol defines neither.
- The GBSA solvent list now offers the 14 solvents the model has parameters for; 6 of the 20 previously listed raised an error under GBSA.
- The quadrupole moment is now shown in the results summary, as the README already described.
- All settings widgets are disabled while a calculation is running.

## 0.1.1 — 2026-11-30

- The plugin now declares its license and supported Python version, so the registry entry shows the license instead of NOASSERTION.

## 0.1.0 — 2026-11-30

- First release: single-point GFN-xTB calculations through the tblite library, for the molecule in the editor. The atoms are never moved; geometry optimisation with the same engine lives in the xTB Optimizer plugin.
- Methods GFN2-xTB, GFN1-xTB and IPEA1-xTB, reporting the total energy, forces (maximum and RMS), Mulliken charges, per-atom energies, dipole and quadrupole moments, orbital energies with HOMO/LUMO markers and gap, and Wiberg bond orders.
- Vertical IP and EA with IPEA1-xTB, following the xtb program's `--vipea` protocol: delta-SCC energy differences minus the empirical IPEA shift of 4.8455 eV.
- ALPB and GBSA implicit solvation, with an editable solvent list. CPCM, COSMO and PCM are not offered: they need a ddX-enabled tblite build, which the standard wheels do not ship.
- Charge and spin are read from the molecule (formal charge and radical electrons) or set by hand; a uniform electric field and spin polarisation are available under Advanced.
- Calculations run on a background thread and the dialog stays responsive.
