# Tblite Calculator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158940.svg)](https://doi.org/10.5281/zenodo.25158940)

A MoleditPy plugin for GFN-xTB calculations through the
[tblite](https://github.com/tblite/tblite) library: single points,
geometry optimisation and vibrational frequencies.

![Tblite Calculator dialog](docs/screenshot.png)

## Features

- **Methods:** GFN2-xTB, GFN1-xTB, IPEA1-xTB
- **Properties:** total energy, forces (max / RMS), Mulliken charges,
  per-atom energies, dipole moment, quadrupole moment, orbital energies
  with HOMO / LUMO markers and gap, Wiberg bond orders
- **Vertical IP / EA:** IPEA1-xTB following the xtb program's `--vipea`
  protocol (delta-SCC energy differences minus the empirical IPEA shift
  of 4.8455 eV)
- **Solvation:** ALPB and GBSA implicit solvation with an editable
  solvent list (any solvent name tblite knows can be typed in)
- **Geometry optimisation** (needs ASE): LBFGS, BFGS or FIRE with a
  live table and convergence graph, a Cancel button, and the optimised
  coordinates written back to the editor as one undo step
- **Frequencies** (needs ASE): harmonic frequencies from a numerical
  Hessian, ZPE, and IR intensities from tblite's dipole moment; the
  **Vibrations** tab lists the modes, draws the spectrum and plays the
  selected mode in the 3D view. Optimisation and frequencies can run
  back to back
- **Summary:** the main numbers at a glance, with warnings for an
  unconverged optimisation or imaginary frequencies, and a Copy button
- **Charge / spin:** read from the molecule (RDKit formal charge and
  radical electrons) or set by hand; uniform electric field and spin
  polarisation are available under Advanced
- Calculations run on a background thread; the dialog stays responsive

## Requirements

- MoleditPy >= 5.0.0, < 6.0.0
- `tblite`
- `ase` (optional, for optimisation and frequencies: `pip install ase`)

Install tblite into MoleditPy's environment:

```bash
# Windows / any platform (recommended)
mamba install -c conda-forge tblite-python

# Linux / macOS only (PyPI ships no Windows wheels)
pip install tblite
```

## Notes

- The frequencies come from finite differences of tblite forces
  (0.005 Å steps, 6N single points). For a meaningful spectrum, run
  them at an optimised geometry; the summary warns when the structure
  is not a stationary point.
- IR intensities use the double-harmonic approximation with tblite's
  dipole moment. For ions the dipole is taken about the centre of mass.

- CPCM / COSMO / PCM solvation is not offered: those models need a
  ddX-enabled tblite build, which the standard wheels do not ship
  (the interactions raise "not supported in this calculator").
- Periodic boundary conditions are not exposed: MoleditPy molecules do
  not carry cell information for the plugin to hand to tblite.

## License

LGPL-3.0-or-later

## Citation

If you use tblite results, please cite the paper of the method you used
(GFN2-xTB: Bannwarth, Ehlert and Grimme, *J. Chem. Theory Comput.* 2019,
doi:10.1021/acs.jctc.8b01176; GFN1-xTB: Grimme, Bannwarth and Shushkov,
*J. Chem. Theory Comput.* 2017, doi:10.1021/acs.jctc.7b00118; IPEA1-xTB:
Ásgeirsson, Bauer and Grimme, *Chem. Sci.* 2017, doi:10.1039/C7SC00601B)
along with this plugin: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158940.svg)](https://doi.org/10.5281/zenodo.25158940)
