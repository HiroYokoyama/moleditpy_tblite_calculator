# Tblite Calculator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158940.svg)](https://doi.org/10.5281/zenodo.25158940)

A MoleditPy plugin for single-point GFN-xTB calculations through the
[tblite](https://github.com/tblite/tblite) library.

Geometry optimisation with the same engine lives in the separate
**xTB Optimizer** plugin; this plugin never moves the atoms. It covers
the rest of what tblite exposes for a single geometry.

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
- **Charge / spin:** read from the molecule (RDKit formal charge and
  radical electrons) or set by hand; uniform electric field and spin
  polarisation are available under Advanced
- Calculations run on a background thread; the dialog stays responsive

## Requirements

- MoleditPy >= 5.0.0, < 6.0.0
- `tblite`

Install tblite into MoleditPy's environment:

```bash
# Windows / any platform (recommended)
mamba install -c conda-forge tblite-python

# Linux / macOS only (PyPI ships no Windows wheels)
pip install tblite
```

## Notes

- CPCM / COSMO / PCM solvation is not offered: those models need a
  ddX-enabled tblite build, which the standard wheels do not ship
  (the interactions raise "not supported in this calculator").
- Periodic boundary conditions are not exposed: MoleditPy molecules do
  not carry cell information for the plugin to hand to tblite.

## License

LGPL-3.0-or-later
