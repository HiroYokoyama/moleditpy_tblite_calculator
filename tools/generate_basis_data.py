"""Generate tblite_calculator/xtb_basis_data.py from the tblite sources.

tblite's Python API returns orbital coefficients but not the basis set
they refer to, so the plugin rebuilds the GFN1 / GFN2 / IPEA1 basis from
the same parameter tables tblite compiles in. This script copies those
tables out of the Fortran sources of one tblite release instead of
retyping them:

- src/tblite/basis/slater.f90: STO-nG expansion exponents/coefficients
  (Stewart 1970; Pietro et al. 1980/1981 for the shared-exponent 4sp/5sp)
- src/tblite/xtb/{gfn2,gfn1,ipea1}.f90: shells per element, angular
  momenta, principal quantum numbers, primitive counts, Slater exponents

Usage (needs ``gh`` for the download, or ``--src`` with a checkout):

    python tools/generate_basis_data.py --tag v0.8.0
    python tools/generate_basis_data.py --src path/to/tblite

The generated module is checked against tblite's own overlap matrix by
tests/test_mo_real.py (runs in CI, where tblite is installed).
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
from pathlib import Path

FILES = {
    "slater": "src/tblite/basis/slater.f90",
    "gfn2": "src/tblite/xtb/gfn2.f90",
    "gfn1": "src/tblite/xtb/gfn1.f90",
    "ipea1": "src/tblite/xtb/ipea1.f90",
}
OUT = Path(__file__).resolve().parents[1] / "tblite_calculator" / "xtb_basis_data.py"


def fetch(tag: str, path: str) -> str:
    raw = subprocess.run(
        ["gh", "api", f"repos/tblite/tblite/contents/{path}?ref={tag}", "--jq", ".content"],
        check=True, capture_output=True, text=True,
    ).stdout
    return base64.b64decode(raw).decode("utf-8")


def parameter(src: str, name: str) -> list[float]:
    """Values of ``<type>, parameter :: name(...) = [reshape(]...`` in file order.

    Fortran stores arrays column-major, so file order is the memory order:
    element (i, j) of an (n, m) array is at index i + n*j (0-based).
    """
    match = re.search(rf"parameter\s*::\s*{name}\s*\(", src)
    if not match:
        raise KeyError(name)
    start = src.index("[", match.end())
    end = src.index("]", start)
    body = src[start + 1:end]
    body = re.sub(r"!.*", "", body)  # comments
    body = body.replace("&", " ")
    values = []
    for token in body.split(","):
        token = token.strip()
        if not token:
            continue
        token = re.sub(r"_wp$", "", token)
        values.append(float(token.replace("d", "e").replace("D", "e")))
    return values


def columns(values: list[float], nrow: int) -> list[list[float]]:
    return [values[i:i + nrow] for i in range(0, len(values), nrow)]


def method_tables(src: str) -> dict:
    max_elem = 86
    max_shell = int(re.search(r"max_shell\s*=\s*(\d+)", src).group(1))
    nshell = [int(v) for v in parameter(src, "nshell")]
    ang = columns([int(v) for v in parameter(src, "ang_shell")], max_shell)
    pqn = columns([int(v) for v in parameter(src, "principal_quantum_number")], max_shell)
    nprim = columns([int(v) for v in parameter(src, "number_of_primitives")], max_shell)
    zeta = columns(parameter(src, "slater_exponent"), max_shell)
    for table in (nshell, ang, pqn, nprim, zeta):
        if len(table) != max_elem:
            raise ValueError(f"expected {max_elem} elements, got {len(table)}")
    # One (l, n, nprim, zeta) tuple per shell, in tblite's shell order.
    return {
        z + 1: [(ang[z][s], pqn[z][s], nprim[z][s], zeta[z][s]) for s in range(nshell[z])]
        for z in range(max_elem)
    }


def sto_tables(src: str) -> dict:
    nf = 15
    tables = {"alpha1": parameter(src, "pAlpha1")}
    for ng in range(2, 7):
        tables[f"alpha{ng}"] = columns(parameter(src, f"pAlpha{ng}"), ng)
        tables[f"coeff{ng}"] = columns(parameter(src, f"pCoeff{ng}"), ng)
        if len(tables[f"alpha{ng}"]) != nf or len(tables[f"coeff{ng}"]) != nf:
            raise ValueError(f"STO-{ng}G table has the wrong size")
    for name in ("pAlpha6s", "pCoeff6s", "pAlpha6p", "pCoeff6p"):
        tables[name[1:].lower()] = parameter(src, name)
    # (6, 4:5): column 0 is n = 4, column 1 is n = 5.
    for name in ("pAlpha6sp", "pCoeff6sp_s", "pCoeff6sp_p"):
        cols = columns(parameter(src, name), 6)
        tables[name[1:].lower()] = {4: cols[0], 5: cols[1]}
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default="v0.8.0", help="tblite release tag to read")
    parser.add_argument("--src", type=Path, help="local tblite checkout instead of GitHub")
    args = parser.parse_args()

    if args.src:
        sources = {k: (args.src / p).read_text(encoding="utf-8") for k, p in FILES.items()}
        origin = str(args.src)
    else:
        sources = {k: fetch(args.tag, p) for k, p in FILES.items()}
        origin = f"tblite {args.tag}"

    data = {
        "STO": sto_tables(sources["slater"]),
        "SHELLS": {m: method_tables(sources[m]) for m in ("gfn2", "gfn1", "ipea1")},
    }
    lines = [
        '"""GFN-xTB basis-set parameters, generated from the tblite sources.',
        "",
        f"Source: {origin} (src/tblite/basis/slater.f90, src/tblite/xtb/*.f90),",
        "Copyright the tblite developers, LGPL-3.0-or-later. Do not edit by hand:",
        "regenerate with tools/generate_basis_data.py.",
        "",
        "STO: STO-nG expansions of Slater functions (Stewart, J. Chem. Phys. 52,",
        "431 (1970); shared-exponent 4sp/5sp: Pietro et al., Inorg. Chem. 19, 2225",
        "(1980) and 20, 3650 (1981)). alphaN / coeffN are indexed by the tblite",
        "type index (0-based) and hold N values each.",
        "",
        "SHELLS[method][Z]: (l, n, n_primitives, slater_exponent) per shell, in",
        "tblite's shell (and therefore AO) order.",
        '"""',
        "",
        f"TBLITE_SOURCE = {json.dumps(origin)}",
        "",
        f"STO = {data['STO']!r}",
        "",
        "SHELLS = {",
    ]
    for method, table in data["SHELLS"].items():
        lines.append(f"    {method!r}: {{")
        for z, shells in table.items():
            lines.append(f"        {z}: {shells!r},")
        lines.append("    },")
    lines.append("}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
