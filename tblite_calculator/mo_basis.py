"""Molecular orbitals of a tblite run, in the shared mo_engine's terms.

tblite returns orbital coefficients and the AO overlap matrix, but not
the basis set behind them. This module rebuilds it -- the same STO-nG
contracted Gaussians tblite builds in ``xtb/{gfn2,gfn1,ipea1}.f90`` from
the tables in :mod:`.xtb_basis_data` -- as shell dicts for
:class:`mo_engine.BasisSetEngine`, and maps tblite's AO order onto the
engine's canonical one.

The rebuilt basis is only trusted after it reproduces tblite's own
overlap matrix (:func:`verify_against_overlap`). A mismatch -- a tblite
release with a different basis or AO convention -- blocks orbital
plotting rather than drawing a silently wrong orbital.

Qt-free and RDKit-free; needs only numpy.

Conventions (tblite 0.8.0, ``integral/trafo.f90``)
--------------------------------------------------
tblite orders each shell's spherical functions m = -l..l, so p is
(py, pz, px) and d is (dxy, dyz, dz2, dxz, dx2-y2), with the same signs
and normalisation as the engine's real solid harmonics. The engine wants
m = 0, +1, -1, +2, -2 (p: px, py, pz); only the order differs.
"""

from __future__ import annotations

import math

import numpy as np

from . import xtb_basis_data

BOHR_PER_ANGSTROM = 1.8897261254578281

#: tblite method name -> key of xtb_basis_data.SHELLS
METHOD_KEYS = {"GFN2-xTB": "gfn2", "GFN1-xTB": "gfn1", "IPEA1-xTB": "ipea1"}

#: canonical[k] = tblite[PERMUTATION[l][k]] within one shell
PERMUTATION = {
    0: [0],
    1: [2, 0, 1],  # (y, z, x) -> (x, y, z)
    2: [2, 3, 1, 4, 0],  # (-2, -1, 0, 1, 2) -> (0, +1, -1, +2, -2)
}

#: Largest |S_rebuilt - S_tblite| accepted by verify_against_overlap.
OVERLAP_TOLERANCE = 1e-6


class BasisMismatchError(RuntimeError):
    """The rebuilt basis does not reproduce tblite's overlap matrix."""


def _double_factorial(n: int) -> float:
    return float(math.prod(range(n, 0, -2))) if n > 0 else 1.0


def _tblite_norm(alpha: np.ndarray, l: int) -> np.ndarray:
    """Primitive normalisation folded into tblite's contraction coefficients."""
    return (
        (2.0 / math.pi * alpha) ** 0.75
        * np.sqrt(4.0 * alpha) ** l
        / math.sqrt(_double_factorial(2 * l - 1))
    )


def slater_to_gauss(ng: int, n: int, l: int, zeta: float, gfn1_expansion: bool):
    """STO-nG expansion as tblite's ``slater_to_gauss_array`` (norm=.true.).

    Returns (alpha, coeff) with coeff including tblite's primitive norm.
    """
    sto = xtb_basis_data.STO
    if l > 4 or (n > 5 or n <= l) and not (n == 6 and ng == 6):
        raise ValueError(f"No STO-{ng}G expansion for n={n}, l={l}")
    ityp = {0: n, 1: 4 + n, 2: 7 + n, 3: 9 + n, 4: 10 + n}[l] - 1
    if ng == 1:
        alpha, coeff = [sto["alpha1"][ityp]], [1.0]
    elif 2 <= ng <= 5:
        alpha, coeff = sto[f"alpha{ng}"][ityp], sto[f"coeff{ng}"][ityp]
    elif ng == 6:
        if n == 6:
            if l > 1:
                raise ValueError(f"No STO-6G expansion for n=6, l={l}")
            key = "6s" if l == 0 else "6p"
            alpha, coeff = sto[f"alpha{key}"], sto[f"coeff{key}"]
        elif gfn1_expansion and n in (4, 5) and l <= 1:
            alpha = sto["alpha6sp"][n]
            coeff = sto["coeff6sp_s" if l == 0 else "coeff6sp_p"][n]
        else:
            alpha, coeff = sto["alpha6"][ityp], sto["coeff6"][ityp]
    else:
        raise ValueError(f"No STO-{ng}G expansion")
    alpha = np.asarray(alpha, dtype=float) * zeta**2
    coeff = np.asarray(coeff, dtype=float) * _tblite_norm(alpha, l)
    return alpha, coeff


def _orthogonalize(ref, target):
    """tblite's ``basis/ortho.f90``: Gram-Schmidt ``target`` against ``ref``.

    Reproduced as written, including its s-type overlap formula; GFN1 and
    IPEA1 only ever orthogonalise s shells, where that formula is exact.
    """
    a_i, c_i = ref
    a_j, c_j = target

    def ss(a1, c1, a2, c2):
        eab = a1[:, None] + a2[None, :]
        return float(c1 @ ((math.pi / eab) ** 1.5) @ c2)

    overlap = ss(a_i, c_i, a_j, c_j)
    alpha = np.concatenate([a_j, a_i])
    coeff = np.concatenate([c_j, -overlap * c_i])
    return alpha, coeff / math.sqrt(ss(alpha, coeff, alpha, coeff))


def element_shells(method: str, z: int):
    """(l, alpha, tblite_coeff) per shell of element ``z``, in tblite order."""
    key = METHOD_KEYS[method]
    table = xtb_basis_data.SHELLS[key].get(int(z))
    if table is None:
        raise ValueError(f"{method} has no basis for element Z={z}")
    gfn1_expansion = key in ("gfn1", "ipea1")
    shells = []
    first_of_l: dict[int, int] = {}
    for l, n, ng, zeta in table:
        alpha, coeff = slater_to_gauss(ng, n, l, zeta, gfn1_expansion)
        shells.append([l, alpha, coeff])
    if gfn1_expansion:
        # As gfn1/ipea1 add_basis: a later shell of an angular momentum
        # already present is orthogonalised to the first one.
        for ish, (l, _, _) in enumerate(shells):
            if l in first_of_l:
                ref = shells[first_of_l[l]]
                shells[ish][1], shells[ish][2] = _orthogonalize(
                    (ref[1], ref[2]), (shells[ish][1], shells[ish][2])
                )
            else:
                first_of_l[l] = ish
    return [tuple(s) for s in shells]


def build_shells(method: str, numbers, positions_angstrom):
    """Engine shell dicts and the tblite -> canonical AO permutation.

    Returns ``(shells, perm)`` where ``canonical = tblite[perm]`` for any
    AO-indexed vector (or the AO axis of a coefficient matrix).
    """
    coords = np.asarray(positions_angstrom, dtype=float) * BOHR_PER_ANGSTROM
    shells, perm = [], []
    offset = 0
    cache: dict[int, list] = {}
    for iat, (z, center) in enumerate(zip(numbers, coords)):
        z = int(z)
        if z not in cache:
            cache[z] = element_shells(method, z)
        for l, alpha, coeff in cache[z]:
            shells.append({
                "type": l,
                "atom": iat,
                "center": center.copy(),
                "exps": alpha.copy(),
                # The engine folds in its own primitive normalisation, so it
                # takes coefficients over normalised primitives: divide
                # tblite's folded-in norm back out.
                "coeffs": coeff / _tblite_norm(alpha, l),
            })
            perm.extend(offset + k for k in PERMUTATION[l])
            offset += 2 * l + 1
    return shells, np.asarray(perm, dtype=int)


# --- analytic overlap, for the check against tblite ---------------------

def _overlap_1d(a: int, b: int, A: float, B: float, alpha, beta):
    """∫ (x-A)^a (x-B)^b exp(-alpha (x-A)^2 - beta (x-B)^2) dx, all pairs."""
    p = alpha[:, None] + beta[None, :]
    P = (alpha[:, None] * A + beta[None, :] * B) / p
    pre = np.exp(-alpha[:, None] * beta[None, :] / p * (A - B) ** 2)
    total = np.zeros_like(p)
    for i in range(a + 1):
        for j in range(b + 1):
            k = i + j
            if k % 2:
                continue
            moment = _double_factorial(k - 1) / (2.0 * p) ** (k // 2) * np.sqrt(math.pi / p)
            total += (math.comb(a, i) * math.comb(b, j)
                      * (P - A) ** (a - i) * (P - B) ** (b - j) * moment)
    return pre * total


def _ao_functions(engine_shells, shell_indices):
    """[(shell, component list)] per AO of the given (annotated) shells."""
    out = []
    for ish in shell_indices:
        sh = engine_shells[ish]
        for comps in sh["basis_data"]:
            out.append((sh, comps))
    return out


def overlap_matrix(engine_shells, shell_indices) -> np.ndarray:
    """Overlap of the AOs of ``shell_indices`` (shells annotated by the engine)."""
    aos = _ao_functions(engine_shells, shell_indices)
    n = len(aos)
    S = np.zeros((n, n))
    for i in range(n):
        sh_i, comps_i = aos[i]
        for j in range(i, n):
            sh_j, comps_j = aos[j]
            val = 0.0
            for ci in comps_i:
                for cj in comps_j:
                    sx = _overlap_1d(ci["l"], cj["l"], sh_i["center"][0], sh_j["center"][0],
                                     sh_i["exps"], sh_j["exps"])
                    sy = _overlap_1d(ci["m"], cj["m"], sh_i["center"][1], sh_j["center"][1],
                                     sh_i["exps"], sh_j["exps"])
                    sz = _overlap_1d(ci["n"], cj["n"], sh_i["center"][2], sh_j["center"][2],
                                     sh_i["exps"], sh_j["exps"])
                    val += float(ci["coeffs"] @ (sx * sy * sz) @ cj["coeffs"])
            S[i, j] = S[j, i] = val
    return S


def verify_against_overlap(engine, numbers, perm, tblite_overlap) -> float:
    """Compare the rebuilt basis with tblite's overlap matrix.

    Checks every AO pair among one representative atom per element (the
    first of each) and each one's nearest neighbour, which covers every
    element's basis, the AO order and the component signs; the full
    matrix would cost O(N^2) for little extra coverage.
    Returns the largest deviation; raises :class:`BasisMismatchError`
    above :data:`OVERLAP_TOLERANCE` or on a dimension mismatch.
    """
    S_tb = np.asarray(tblite_overlap, dtype=float)
    if S_tb.shape != (engine.n_basis, engine.n_basis):
        raise BasisMismatchError(
            f"tblite has {S_tb.shape[0]} atomic orbitals; the rebuilt basis "
            f"has {engine.n_basis}."
        )
    S_tb = S_tb[np.ix_(perm, perm)]

    seen: dict[int, int] = {}
    for idx, z in enumerate(numbers):
        seen.setdefault(int(z), idx)
    reps = set(seen.values())
    # Within one atom the functions are orthogonal, so a flipped component
    # sign would pass unnoticed there. Add each representative's nearest
    # neighbour: their cross block changes sign with any component that
    # overlaps the neighbour, which catches a sign or order convention
    # change in a new tblite release (tests/test_mo_real.py checks every
    # component's sign on off-axis probe geometries).
    centers = {}
    for sh in engine.shells:
        centers.setdefault(sh["atom"], sh["center"])
    for rep in list(reps):
        others = [a for a in centers if a != rep]
        if others:
            reps.add(min(others, key=lambda a: float(
                np.sum((centers[a] - centers[rep]) ** 2))))
    shell_indices = [i for i, sh in enumerate(engine.shells) if sh["atom"] in reps]
    ao_indices = []
    for ish in shell_indices:
        start = engine.shells[ish]["start_idx"]
        ao_indices.extend(range(start, start + len(engine.shells[ish]["basis_data"])))
    S_mine = overlap_matrix(engine.shells, shell_indices)
    deviation = float(np.abs(S_mine - S_tb[np.ix_(ao_indices, ao_indices)]).max())
    if not deviation <= OVERLAP_TOLERANCE:
        raise BasisMismatchError(
            f"The rebuilt basis differs from tblite's overlap matrix by "
            f"{deviation:.2e} (tolerance {OVERLAP_TOLERANCE:.0e})."
        )
    return deviation
