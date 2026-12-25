"""Rebuilt GFN basis and its overlap check, without tblite.

The comparison with tblite itself is in test_mo_real.py; these tests pin
the pieces it relies on: the generated tables, the STO-nG expansion,
the analytic overlap, and that the check really rejects a wrong sign or
order instead of letting a wrong orbital through.
"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")  # mo_engine's CalcWorker is a QThread

from tblite_calculator import mo_basis, xtb_basis_data  # noqa: E402
from tblite_calculator.mo_engine import BasisSetEngine  # noqa: E402
from tblite_calculator.orbitals import orbital_rows  # noqa: E402

WATER = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.02, -0.03], [-0.25, 0.93, 0.05]])


def test_tables_cover_every_element_of_every_method():
    for method in ("gfn2", "gfn1", "ipea1"):
        table = xtb_basis_data.SHELLS[method]
        assert sorted(table) == list(range(1, 87))
        for z, shells in table.items():
            for l, n, ng, zeta in shells:
                assert 0 <= l <= 2 and l < n <= 6 and 1 <= ng <= 6 and zeta > 0, (method, z)


def test_sto3g_hydrogen_matches_the_textbook_expansion():
    """Stewart's STO-3G 1s with zeta = 1.24 is the standard H STO-3G basis."""
    alpha, coeff = mo_basis.slater_to_gauss(3, 1, 0, 1.24, False)
    assert alpha == pytest.approx([3.42525091, 0.62391373, 0.16885540], rel=1e-6)
    raw = coeff / mo_basis._tblite_norm(alpha, 0)
    assert raw == pytest.approx([0.15432897, 0.53532814, 0.44463454], rel=1e-6)


def _engine(method, numbers, positions):
    shells, perm = mo_basis.build_shells(method, numbers, positions)
    return BasisSetEngine(shells), perm


def _overlap(engine):
    return mo_basis.overlap_matrix(engine.shells, range(len(engine.shells)))


def test_overlap_matches_closed_form_for_s_functions():
    """Two normalised s Gaussians: S = (2 sqrt(ab)/(a+b))^1.5 exp(-ab/(a+b) R^2)."""
    a, b, r = 0.8, 0.3, 1.7
    shells = [
        {"type": 0, "atom": i, "center": np.array([x, 0.0, 0.0]),
         "exps": np.array([e]), "coeffs": np.array([1.0])}
        for i, (x, e) in enumerate(((0.0, a), (r, b)))
    ]
    engine = BasisSetEngine(shells)
    expected = (2 * math.sqrt(a * b) / (a + b)) ** 1.5 * math.exp(-a * b / (a + b) * r * r)
    assert _overlap(engine)[0, 1] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("method", ["GFN2-xTB", "GFN1-xTB", "IPEA1-xTB"])
def test_atomic_functions_are_orthonormal_within_an_atom(method):
    """Different m of one shell are orthogonal; orthogonalised shells too."""
    engine, _ = _engine(method, [26], [[0.0, 0.0, 0.0]])
    S = _overlap(engine)
    off = S - np.diag(np.diag(S))
    assert np.abs(off).max() < 1e-12
    assert np.diag(S) == pytest.approx(1.0, abs=2e-3)


def test_gfn1_hydrogen_2s_is_orthogonalised_to_1s():
    engine, _ = _engine("GFN1-xTB", [1], [[0.0, 0.0, 0.0]])
    S = _overlap(engine)
    assert S.shape == (2, 2)
    # tblite's Gram-Schmidt assumes a unit-norm 1s; the STO-4G fit is
    # normalised to about 1e-9, which is what is left here.
    assert S[0, 1] == pytest.approx(0.0, abs=1e-8)
    assert S[1, 1] == pytest.approx(1.0, abs=1e-12)


def test_permutation_reorders_p_and_d_into_engine_order():
    _, perm = _engine("GFN2-xTB", [22], [[0.0, 0.0, 0.0]])  # Ti: 3d, 4s, 4p
    assert perm.tolist() == [2, 3, 1, 4, 0, 5, 8, 6, 7]


def _as_tblite(S, perm):
    """The overlap matrix in tblite's AO order (undo the permutation)."""
    out = np.empty_like(S)
    out[np.ix_(perm, perm)] = S
    return out


@pytest.mark.parametrize("numbers, positions", [
    WATER,
    # one element only: the cross-atom block is the only place a sign shows
    ([7, 7], [[0.0, 0.0, 0.0], [0.6, 0.5, 0.4]]),
    ([22, 17], [[0.0, 0.0, 0.0], [1.3, 1.1, 0.9]]),
])
def test_check_accepts_the_true_overlap_and_rejects_flipped_signs(numbers, positions):
    engine, perm = _engine("GFN2-xTB", numbers, positions)
    S_tblite = _as_tblite(_overlap(engine), perm)
    assert mo_basis.verify_against_overlap(engine, numbers, perm, S_tblite) < 1e-12

    # Flip the sign of each p / d component in turn, as a release with
    # another sign convention would: every flip must be caught.
    for ao in range(engine.n_basis):
        shell = next(sh for sh in engine.shells
                     if sh["start_idx"] <= ao < sh["start_idx"] + len(sh["basis_data"]))
        if shell["type"] == 0:
            continue
        flipped = S_tblite.copy()
        t = perm[ao]
        flipped[t, :] *= -1
        flipped[:, t] *= -1
        with pytest.raises(mo_basis.BasisMismatchError):
            mo_basis.verify_against_overlap(engine, numbers, perm, flipped)


def test_check_rejects_a_different_component_order():
    numbers, positions = WATER
    engine, perm = _engine("GFN2-xTB", numbers, positions)
    S_tblite = _as_tblite(_overlap(engine), perm)
    swapped = list(perm)
    swapped[2], swapped[3] = swapped[3], swapped[2]  # O: px <-> py
    with pytest.raises(mo_basis.BasisMismatchError):
        mo_basis.verify_against_overlap(engine, numbers, np.array(swapped), S_tblite)


def test_check_rejects_a_dimension_mismatch():
    numbers, positions = WATER
    engine, perm = _engine("GFN2-xTB", numbers, positions)
    with pytest.raises(mo_basis.BasisMismatchError):
        mo_basis.verify_against_overlap(engine, numbers, perm, np.eye(engine.n_basis + 1))


def test_unknown_element_is_refused():
    with pytest.raises(ValueError):
        mo_basis.build_shells("GFN2-xTB", [87], [[0.0, 0.0, 0.0]])


def test_orbital_rows_map_table_rows_to_spin_channel_and_index():
    result = {
        "orbital_energies_ev": [-10.0, -5.0, 1.0, -9.0, 0.5, 2.0],
        "orbital_occupations": [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        "orbital_spins": ["alpha"] * 3 + ["beta"] * 3,
    }
    rows = orbital_rows(result)
    assert [r[0] for r in rows] == ["1 α", "2 α", "3 α", "1 β", "2 β", "3 β"]
    assert [r[3] for r in rows] == ["", "HOMO α", "LUMO α", "HOMO β", "LUMO β", ""]
    assert [r[4] for r in rows] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

    closed = orbital_rows({"orbital_energies_ev": [-1.0, 1.0],
                           "orbital_occupations": [2.0, 0.0]})
    assert [(r[0], r[3], r[4]) for r in closed] == [("1", "HOMO", (0, 0)), ("2", "LUMO", (0, 1))]


def test_cube_values_with_three_digit_exponents_stay_apart(tmp_path):
    """Regression: a negative value below 1e-99 filled its whole column."""
    from tblite_calculator.mo_engine import CubeWriter

    values = [0.5, -1.67619e-132, -3.37552e-128, 2.0e-100, -9.9e-99, -0.25, -1e-300]
    path = tmp_path / "mo.cube"
    CubeWriter.write(str(path), [], np.empty((0, 3)), np.zeros(3), np.eye(3),
                     np.array(values).reshape(1, 1, 7))
    read = [float(v) for line in path.read_text(encoding="utf-8").splitlines()[6:]
            for v in line.split()]
    assert read == [0.5, 0.0, 0.0, 0.0, -9.9e-99, -0.25, 0.0]
