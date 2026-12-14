"""DEM conditioning with a `valid` mask: water that reaches a cell outside the
domain leaves it, so a valid cell that shares a face with an invalid cell is an
outlet like a cell on an open edge, and every valid cell gets a finite level."""
import _paths  # noqa: E402,F401
import numpy as np
import pytest

from torchvic.flood import dem as D


def island():
    """9 x 9 DEM; a ring of invalid cells (rows and columns 2..6, border only)
    encloses a 3 x 3 island of valid cells. The island's rim is at 3 m except
    one cell at 2 m, its centre is a pit at 0 m. The rest is 5 m."""
    z = np.full((9, 9), 5.0)
    valid = np.ones((9, 9), bool)
    valid[2:7, 2:7] = False
    valid[3:6, 3:6] = True
    z[3:6, 3:6] = 3.0
    z[3, 4] = 2.0
    z[4, 4] = 0.0
    z[~valid] = np.nan                      # no data outside the domain
    return z, valid


def test_island_cut_off_by_invalid_cells_is_filled_to_its_lowest_rim():
    z, valid = island()
    f = D.fill_depressions(z, valid=valid)
    assert np.isfinite(f[valid]).all()
    assert np.isnan(f[~valid]).all()
    assert f[4, 4] == 2.0                   # spills over the 2 m rim cell
    rim = valid.copy()
    rim[4, 4] = False
    assert np.array_equal(f[rim], z[rim])   # nothing else changes


def test_condition_fill_and_breach_act_on_the_island_pit():
    z, valid = island()
    out, info = D.condition(z, 'fill', 1.0, 'NESW', valid=valid)
    assert np.isfinite(out[valid]).all()
    assert out[4, 4] == 2.0
    assert info['depressions'] == 1 and info['changed'] == 1
    assert info['max_change'] == 2.0
    out, info = D.condition(z, 'breach', 1.0, 'NESW', valid=valid)
    assert info['depressions'] == 1 and info['max_change'] == 2.0
    assert out[3, 4] == 0.0 and out[4, 4] == 0.0
    # the carved DEM drains: filling it changes nothing
    assert np.array_equal(D.fill_depressions(out, valid=valid)[valid],
                          out[valid])
    b = D.breach_depressions(z, valid=valid)
    assert b[3, 4] == 0.0


def test_invalid_open_edge_does_not_leave_the_flood_without_an_outlet():
    z = np.full((9, 9), 1.0) + 0.1 * np.arange(9)[None, :]   # falls westward
    z[4, 4] = z[4, 3] - 3.0                 # a pit
    valid = np.ones((9, 9), bool)
    valid[:, 0] = False                     # the whole west edge is outside
    f = D.fill_depressions(z, edges='W', valid=valid)
    assert np.isfinite(f[valid]).all()
    assert f[4, 4] == pytest.approx(z[4, 3])     # spills toward the west
    # an edge that is open and valid still seeds the flood as before
    g = D.fill_depressions(z, edges='WE', valid=valid)
    assert np.isfinite(g[valid]).all()


def test_only_face_neighbours_of_invalid_cells_are_outlets():
    # the solver has no diagonal flux: a cell that touches an invalid cell
    # only at a corner does not drain into it
    z = np.full((5, 5), 5.0)
    z[1, 1] = 0.0
    valid = np.ones((5, 5), bool)
    valid[2, 2] = False
    z[2, 2] = np.nan
    f = D.fill_depressions(z, edges='', valid=valid)
    assert f[1, 1] == 5.0
    assert np.isfinite(f[valid]).all()


def test_all_valid_mask_equals_no_mask_and_no_outlet_still_raises():
    rng = np.random.default_rng(3)
    z = rng.uniform(0, 5, (12, 15))
    ones = np.ones(z.shape, bool)
    assert np.array_equal(D.fill_depressions(z, valid=ones),
                          D.fill_depressions(z))
    assert np.array_equal(D.breach_depressions(z, valid=ones),
                          D.breach_depressions(z))
    with pytest.raises(ValueError, match='no outlet cell'):
        D.fill_depressions(z, edges='', valid=ones)
    with pytest.raises(ValueError, match='shape'):
        D.fill_depressions(z, valid=ones[:-1])


def test_mask_inside_connected_terrain_lowers_levels_next_to_the_invalid_cell():
    # 9 x 9 DEM, one invalid cell inside valid terrain that is connected to the
    # open edges; a 1 m ring around it inside a 3 m rim, the rest 5 m. Without
    # the mask the 5 x 5 block is a depression filled to 5 m (24 cells). With
    # it the ring drains into the invalid cell and stays at 1 m.
    z = np.full((9, 9), 5.0)
    z[2:7, 2:7] = 3.0
    z[3:6, 3:6] = 1.0
    valid = np.ones((9, 9), bool)
    valid[4, 4] = False
    z[4, 4] = np.nan
    f = D.fill_depressions(z, valid=valid)
    assert np.isfinite(f[valid]).all() and np.isnan(f[4, 4])
    assert np.array_equal(f[valid], z[valid])       # nothing is raised
    out, info = D.condition(z, 'fill', 1.0, valid=valid)
    assert info == dict(depressions=0, changed=0, max_change=0.0)
    assert np.array_equal(out[valid], z[valid])
    # the same terrain without the invalid cell is filled to the 5 m rest
    z0 = z.copy()
    z0[4, 4] = 1.0
    g = D.fill_depressions(z0)
    assert (g[2:7, 2:7] == 5.0).all()
    _, info0 = D.condition(z0, 'fill', 1.0)
    assert info0['depressions'] == 1 and info0['changed'] == 25
    assert info0['max_change'] == 4.0


def test_condition_without_mask_does_not_treat_nan_as_unchanged():
    # valid=None keeps the original arithmetic: a NaN in the DEM stays NaN in
    # the reported largest change (only a mask marks cells as no data)
    z = np.full((9, 9), 5.0)
    z[2:7, 2:7] = 3.0
    z[3:6, 3:6] = 1.0
    z[4, 4] = np.nan
    _, info = D.condition(z, 'fill', 1.0)
    assert info['depressions'] == 1 and info['changed'] == 24
    assert np.isnan(info['max_change'])
