"""Network routing to nested gauges: GPU == CPU == a loop over pairs."""
import os
import re
import sys

import numpy as np
import pytest
import torch

import _paths
from torchvic.model import river_network as rn

DT = torch.float64
STEP = 86400.0


def make_net(ny=14, nx=17, seed=3):
    g = np.random.default_rng(seed)
    elev = g.random((ny, nx)) * 100 + np.linspace(0, 400, nx)[None, :]
    mask = np.ones((ny, nx), bool)
    mask[0, :4] = False
    mask[-1, -3:] = False
    lat = 20 + np.arange(ny) * 0.0625
    lon = 70 + np.arange(nx) * 0.0625
    net, cells = rn.derive_d8_from_elevation(elev, mask, lat, lon)
    return net, cells


def setup(device, nt=40):
    net, cells = make_net()
    gauges = np.array([int(net.order[-1]), int(net.order[-40]),
                       int(net.order[len(net.order) // 2])])
    gauges = np.unique(gauges)
    pairs = rn.build_pairs(net, gauges)
    gen = torch.Generator(device='cpu').manual_seed(0)
    with torch.device('cpu'):
        runoff = (torch.rand(nt, net.n, generator=gen, dtype=DT) * 5).to(device)
        area = (torch.rand(net.n, generator=gen, dtype=DT) * 1e7
                + 2e7).to(device)
    cell_uh = torch.tensor([0.3, 0.5, 0.2], dtype=DT, device=device)
    with torch.device(device):
        uh = rn.pair_unit_hydrographs(
            torch.as_tensor(pairs.distance, device=device), 1.5, 800.0,
            cell_uh, STEP)
    return net, pairs, runoff, area, uh


def test_network_is_a_forest_and_gauge_pairs_nest():
    net, _ = make_net()
    assert len(net.order) == net.n
    gauges = np.array([int(net.order[-1]), int(net.order[-30])])
    p = rn.build_pairs(net, np.unique(gauges))
    # a gauge's own cell is a pair at distance 0
    for k, gc in enumerate(np.unique(gauges)):
        m = (p.gauge == k) & (p.cell == gc)
        assert m.sum() == 1 and p.distance[m][0] == 0.0


def test_unit_hydrographs_sum_to_one():
    _, _, _, _, uh = setup('cpu')
    assert torch.allclose(uh.sum(0), torch.ones(uh.shape[1], dtype=DT, device=uh.device),
                          atol=1e-12)


def test_matches_loop_over_pairs():
    net, pairs, runoff, area, uh = setup('cpu')
    with torch.device('cpu'):
        q = rn.route_network(runoff, pairs, uh, area, STEP, chunk=7)
    ref = rn.route_network_reference(runoff, pairs, uh, area, STEP)
    err = np.abs(q.numpy() - ref).max() / np.abs(ref).max()
    assert err < 1e-12, err


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no GPU')
def test_gpu_equals_cpu():
    net, pairs, runoff, area, uh = setup('cpu')
    with torch.device('cpu'):
        qc = rn.route_network(runoff, pairs, uh, area, STEP, chunk=11)
    _, _, r2, a2, u2 = setup('cuda')
    qg = rn.route_network(r2, pairs, u2, a2, STEP, chunk=11).cpu()
    err = (qc - qg).abs().max() / qc.abs().max()
    assert float(err) < 1e-12, float(err)


def test_mass_is_conserved_for_a_pulse():
    net, pairs, runoff, area, uh = setup('cpu', nt=400)
    runoff[:] = 0
    runoff[0] = 3.0
    with torch.device('cpu'):
        q = rn.route_network(runoff, pairs, uh, area, STEP)
    got = (q * STEP).sum(0).numpy()
    want = np.zeros(pairs.n_gauge)
    for c, g in zip(pairs.cell, pairs.gauge):
        want[g] += 3.0 * float(area[c]) / 1000.0
    assert np.allclose(got, want, rtol=1e-9)


def _subcell_case(device='cpu', nt=30):
    net, pairs, runoff, area, uh = setup(device, nt)
    # two sub-cell gauges: one over 3 cells (fractions .25 .6 1.0), one over a single partial cell
    sub = [(np.array([5, 17, 40]), np.array([0.25, 0.6, 1.0])),
           (np.array([60]), np.array([0.4]))]
    p2 = rn.add_subcell_gauges(pairs, sub)
    cell_uh = torch.tensor([0.3, 0.5, 0.2], dtype=DT, device=device)
    uh2 = rn.pair_unit_hydrographs(torch.as_tensor(p2.distance, device=device),
                                   1.5, 800.0, cell_uh, STEP)
    return pairs, p2, runoff, area, uh2, sub, cell_uh


def test_subcell_gauge_is_the_area_weighted_sum_of_cell_runoff():
    pairs, p2, runoff, area, uh2, sub, cell_uh = _subcell_case()
    assert p2.n_gauge == pairs.n_gauge + 2
    q = rn.route_network(runoff, p2, uh2, area, STEP).numpy()
    r, a, u = runoff.numpy(), area.numpy(), cell_uh.numpy()
    for k, (c, f) in enumerate(sub):
        want = 0.0
        for ci, fi in zip(c, f):             # area x fraction x runoff, cell unit hydrograph only
            want = want + np.convolve(r[:, ci], u)[:r.shape[0]] * a[ci] * fi / (1000.0 * STEP)
        assert np.abs(q[:, pairs.n_gauge + k] - want).max() <= 1e-12 * np.abs(want).max()
    # channel gauges are untouched
    q0 = rn.route_network(runoff, pairs, rn.pair_unit_hydrographs(
        torch.as_tensor(pairs.distance), 1.5, 800.0, cell_uh, STEP), area, STEP).numpy()
    assert np.abs(q[:, :pairs.n_gauge] - q0).max() <= 1e-12 * np.abs(q0).max()


def test_subcell_uniform_runoff_gives_polygon_area_times_runoff():
    pairs, p2, runoff, area, uh2, sub, cell_uh = _subcell_case()
    runoff = torch.full_like(runoff, 2.0)            # mm per step everywhere
    q = rn.route_network(runoff, p2, uh2, area, STEP).numpy()
    for k, (c, f) in enumerate(sub):
        poly_area = float((area.numpy()[c] * f).sum())
        assert abs(q[-1, pairs.n_gauge + k] - poly_area * 2.0 / (1000.0 * STEP)) < 1e-12 * poly_area


def test_subcell_reference_matches_fast_path():
    pairs, p2, runoff, area, uh2, sub, cell_uh = _subcell_case()
    a = rn.route_network(runoff, p2, uh2, area, STEP).numpy()
    b = rn.route_network_reference(runoff, p2, uh2, area, STEP)
    assert np.abs(a - b).max() <= 1e-12 * np.abs(b).max()


# ---------------------------------------------------------------------------
# D8 code convention: the numbers are ESRI's, the compass names are not
# ---------------------------------------------------------------------------
#: what each code means on a grid whose row index increases with latitude
PROJECT_D8 = {1: 'E', 2: 'NE', 4: 'N', 8: 'NW', 16: 'W', 32: 'SW', 64: 'S',
              128: 'SE'}
#: ESRI D8 as HydroSHEDS, MERIT-Hydro and pyflwdir write it (north at row 0)
ESRI_NORTH_UP = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1),
                 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


def _geographic_compass(lat0, lon0, lat1, lon1):
    return (('N' if lat1 > lat0 else 'S' if lat1 < lat0 else '')
            + ('E' if lon1 > lon0 else 'W' if lon1 < lon0 else ''))


def test_reader_moves_each_code_as_the_project_convention_says():
    """On a latitude-ascending grid code 4 drains to the higher latitude."""
    lat = 10 + np.arange(3) * 0.0625
    lon = 70 + np.arange(3) * 0.0625
    mask = np.ones((3, 3), bool)
    for code, name in PROJECT_D8.items():
        fd = np.zeros((3, 3), np.int16)
        fd[1, 1] = code
        net, cells = rn.d8_downstream(fd, mask, lat, lon)
        i = [k for k, (r, c) in enumerate(cells) if (r, c) == (1, 1)][0]
        r2, c2 = cells[net.down[i]]
        assert _geographic_compass(lat[1], lon[1], lat[r2], lon[c2]) == name, code


def _codes_listed(text):
    """The `code COMPASS` pairs in a piece of text, e.g. `4 N, 64 S`."""
    return {int(c): d for c, d in re.findall(
        r'\b(128|64|32|16|8|4|2|1) (NE|NW|SE|SW|N|S|E|W)\b', text)}


def test_routing_guide_names_the_codes_as_the_reader_reads_them():
    text = open(os.path.join(_paths.REPO, 'docs', 'guide', 'routing.md'), encoding='utf-8').read()
    bullet = text[text.index('* a **D8 flow-direction grid**'):
                  text.index('* the **gauge cells**')]
    assert _codes_listed(bullet) == PROJECT_D8


def test_routing_guide_names_the_esri_codes_as_esri_does():
    text = open(os.path.join(_paths.REPO, 'docs', 'guide', 'routing.md'), encoding='utf-8').read()
    start = text.index('## Flow directions from an ESRI raster')
    sec = text[start:text.index('```python', start)]
    esri = {code: _geographic_compass(0, 0, -dr, dc)      # north-up: row + 1 = south
            for code, (dr, dc) in ESRI_NORTH_UP.items()}
    assert _codes_listed(sec) == esri


def _esri_from_dem(z):
    """True ESRI D8 on a north-up array (row 0 = north), steepest descent;
    cells with no lower neighbour get 0."""
    ny, nx = z.shape
    inv = {v: k for k, v in ESRI_NORTH_UP.items()}
    fd = np.zeros((ny, nx), np.int16)
    for r in range(ny):
        for c in range(nx):
            best, zb = 0, z[r, c]
            for (dr, dc), code in inv.items():
                rr, cc = r + dr, c + dc
                if 0 <= rr < ny and 0 <= cc < nx and z[rr, cc] < zb:
                    best, zb = code, z[rr, cc]
            fd[r, c] = best
    return fd


def _esri_to_project(esri):
    """The routing guide's recipe: flip the rows, swap the north-south pairs."""
    fd = np.flipud(esri).copy()
    for a, b in ((2, 128), (4, 64), (8, 32)):
        ma, mb = fd == a, fd == b
        fd[ma], fd[mb] = b, a
    return fd


def _ridge_dem(ny=8, nx=9, seed=3):
    """North-up DEM with an east-west divide across the middle rows."""
    g = np.random.default_rng(seed)
    return (-np.abs(np.arange(ny)[:, None] - 3.5) * 10.0
            + np.arange(nx)[::-1][None, :] * 1.0 + g.random((ny, nx)) * 0.1)


def test_esri_raster_is_read_correctly_after_flip_and_code_swap():
    z = _ridge_dem()
    ny, nx = z.shape
    esri = _esri_from_dem(z)
    lat = 10 + np.arange(ny) * 0.0625             # ascending: row 0 = south
    lon = 70 + np.arange(nx) * 0.0625
    mask = np.ones((ny, nx), bool)
    net, cells = rn.d8_downstream(_esri_to_project(esri), mask, lat, lon)
    zs = z[::-1]                                  # the DEM in the flipped rows
    n_links = 0
    for i, (r, c) in enumerate(cells):
        j = net.down[i]
        code = int(esri[ny - 1 - r, c])
        if code == 0:
            assert j < 0
            continue
        dr, dc = ESRI_NORTH_UP[code]              # in the north-up array
        r2, c2 = cells[j]
        assert (r2, c2) == (r - dr, c + dc)       # same neighbour, rows flipped
        assert zs[r2, c2] < zs[r, c]              # and it is downhill
        n_links += 1
    assert n_links > 0.8 * ny * nx


def test_flipping_an_esri_raster_without_the_swap_reverses_north_south_links():
    z = _ridge_dem()
    ny, nx = z.shape
    esri = _esri_from_dem(z)
    lat = 10 + np.arange(ny) * 0.0625
    lon = 70 + np.arange(nx) * 0.0625
    mask = np.ones((ny, nx), bool)
    # the divide drains both ways in the true raster; flipped only, the two
    # sides drain into each other
    with pytest.raises(ValueError, match='cycle'):
        rn.d8_downstream(np.flipud(esri).copy(), mask, lat, lon)


def test_documented_code_swap_is_the_one_tools_fdir_sources_applies():
    sys.path.insert(0, _paths.TOOLS)
    try:
        import fdir_sources as fs
    finally:
        sys.path.remove(_paths.TOOLS)
    probe = np.array(sorted(PROJECT_D8), np.int16)
    one_row = _esri_to_project(probe[None, :])[0]
    assert (one_row == fs.LUT[probe]).all()
