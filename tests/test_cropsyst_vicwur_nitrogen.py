# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Siddik Barbhuiya
"""vicwur_cropsyst refuses nitrogen: true when it is built, with a message naming the connector."""
import pytest

pytest.importorskip('torch')
from torchvic.coupling.connectors.vicwur_cropsyst import VicWurCropSystConnector as C
from torchvic.coupling.spec import CouplingError


def test_nitrogen_true_refused_at_construction():
    cfg = dict(tiles=[], tile_cell=[0], nitrogen=True)
    with pytest.raises(CouplingError, match='vicwur_cropsyst: nitrogen'):
        C(cropsyst=cfg, tile=[0])
