"""A WOFOST parameter set that switches on photoperiod (IDSL >= 1) or vernalisation (IDSL = 2)
must give the parameters of that module; as in PCSE they are not filled in with made-up values."""
import copy
import json
import os

import numpy as np
import pytest

from torchvic.crop import CropParams

CASE = os.path.join(os.path.dirname(__file__), 'data', 'crop_pcse', 'wheatw101_nl1993_pp.npz')

pytestmark = pytest.mark.skipif(not os.path.exists(CASE), reason='no PCSE reference file')

VERN = ('VERNSAT', 'VERNBASE', 'VERNDVS', 'VERNRTB')
PHOTO = ('DLO', 'DLC')


def _params():
    return copy.deepcopy(json.loads(str(np.load(CASE)['meta']))['params'])


@pytest.mark.parametrize('idsl,names', [(2, VERN), (2, PHOTO), (1, PHOTO)])
def test_missing_parameter_of_active_module_raises(idsl, names):
    for name in names:
        p = _params()
        p['IDSL'] = idsl
        p.pop(name)
        with pytest.raises(KeyError, match=name):
            CropParams.from_sets([p], n=1)


def test_inactive_module_needs_no_parameters():
    p = _params()
    p['IDSL'] = 0
    for k in VERN + PHOTO:
        p.pop(k, None)
    CropParams.from_sets([p], n=1)
    p['IDSL'] = 1
    for k in VERN:
        p.pop(k, None)
    p['DLO'], p['DLC'] = 14.0, 8.0
    CropParams.from_sets([p], n=1)


def test_complete_set_builds():
    CropParams.from_sets([_params()], n=1)
