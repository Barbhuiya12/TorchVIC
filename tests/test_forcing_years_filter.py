"""ImageForcing(years=) selects by the year after the prefix, not by any
occurrence of its digits in the file name."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths                                            # noqa: E402
from torchvic.io.forcing import ImageForcing             # noqa: E402


def _sel(tmp_path, years):
    for y in (1999, 2000, 2001):
        (tmp_path / ('era5_2000_f.%d.nc' % y)).write_bytes(b'')
    return ImageForcing(str(tmp_path / 'era5_2000_f.'), None,
                        force_type={'PREC': 'p'}, years=years).files


def test_prefix_digits_do_not_select_other_years(tmp_path):
    got = [os.path.basename(f) for f in _sel(tmp_path, [2000])]
    assert got == ['era5_2000_f.2000.nc']


def test_several_years(tmp_path):
    got = [os.path.basename(f) for f in _sel(tmp_path, [1999, 2001])]
    assert got == ['era5_2000_f.1999.nc', 'era5_2000_f.2001.nc']


def _names(tmp_path, names, years, prefix='f.'):
    for n in names:
        (tmp_path / n).write_bytes(b'')
    return [os.path.basename(f) for f in ImageForcing(
        str(tmp_path / prefix), None, force_type={'PREC': 'p'},
        years=years).files]


def test_year_month_names(tmp_path):
    got = _names(tmp_path, ['f.199912.nc', 'f.200001.nc', 'f.200101.nc'],
                 [2000])
    assert got == ['f.200001.nc']


def test_year_month_day_names(tmp_path):
    got = _names(tmp_path, ['f.19991231.nc', 'f.20000101.nc', 'f.20010101.nc'],
                 [2000])
    assert got == ['f.20000101.nc']


def test_dashed_names(tmp_path):
    got = _names(tmp_path, ['f.1999-12.nc', 'f.2000-01.nc'], [2000])
    assert got == ['f.2000-01.nc']


def test_no_match_raises_clear_error(tmp_path):
    with pytest.raises(IOError, match=r'f\.\*\.nc.*\[2005\]'):
        _names(tmp_path, ['f.2000.nc'], [2005])
