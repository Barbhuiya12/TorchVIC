"""A key repeated in the global file: the last line wins, as in VIC.

VIC's get_global_param.c reads the file once, top to bottom, and every
branch assigns its option as it meets the line (`sscanf(cmdstr, "%*s %hu",
&global_param.endmonth)`), with no test for an earlier line of the same key.
A line appended to override an earlier one therefore decides the run. The
reader used to hand back the first line of the key, so `get_int`, `get_bool`
and `path_of` ran a different simulation than `options.thermal`, which has
always read the lines in order.
"""
import datetime as dt

from torchvic.io import options
from torchvic.io.classic import ClassicOptions
from torchvic.io.global_param import GlobalParam


def _gp(tmp_path, text):
    p = tmp_path / 'global.txt'
    p.write_text(text)
    return GlobalParam(str(p))


BASE = ('STARTYEAR 2000\nSTARTMONTH 1\nSTARTDAY 1\n'
        'ENDYEAR 2000\nENDMONTH 12\nENDDAY 31\n'
        'MODEL_STEPS_PER_DAY 24\n')


def test_repeated_scalar_keys_read_last_wins(tmp_path):
    gp = _gp(tmp_path, BASE + '# override appended\n'
             'ENDMONTH 3\nENDDAY 31\nMODEL_STEPS_PER_DAY 8\n')
    assert gp.get_int('ENDMONTH') == 3
    assert gp.get_int('MODEL_STEPS_PER_DAY') == 8
    assert gp.end_date == dt.date(2000, 3, 31)
    assert gp.start_date == dt.date(2000, 1, 1)
    # raw still holds every line, in file order
    assert gp.raw['ENDMONTH'] == [['12'], ['3']]


def test_option_reader_and_thermal_agree(tmp_path):
    gp = _gp(tmp_path, BASE + 'FULL_ENERGY TRUE\nFULL_ENERGY FALSE\n'
             'FROZEN_SOIL FALSE\nFROZEN_SOIL TRUE\n')
    assert options.thermal(gp)['FULL_ENERGY'] is False
    assert gp.get_bool('FULL_ENERGY') is options.thermal(gp)['FULL_ENERGY']
    assert gp.get_bool('FROZEN_SOIL') is options.thermal(gp)['FROZEN_SOIL']
    gp = _gp(tmp_path, BASE + 'FULL_ENERGY FALSE\nFULL_ENERGY TRUE\n')
    assert gp.get_bool('FULL_ENERGY') is True
    assert options.thermal(gp)['FULL_ENERGY'] is True


def test_repeated_path_reads_last(tmp_path):
    gp = _gp(tmp_path, 'PARAMETERS first.nc\nPARAMETERS second.nc\n'
             'FORCING2 FALSE\nFORCING2 forc2_\n')
    assert gp.path_of('PARAMETERS') == str(tmp_path / 'second.nc')
    assert gp.forcing2_prefix == str(tmp_path / 'forc2_')


def test_line_without_a_value_leaves_the_earlier_value(tmp_path):
    # sscanf finds no token and assigns nothing, so the earlier line stands.
    gp = _gp(tmp_path, BASE + 'ENDMONTH\nFULL_ENERGY TRUE\nFULL_ENERGY\n')
    assert gp.get_int('ENDMONTH') == 12
    assert gp.get_bool('FULL_ENERGY') is True
    assert gp.get('NO_SUCH_KEY', 'd') == 'd'


def test_image_snow_band_false_does_not_undo_true(tmp_path):
    # image get_global_param.c:475-480 sets SNOW_BAND only when the value
    # is TRUE and never resets it, so one TRUE line holds whatever follows.
    for text in ('SNOW_BAND TRUE\nSNOW_BAND FALSE\n',
                 'SNOW_BAND FALSE\nSNOW_BAND TRUE\n'):
        assert _gp(tmp_path, text).get_bool('SNOW_BAND') is True
    assert _gp(tmp_path, 'SNOW_BAND FALSE\n').get_bool('SNOW_BAND') is False
    assert _gp(tmp_path, '').get_bool('SNOW_BAND') is False


def test_classic_snow_band_repeated_reads_last(tmp_path):
    gp = _gp(tmp_path, 'NLAYER 3\nROOT_ZONES 2\n'
             'SNOW_BAND 5 bands_a.txt\nSNOW_BAND 1\n')
    assert ClassicOptions(gp).snow_bands == 1
    gp = _gp(tmp_path, 'NLAYER 3\nROOT_ZONES 2\n'
             'SNOW_BAND 1\nSNOW_BAND 5 bands_a.txt\n')
    o = ClassicOptions(gp)
    assert o.snow_bands == 5
    assert o.snowband_file == str(tmp_path / 'bands_a.txt')


def test_ordered_lines_are_kept(tmp_path):
    gp = _gp(tmp_path, 'OUTFILE a\nOUTVAR OUT_PREC\nOUTFILE b\n'
             'OUTVAR OUT_EVAP\n')
    assert [k for k, _ in gp.lines] == ['OUTFILE', 'OUTVAR', 'OUTFILE',
                                         'OUTVAR']
    assert gp.raw['OUTFILE'] == [['a'], ['b']]
