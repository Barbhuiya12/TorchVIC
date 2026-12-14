"""The throughfall mode of the VIC-WUR group is set from any member, the
crop included (a crop-only global file with mode 'exact' got 'fixed')."""
import pytest

pytest.importorskip('torch')

from torchvic.coupling.connectors.vicwur_setup import set_throughfall    # noqa: E402


@pytest.mark.parametrize('members', [('vicwur_crop',), ('vicwur_cropsyst',),
                                     ('vicwur_crop', 'vicwur_routing'),
                                     ('vicwur_routing', 'vicwur_crop')])
@pytest.mark.parametrize('mode', ['exact', 'fixed'])
def test_the_group_gets_its_throughfall_whatever_the_members(members, mode):
    mods = {k: {} for k in members}
    set_throughfall(mods, mode)
    got = [blk.get('throughfall') for blk in mods.values()]
    assert got.count(mode) == 1 and got.count(None) == len(members) - 1


def test_no_member_no_error():
    set_throughfall({}, 'exact')
