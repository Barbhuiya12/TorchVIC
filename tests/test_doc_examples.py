"""The shipped guides' code examples agree with the code they call."""
import pathlib
import torch

DOCS = pathlib.Path(__file__).resolve().parents[1] / 'docs'


def test_routing_example_casts_runoff_to_float64():
    # the history files hold float32, the unit hydrographs are float64
    txt = (DOCS / 'guide' / 'routing.md').read_text()
    line = [l for l in txt.splitlines() if 'torch.as_tensor(np.nan_to_num(r)' in l][0]
    assert 'dtype=torch.float64' in line
    x = torch.zeros(1, 1, 4)
    k = torch.zeros(1, 1, 2, dtype=torch.float64)
    try:
        torch.nn.functional.conv1d(x, k)
    except RuntimeError:
        pass
    else:
        raise AssertionError('float32 input with float64 kernel must fail')


def test_study_guide_member_axis_order():
    txt = (DOCS / 'guide' / 'study.md').read_text()
    line = [l for l in txt.splitlines() if 'split_members(out' in l][0]
    assert '[time, member, cell]' in line
