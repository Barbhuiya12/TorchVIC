"""A misspelt option is an error, not a run with the default."""
import pytest

pytest.importorskip('torch')

from torchvic import config                                        # noqa: E402
from torchvic.coupling import CouplingError, registry              # noqa: E402

#: connectors that can be built without required arguments
NO_REQUIRED = ['routing', 'reservoir', 'groundwater', 'irrigation', 'crop',
               'vic', 'two_store']


@pytest.mark.parametrize('name', NO_REQUIRED)
def test_unknown_option_is_refused(name):
    with pytest.raises(CouplingError, match='totally_bogus_option_xyz'):
        registry.get(name).make(totally_bogus_option_xyz=1)


def test_a_misspelt_known_option_is_refused():
    with pytest.raises(CouplingError, match='velocty'):
        registry.get('routing').make(velocty=3.0)
    with pytest.raises(CouplingError, match='efficieny'):
        registry.get('irrigation').make(efficieny=0.9)
    with pytest.raises(CouplingError, match='start_dat'):
        registry.get('reservoir').make(start_dat='2004-01-01')


def test_known_options_are_still_accepted():
    registry.get('routing').make(velocity=3.0)
    registry.get('reservoir').make(start_date='2004-01-01')
    registry.get('irrigation').make(efficiency=0.9)
    registry.get('vic').make(global_param='g.txt', core='5.1.0',
                             window_days=2, stream=True)
    registry.get('two_store').make(enabled=True)


def test_study_case_block_refuses_unknown_keys(tmp_path):
    p = tmp_path / 'study.yaml'
    p.write_text('case: {global_param: g.txt}\n')
    with pytest.raises(ValueError, match='no_enrgy'):
        config.Study(dict(case=dict(global_param='g.txt', no_enrgy=True)),
                     str(p))


def test_every_shipped_configuration_names_only_options_its_connectors_read():
    import glob
    import os
    import yaml
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(here, '..', 'configs', '*.yaml'))):
        c = yaml.safe_load(open(f, encoding='utf-8'))
        for name, m in (c.get('modules') or {}).items():
            if not isinstance(m, dict) or not m.get('enabled', True):
                continue
            opts = {k: v for k, v in m.items()
                    if k not in ('connector', 'enabled')}
            try:
                registry.get(m.get('connector', name)).make(**opts)
            except CouplingError as e:
                assert 'unknown option' not in str(e), (f, name, str(e))
            except Exception:                    # noqa: BLE001
                pass            # a missing required option or input file
