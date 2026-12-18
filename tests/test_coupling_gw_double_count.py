"""The baseflow counted twice is refused when the runtime is built."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import TorchVIC, VarSpec, CouplingError      # noqa: E402
from torchvic.coupling.toy import TwoStoreConnector                  # noqa: E402
from test_coupling_groundwater import (AREA, GRID, N, Source,        # noqa: E402
                                       _domain)


def test_runtime_refuses_the_baseflow_counted_twice():
    """VIC's baseflow as the aquifer's recharge and VIC's total_runoff
    (runoff + baseflow) into the routing is water made: refused when the
    runtime is built, not only by the ownership_problems helper."""
    class Src(Source):
        def __init__(self, **k):
            super().__init__(**k)
            self.outputs = self.outputs + (
                VarSpec('total_runoff', 'mm', ('cell',), kind='flux',
                        grid=GRID),
                VarSpec('total_runoff_daily', 'mm', ('day', 'cell'),
                        kind='flux', grid=GRID))

    def build(route):
        return TorchVIC.from_dict(
            dict(run=dict(device='cpu', log=False, duration_days=1),
                 modules=dict(src=dict(connector='two_store'),
                              groundwater=dict(connector='groundwater',
                                               domain=_domain()),
                              sink=dict(connector='two_store')),
                 connections=[
                     {'from': 'src.baseflow', 'to': 'groundwater.recharge'},
                     {'from': 'src.' + route, 'to': 'sink.inflow'}]),
            connectors=dict(src=Src(), sink=TwoStoreConnector(
                n=N, grid=GRID, area_m2=AREA)))

    for out in ('total_runoff', 'total_runoff_daily'):
        with pytest.raises(CouplingError, match='counted twice') as e:
            build(out)
        assert 'src.%s' % out in str(e.value)
    build('runoff')                    # the water is counted once


def test_helper_reports_both_baseflow_containing_outputs():
    from torchvic.coupling.connectors.groundwater import (
        double_count_problems, ownership_problems)
    for out in ('total_runoff', 'total_runoff_daily'):
        cfg = dict(modules=dict(vic={}, groundwater={}, routing={}),
                   connections=[
                       {'from': 'vic.baseflow', 'to': 'groundwater.recharge'},
                       {'from': 'vic.' + out, 'to': 'routing.inflow'}])
        assert any(out in p for p in double_count_problems(cfg))
        assert any(out in p for p in ownership_problems(cfg))
        cfg['connections'][1]['from'] = 'vic.runoff'
        assert double_count_problems(cfg) == []


def test_no_shipped_configuration_counts_the_baseflow_twice():
    import glob
    import os
    import yaml
    from torchvic.coupling.connectors.groundwater import (
        double_count_problems)
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(here, '..', 'configs', '*.yaml'))):
        assert double_count_problems(yaml.safe_load(open(f, encoding='utf-8'))) == [], f
