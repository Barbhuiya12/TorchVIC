"""Groundwater engine: a PyTorch re-implementation of the MODFLOW 6 GWF
equations (CPU or GPU), checked against MODFLOW 6 6.7.0 reference runs.
MODFLOW 6 itself is not called by this package."""
from .grid import Grid, R_EARTH
from .model import GroundwaterModel, GroundwaterNotConverged, StepResult

__all__ = ['Grid', 'R_EARTH', 'GroundwaterModel', 'GroundwaterNotConverged',
           'StepResult']
