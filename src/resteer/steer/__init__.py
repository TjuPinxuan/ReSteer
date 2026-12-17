import sys
from ._base_steer import Steer

# Vector-based Steers
from ._repe import RepE
from ._caa import CAA
from ._iti import ITI

# OT-based Steers
from ._mimic import MiMiC
from ._lin_act import LinAcT

__all__ = [
    'Steer', 
    # Baselines
    'RepE', 'CAA', 'ITI', 'MiMiC', 'LinAcT',
]

def get_steer_model(name: str, *args, **kwargs) -> type[Steer]:
    if name == "NoSteer":
        return None
    return getattr(sys.modules[__name__], name)(*args, **kwargs)