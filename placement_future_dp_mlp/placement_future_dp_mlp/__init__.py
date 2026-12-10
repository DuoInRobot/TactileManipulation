"""Future DP; lazy model exports keep hardware owners independent of torch."""
from importlib import import_module
from .config import FutureDPConfig

__all__ = ['FutureDPConfig', 'FutureDiffusionPolicy', 'ObservationTokens']


def __getattr__(name):
    if name not in ('FutureDiffusionPolicy','ObservationTokens'):
        raise AttributeError(name)
    value=getattr(import_module('.model',__name__),name)
    globals()[name]=value
    return value
