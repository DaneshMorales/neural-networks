"""Validate the Adam wrapper's flat configuration; no model or training logic."""
from copy import deepcopy
from math import isfinite
from numbers import Real


DEFAULTS = {
    'lr': 0.001,
    'betas': (0.9, 0.999),
    'eps': 1e-8,
    'weight_decay': 0.0,
    'amsgrad': False,
    'foreach': None,
    'capturable': False,
    'fused': None,
    'backprop_through_updates': False,
}


def validate_adam_config(config):
    """Return a normalized, independent Adam config with every default filled.

    Require optimizerType='Adam'. Unknown keys and the old differentiable name
    are rejected. maximize is reserved: omit it or supply True. Numeric values
    must be finite; lr/eps/weight_decay >= 0 and each beta is in [0, 1).
    Flags require bool, with None also allowed for foreach/fused.

    Backpropagation through updates excludes foreach=True and fused=True.
    Device-specific checks are performed by AdamOptimizer. Errors are TypeError
    for wrong value types and ValueError for unsupported keys/ranges/combinations.
    """
    if not isinstance(config, dict):
        raise TypeError('Adam config must be a dictionary.')
    if config.get('optimizerType') != 'Adam':
        raise ValueError("Adam config requires optimizerType='Adam'.")
    if not all(isinstance(key, str) for key in config):
        raise TypeError('Adam config keys must be strings.')
    if 'differentiable' in config:
        raise ValueError('Use backprop_through_updates instead of differentiable.')
    unknown = set(config) - DEFAULTS.keys() - {'optimizerType', 'maximize'}
    if unknown:
        raise ValueError(f'Unknown Adam config fields: {", ".join(sorted(unknown))}.')
    if 'maximize' in config and config['maximize'] is not True:
        raise ValueError('AdamOptimizer maximizes the objective; maximize must be True.')

    result = {'optimizerType': 'Adam', **deepcopy(DEFAULTS), **deepcopy(config)}
    result['maximize'] = True
    for name in ('lr', 'eps', 'weight_decay'):
        result[name] = _finite_number(name, result[name])
        if result[name] < 0:
            raise ValueError(f'{name} must be >= 0.')
    betas = result['betas']
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise TypeError('betas must be a two-item tuple or list.')
    result['betas'] = tuple(_finite_number('beta', value) for value in betas)
    if any(not 0 <= value < 1 for value in result['betas']):
        raise ValueError('Each beta must be in [0, 1).')
    for name in ('amsgrad', 'capturable', 'backprop_through_updates', 'foreach', 'fused'):
        value = result[name]
        if value is None and name in ('foreach', 'fused'):
            continue
        if not isinstance(value, bool):
            allowed = 'bool or None' if name in ('foreach', 'fused') else 'bool'
            raise TypeError(f'{name} must be {allowed}.')
    if result['fused'] and result['foreach']:
        raise ValueError('fused and foreach cannot both be True.')
    if result['backprop_through_updates'] and (result['foreach'] or result['fused']):
        raise ValueError('backprop_through_updates requires foreach/fused to be False or None.')
    return result


def _finite_number(name, value):
    """Normalize a finite real scalar to float; reject bool and nonnumeric input."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{name} must be a real number.')
    if not isfinite(value):
        raise ValueError(f'{name} must be finite.')
    return float(value)
