"""Maps (category, name) from a YAML config to an algorithm class."""
import importlib

_REGISTRY = {}


def register(category, name):
    """Class decorator: make an algorithm selectable from YAML."""
    def wrap(cls):
        table = _REGISTRY.setdefault(category, {})
        if name in table:
            raise ValueError(f'{category}/{name} is already registered')
        table[name] = cls
        return cls
    return wrap


def available(category=None):
    if category is None:
        return {c: sorted(t) for c, t in sorted(_REGISTRY.items())}
    return sorted(_REGISTRY.get(category, {}))


def build(category, spec):
    """Create a module from 'name' or {'name': ..., 'params': {...}}."""
    if isinstance(spec, str):
        spec = {'name': spec}
    name = spec['name']
    if name not in _REGISTRY.get(category, {}):
        raise ValueError(f'Unknown {category} "{name}". Available: {available(category)}')
    try:
        return _REGISTRY[category][name](**(spec.get('params') or {}))
    except TypeError as e:
        raise ValueError(f'Bad params for {category}/{name}: {e}') from e


def load_plugins(modules):
    """Import extra Python modules so that their @register decorators run."""
    for m in modules or []:
        importlib.import_module(m)
