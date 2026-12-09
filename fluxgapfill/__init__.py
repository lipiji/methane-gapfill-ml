"""Public legacy API; heavy/optional model dependencies are loaded on demand."""
from importlib import import_module

__all__ = ['preprocess', 'train', 'test', 'gapfill']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    implementation = getattr(import_module(f'.{name}.{name}', __name__), name)
    # Importing a subpackage sets the parent attribute to that module. Replace it
    # with the public function so repeated API calls retain the original contract.
    globals()[name] = implementation
    return implementation
