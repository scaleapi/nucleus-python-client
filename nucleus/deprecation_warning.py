import warnings
from functools import wraps
from typing import Callable, Optional, Union

PRIVACY_MODE_REFUSED_MESSAGE = (
    "Privacy mode is no longer supported. If you'd like Nucleus to support privacy mode "
    "again, please contact Scale. "
    "Create datasets without privacy mode."
)


def deprecated(msg: str):
    """Adds a deprecation warning via the `warnings` lib which can be caught by linters.

    Args:
        msg: State reason of deprecation and point towards preferred practices

    Returns:
        Deprecation wrapped function
    """

    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # NOTE: __qualname looks a lot better for method calls
            name = (
                func.__qualname__
                if hasattr(func, "__qualname__")
                else func.__name__
            )
            full_message = f"Calling {name} is deprecated: {msg}"
            # NOTE: stacklevel=2 makes sure that the level is applied to the decorated function
            warnings.warn(full_message, DeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def refuse_privacy_mode(
    name: str, value: Optional[Union[bool, str]], stacklevel: int = 3
) -> None:
    if value:
        raise ValueError(PRIVACY_MODE_REFUSED_MESSAGE)
    if value is not None:
        warnings.warn(
            f"The '{name}' parameter is deprecated and will be removed. "
            "Privacy mode is no longer supported.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
