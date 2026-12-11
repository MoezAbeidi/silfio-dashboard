"""Reuse slow table calculations across Streamlit reruns while their inputs are unchanged."""

import functools

import streamlit as st

_SIMPLE = (str, int, float, bool, tuple, type(None))


def _same(a, b) -> bool:
    """Plain values match by equality; tables and dicts only when they are the very same object."""
    if isinstance(a, _SIMPLE) and type(a) is type(b):
        result = a == b
        return result
    result = a is b
    return result


def memo(fn=None, *, size: int = 2):
    """Keep `fn`'s last few results in this browser session, keyed on its arguments.

    Portfolios and API results stay the same objects from one rerun to the next, so a
    click that changes neither skips the recalculation. The stored arguments hold their
    objects alive, so an identity match can never be a recycled id."""
    if fn is None:
        result = functools.partial(memo, size=size)
        return result

    @functools.wraps(fn)
    def wrapper(*args):
        store = st.session_state.setdefault("_memo", {})
        entries = store.setdefault(f"{fn.__module__}.{fn.__qualname__}", [])
        for i, (key, value) in enumerate(entries):
            if len(key) == len(args) and all(map(_same, key, args)):
                entries.append(entries.pop(i))
                return value
        value = fn(*args)
        entries.append((args, value))
        del entries[:-size]
        return value

    return wrapper
