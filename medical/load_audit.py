"""Log actual file-read outcomes without caching or changing the loaded data."""
import logging
import os
from contextlib import contextmanager

_seen = set()


def reset_load_audit():
    _seen.clear()


@contextmanager
def audited_load(kind, path, report_success=True):
    """Report successful reads once per path/type per process; always report failures."""
    try:
        yield
    except Exception:
        logging.exception('[FILE_LOAD_FAILED] kind=%s path=%s', kind, os.path.abspath(path))
        raise
    else:
        if report_success:
            key = (kind, os.path.abspath(path))
            if key not in _seen:
                _seen.add(key)
                logging.info('[FILE_LOAD_OK] kind=%s path=%s', *key)
