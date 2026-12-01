"""The API key ``pgw setup`` stores for later processes of this user, and the order a key is looked up in.

Order (:func:`resolve_key`): the ``api_key=`` argument, then ``PGW_API_KEY`` (the way to use a secret manager:
nothing is written to disk), then the stored file. ``pgw setup`` writes the file only when the key was typed at
its prompt; ``pgw logout`` removes it.

The file is ``<state dir>/api-key`` (``~/.local/state/pgw/api-key`` unless ``PGW_STATE_DIR`` / ``state_dir=`` says
otherwise): mode 0600 in the library's private 0700 state directory, written atomically. A file that is a symlink,
belongs to another user or is readable by group or others is refused, not read. The key is never logged, printed
or put in an error message.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from pgw.core.errors import ConfigError

__all__ = ["KEY_FILE", "key_path", "remove_key", "resolve_key", "store_key", "stored_key"]

#: ``<state root>/api-key`` (0600).
KEY_FILE = "api-key"


def key_path(state_dir: Path | None = None) -> Path:
    """Where the stored key lives for ``state_dir`` (default: the library's state directory)."""
    from pgw.sdk.cache import default_state_dir

    return (Path(state_dir).expanduser() if state_dir is not None else default_state_dir()) / KEY_FILE


def stored_key(state_dir: Path | None = None) -> str | None:
    """The stored key, or ``None`` when there is none.

    Raises:
        ConfigError: the file exists but is not private to this user (the message names the file, never the key).
    """
    path = key_path(state_dir)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ConfigError(f"cannot read the stored API key at {path} ({exc.strerror or type(exc).__name__}); "
                          "remove it with 'pgw logout' and run 'pgw setup' again, or set PGW_API_KEY") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()) \
                or stat.S_IMODE(st.st_mode) & 0o077:
            raise ConfigError(f"the stored API key at {path} is not private to this user (it must be a regular "
                              "file of yours with mode 0600): run 'pgw logout' and 'pgw setup' again, or set "
                              "PGW_API_KEY")
        text = os.read(fd, 4096).decode("utf-8", "replace").strip()
    finally:
        os.close(fd)
    return text or None


def store_key(key_text: str, state_dir: Path | None = None) -> Path:
    """Store ``key_text`` (checked to be a well-formed key first) for later processes of this user; returns the
    file's path."""
    from pgw.core.fileio import atomic_write_text
    from pgw.sdk.cache import ensure_private_dir
    from pgw.sdk.keys import parse_key

    parse_key(key_text)
    path = key_path(state_dir)
    ensure_private_dir(path.parent)
    atomic_write_text(path, "".join(key_text.split()) + "\n", mode=0o600)
    return path


def remove_key(state_dir: Path | None = None) -> bool:
    """Remove the stored key; ``False`` when there was none."""
    try:
        key_path(state_dir).unlink()
    except FileNotFoundError:
        return False
    return True


def resolve_key(api_key: str | None = None, state_dir: Path | None = None) -> str | None:
    """The key to use: ``api_key``, else ``PGW_API_KEY``, else the stored one (``None``: no key anywhere)."""
    if api_key is not None:
        return api_key
    env = os.environ.get("PGW_API_KEY", "").strip()
    return env or stored_key(state_dir)
