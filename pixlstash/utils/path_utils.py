"""Path safety utilities for server-side file I/O."""

import errno
import ntpath
import os
import re
import stat
from collections.abc import Callable

# Whether this platform's paths compare without case, by the rule
# ``os.path.normcase`` follows: Windows folds case, POSIX keeps it.
PATHS_FOLD_CASE = os.path.normcase("A") != "A"

# Windows' extended-length prefixes, and a drive path after the first one.
_EXTENDED_PREFIX = "\\\\?\\"
_EXTENDED_UNC_PREFIX = "\\\\?\\UNC\\"
_DRIVE_PATH = re.compile(r"[A-Za-z]:\\")
# The file, the device and the NT object namespace prefix. Each, in front of a
# drive or a share, names the same folder as the plain spelling.
_NAMESPACE_PREFIXES = (_EXTENDED_PREFIX, "\\\\.\\", "\\??\\")
_UNC_PART = "unc\\"


class LibraryRootsUnavailable(RuntimeError):
    """A list of the library's own roots could not be read.

    Raised by the helpers that answer "which directories belong to this
    library" - :meth:`pixlstash.vault.Vault.reference_folder_roots` and
    :func:`pixlstash.services.config_service.get_import_folder_paths` - instead
    of returning an empty collection, because "there are none" and "we do not
    know" are the same value with opposite safety (#1177 items 59, and the
    import-folder sibling found in its review).

    Each list is read as an **allowlist** in one place and a **blocklist** in
    another. The scrapheap purge asks which roots its unattended ``os.remove``
    may follow a stored path into, where empty means "only ``image_root``" and
    is safe. The folder-export destination check asks which roots nothing may
    be written into, where empty means "nothing to avoid" and permits exactly
    what the check exists to refuse. No single value
    is safe in both directions, so the failure is made distinguishable and the
    caller picks the direction.
    """


def _without_added_prefix(path: str, resolved: str) -> str:
    """*resolved* without a ``\\\\?\\`` prefix Windows' ``realpath`` added.

    ``realpath`` keeps the prefix it added to a missing path when a parent
    appears in between, so the plain spelling is resolved again. A prefix the
    caller wrote, and a volume GUID path (which has no plain spelling), are kept.
    """
    # Normalised first, as realpath does, so ``//?/C:/`` is a prefix as given.
    given_prefix = ntpath.normpath(path).startswith(_EXTENDED_PREFIX)
    if given_prefix or not resolved.startswith(_EXTENDED_PREFIX):
        return resolved
    if resolved.startswith(_EXTENDED_UNC_PREFIX):
        plain = "\\\\" + resolved[len(_EXTENDED_UNC_PREFIX) :]
    elif _DRIVE_PATH.match(resolved, len(_EXTENDED_PREFIX)):
        plain = resolved[len(_EXTENDED_PREFIX) :]
    else:
        return resolved
    return os.path.realpath(plain)


def plain_spelling(path: str) -> str:
    """*path* without a Windows namespace prefix in front of a drive or a share.

    ``\\\\?\\C:\\Windows`` and ``\\\\.\\C:\\Windows`` name ``C:\\Windows``, and
    ``realpath`` keeps a ``\\\\?\\`` prefix it was given, so a check comparing
    strings reads the prefixed spelling as another folder. For comparing only:
    a path that is acted on keeps the spelling it was given.

    A share's ``UNC\\`` becomes the leading ``\\\\`` it stands for. A volume
    GUID path and any other device path have no plain spelling and are
    returned as they are. Nothing changes on POSIX.

    Args:
        path: A path, in any case and with either slash.

    Returns:
        The plain spelling, normalised, or *path* unchanged.
    """
    if os.name != "nt":
        return path
    normalized = ntpath.normpath(path)
    for prefix in _NAMESPACE_PREFIXES:
        if not normalized.startswith(prefix):
            continue
        rest = normalized[len(prefix) :]
        if rest[: len(_UNC_PART)].lower() == _UNC_PART:
            return "\\\\" + rest[len(_UNC_PART) :]
        if _DRIVE_PATH.match(rest):
            return rest
        break
    return path


def real_path(path: str | os.PathLike[str]) -> str:
    """``os.path.realpath``, spelled plainly on Windows whatever raced it.

    Use it wherever a resolved path is compared with another (containment, or
    the same file named twice) and may not exist yet.
    """
    path = os.fspath(path)
    resolved = os.path.realpath(path)
    if os.name != "nt":
        return resolved
    return _without_added_prefix(path, resolved)


def resolve_path_within(base_dir: str, *segments: str) -> str:
    """Resolve a path and confirm it remains strictly within *base_dir*.

    Args:
        base_dir: The permitted root directory.
        *segments: Path segments to join under *base_dir*. These may contain
            user-supplied values (e.g. filenames from HTTP requests or DB
            rows) and must not escape the root even through ``..`` components
            or symbolic links.

    Returns:
        The resolved absolute path.

    Raises:
        ValueError: If the resolved path would escape *base_dir*.

    Note:
        Some call sites pass values that are structurally incapable of path
        traversal - for example, integer IDs formatted into a fixed filename
        template such as ``f"character_{id}.png"`` where FastAPI has already
        validated the ``int`` type.  Those uses are redundant from a security
        standpoint but are kept intentionally so that CodeQL's taint-tracking
        analysis sees a recognised sanitizer at every path-construction site
        and does not emit false-positive findings that would need to be
        manually dismissed.
    """
    joined = os.path.join(base_dir, *segments)
    resolved = real_path(joined)
    safe_base = real_path(base_dir)
    try:
        common = os.path.commonpath([resolved, safe_base])
    except ValueError as exc:
        # Different drives / roots (not within base).
        raise ValueError(
            f"Path would escape allowed directory: {segments!r} is not within {base_dir!r}"
        ) from exc

    if common != safe_base:
        raise ValueError(
            f"Path would escape allowed directory: {segments!r} is not within {base_dir!r}"
        )
    return resolved


def path_is_within(path: str, base: str) -> bool:
    """Whether *path* lies within *base*, lexically or after symlink resolution.

    Unlike :func:`resolve_path_within` this answers a question instead of
    raising, and it does not rewrite the path. Use it where a caller holds an
    already-absolute path and must decide whether to act on it.

    The lexical check (``normpath``) neutralises ``..`` components without
    resolving symlinks, so a library whose *content* is reached through a
    symlink is not refused. The ``realpath`` check then additionally accepts a
    path spelled through a different alias of the same directory (e.g. a
    symlinked root). A symlink planted *inside* an allowed root that points
    outside it is therefore accepted: planting one requires filesystem write
    access, which is a bigger problem than this check is for.

    Both checks compare :func:`plain_spelling`, so ``\\\\?\\C:\\lib\\x`` is
    within ``C:\\lib``.

    Args:
        path: The path to test. An empty value is never within anything.
        base: The directory *path* must be under.

    Returns:
        True when *path* is contained in *base*.
    """
    if not path or not base:
        return False
    try:
        norm_path = os.path.normcase(plain_spelling(os.path.normpath(path)))
        norm_base = os.path.normcase(plain_spelling(os.path.normpath(base)))
        if os.path.commonpath([norm_path, norm_base]) == norm_base:
            return True
        resolved_path = os.path.normcase(plain_spelling(real_path(path)))
        resolved_base = os.path.normcase(plain_spelling(real_path(base)))
        return os.path.commonpath([resolved_path, resolved_base]) == resolved_base
    except ValueError:
        # Mixed absolute/relative paths or different drives: not within.
        return False


def regular_file_opener(path: str, flags: int) -> int:
    """An ``opener`` for :func:`open` that opens only a regular file.

    The open does not block, so a named pipe opens without waiting for a
    writer and is refused, as a device or a directory is, with an ``OSError``
    before any byte is read.
    """
    # Windows has no O_NONBLOCK, and no named pipe at a file path.
    fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", path)
    except BaseException:
        os.close(fd)
        raise
    return fd


def checked_opener(checked: os.stat_result) -> Callable[[str, int], int]:
    """An ``opener`` for :func:`open` that opens only the file *checked* describes.

    A caller checks a path, takes its stat and reads the file later; whatever
    stands at the path by then is what would be read, and a link put there
    after the check leads anywhere. The opened handle is compared with the
    check, and a mismatch raises ``OSError`` before any byte is read. The open
    does not block, so a named pipe put there opens without waiting for a
    writer and is refused the same way.
    """

    def opener(path: str, flags: int) -> int:
        # Windows has no O_NONBLOCK, and no named pipe at a file path.
        fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
        try:
            if not os.path.samestat(os.fstat(fd), checked):
                raise OSError(
                    f"{path} changed after it was checked, so it was not sent."
                )
        except BaseException:
            os.close(fd)
            raise
        return fd

    return opener
