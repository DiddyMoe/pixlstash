"""Containment of stored paths before they reach a destructive operation (#776).

A snapshot's ``relative_path`` and a ``Picture.file_path`` are database values.
A wrong one, written by a faulty import or a bug, previously reached an
unattended ``os.remove``. These tests assert BOTH directions at every sink that
deletes or overwrites:

- a stored path that escapes the vault root is refused at snapshot delete, GFS
  retention and the scrapheap purge, and a fabricated sidecar column cannot
  redirect a write; and
- ordinary in-root paths are still deleted and written, and a picture under a
  reference folder OUTSIDE the image root is still purged, because
  over-blocking a delete strands files and is its own regression.

Reads are deliberately not contained to a root. Whoever can write the vault DB
can read those files directly, so refusing to serve them buys little, while a
false refusal presents to a desktop user as their pictures failing to load. A
reference picture that leads into a system directory or PixlStash's own data is
the exception: whoever can write the reference folder can make it a link.
"""

import contextlib
import glob
import io
import json
import ntpath
import os
import tempfile
import time
import zipfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin
from sqlmodel import delete, select

from pixlstash.db_models import Face, Picture
from pixlstash.db_models.reference_folder import ReferenceFolder, ReferenceFolderStatus
from pixlstash.db_models.snapshot import Snapshot
from pixlstash.hub import bootstrap, registry
from pixlstash.hub.registry import LibraryOverlapError, LibraryRegistry
from pixlstash.routes import share as share_routes
from pixlstash.routes.pictures import _export, _serving
from pixlstash.routes.pictures import _misc as pictures_misc
from pixlstash.server import Server
from pixlstash.services import folder_structure_service
from pixlstash.services.folder_structure_commit_service import _build_managed_picture
from pixlstash.services.operation_log_service import apply_orientation
from pixlstash.services.scrapheap_service import (
    remove_picture_files,
    remove_picture_files_and_reconcile_ledger,
)
from pixlstash.tagger_plugins.florence2 import Florence2Service
from pixlstash.tagger_plugins.joycaption import JoyCaptionPlugin
from pixlstash.tasks.pixel_sha_task import PixelShaTask
from pixlstash.tasks.reference_folder_scan_task import ReferenceFolderScanTask
from pixlstash.utils.path_utils import LibraryRootsUnavailable
from pixlstash.utils.caption_file_utils import (
    SIDECAR_TYPE_TAGS,
    sniff_caption,
    write_sidecar,
    writeback_path,
)
from pixlstash.utils.image_processing.image_utils import ImageUtils
from pixlstash.utils.image_processing.orientation import read_orientation
from pixlstash.utils.likeness.likeness_parameter_utils import LikenessParameterUtils
from pixlstash.utils.media_files import has_hidden_component
from pixlstash.utils import open_with, path_utils, reference_folder_validator
from pixlstash.utils.service import export_utils
from pixlstash.utils.path_utils import path_is_within, plain_spelling, real_path
from pixlstash.utils.reference_folder_validator import (
    canonical_path,
    validate_reference_folder_path,
)
from tests.utils import API_PREFIX, bearer_client, mint_read_token, named_pipe


@pytest.fixture(scope="module")
def server():
    with tempfile.TemporaryDirectory() as tmp:
        config_path = os.path.join(tmp, "server-config.json")
        with open(config_path, "w") as fh:
            json.dump({"disable_background_workers": True}, fh)
        with Server(server_config_path=config_path) as srv:
            yield srv


@pytest.fixture(autouse=True)
def clean_db(server):
    def _wipe(session):
        session.exec(delete(Snapshot))
        session.exec(delete(Picture))
        session.exec(delete(ReferenceFolder))
        session.commit()

    server.vault.db.run_task(_wipe)
    yield
    server.vault.db.run_task(_wipe)


def _add_reference_folder(server, folder: str) -> int:
    def _do(session):
        rf = ReferenceFolder(
            folder=folder, label="ext", status=ReferenceFolderStatus.ACTIVE
        )
        session.add(rf)
        session.commit()
        return rf.id

    return server.vault.db.run_task(_do)


def _write_png(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (8, 8), (200, 30, 30)).save(path, format="PNG")


# ---------------------------------------------------------------------------
# path_is_within
# ---------------------------------------------------------------------------


def test_path_is_within_accepts_containment_and_refuses_escape(tmp_path):
    base = str(tmp_path / "root")
    os.makedirs(base)
    assert path_is_within(os.path.join(base, "a", "b.png"), base)
    assert path_is_within(base, base)
    assert not path_is_within(str(tmp_path / "elsewhere.png"), base)
    assert not path_is_within(os.path.join(base, "..", "escape.png"), base)
    # An empty side is never contained, rather than matching everything.
    assert not path_is_within("", base)
    assert not path_is_within(str(tmp_path / "x.png"), "")


def test_path_is_within_follows_a_symlinked_root(tmp_path):
    real = tmp_path / "real-root"
    real.mkdir()
    link = tmp_path / "linked-root"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    # The same directory spelled through its alias is still contained.
    assert path_is_within(str(real / "pic.png"), str(link))


_EXTENDED = "\\\\?\\"


@pytest.mark.parametrize(
    "given, first, expected",
    [
        # Missing, on a drive and on a share: the plain spelling, resolved again.
        (
            "C:\\lib\\new\\x.bin",
            _EXTENDED + "C:\\lib\\new\\x.bin",
            "again C:\\lib\\new\\x.bin",
        ),
        (
            "\\\\host\\share\\new\\x.bin",
            _EXTENDED + "UNC\\host\\share\\new\\x.bin",
            "again \\\\host\\share\\new\\x.bin",
        ),
        # A volume GUID path has no plain spelling to fall back to.
        (
            "C:\\mnt\\x.bin",
            _EXTENDED + "Volume{00000000-0000-0000-0000-000000000000}\\x.bin",
            _EXTENDED + "Volume{00000000-0000-0000-0000-000000000000}\\x.bin",
        ),
        # A prefix the caller wrote, in either slash, is theirs to keep.
        (
            "//?/C:/lib/x.bin",
            _EXTENDED + "C:\\lib\\x.bin",
            _EXTENDED + "C:\\lib\\x.bin",
        ),
        # Nothing was added.
        ("C:\\lib\\x.bin", "C:\\lib\\x.bin", "C:\\lib\\x.bin"),
    ],
    ids=["drive", "share", "volume-guid", "given", "none-added"],
)
def test_real_path_drops_only_a_prefix_realpath_added(
    given, first, expected, monkeypatch
):
    """Wrong if a missing path keeps the extended-length prefix CPython's
    Windows realpath leaves on it when a folder is made mid-call: ``commonpath``
    then refuses to compare it with a plain root and the path reads as outside
    it. Wrong too if the plain spelling is returned unresolved: a folder made in
    between as a junction would be compared by its own name."""
    answers = iter([first])
    with monkeypatch.context() as patched:
        patched.setattr(os, "name", "nt")
        patched.setattr(
            os.path, "realpath", lambda path: next(answers, f"again {path}")
        )
        resolved = real_path(given)
    assert resolved == expected


def test_blocklist_refuses_a_symlink_pointing_into_a_restricted_directory(tmp_path):
    """A link the caller owns must not launder a blocked target past the check.

    The blocklist compares literal strings, so before this was resolved the
    link's own path matched no entry and the route behind the check went on to
    operate on the target. Every caller that passed the string it was given -
    most of them - inherited that.
    """
    link = tmp_path / "innocent-looking"
    try:
        link.symlink_to("/etc", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    if not os.path.isdir("/etc"):
        pytest.skip("no /etc on this platform")

    assert validate_reference_folder_path(str(link)) is not None
    # Through the link's own children too, not only the root of it.
    assert validate_reference_folder_path(str(link / "ssl")) is not None


def test_blocklist_allows_a_resolved_alias_that_is_not_a_system_directory():
    """Resolving turns three ordinary locations into blocked-looking ones.

    macOS resolves `/tmp` to `/private/tmp` and `$TMPDIR` under
    `/private/var/folders`, which the `/private` entry would then swallow;
    FreeBSD and TrueNAS ship `/home` as a symlink to `/usr/home`, which `/usr`
    would swallow and strand the whole library. `/tmp` and `/home/me` were
    accepted before paths were resolved and must stay accepted; their resolved
    spellings were refused when typed literally and now pass, which is the
    widening this buys - one directory answering the same way under both of its
    names. Asserted on Linux, where `/usr` is blocked, so the exception is
    exercised on the CI platform rather than only on the one with no runner.
    """
    assert validate_reference_folder_path("/usr/home/me/Pictures") is None
    assert validate_reference_folder_path("/usr/home") is None

    # The exception is a prefix, not a substring: the rest of /usr still goes.
    assert validate_reference_folder_path("/usr/lib/x") is not None
    assert validate_reference_folder_path("/usr/homework") is not None


def test_macos_private_prefix_blocks_system_paths_but_not_the_temp_aliases(
    monkeypatch,
):
    """The macOS rule asserted on Linux, because the gate has no macOS runner.

    `/private` cannot leave the macOS list - it is the only entry that catches
    `/etc` once that resolves to `/private/etc` - so the temp aliases underneath
    it have to be excepted by name. Both halves are asserted: the system
    subtrees still refuse, the two temp locations do not.
    """
    from pixlstash.utils import reference_folder_validator as validator

    monkeypatch.setattr(validator, "_get_blocklist", lambda: validator._MACOS_BLOCKLIST)

    assert validator.validate_reference_folder_path("/private/etc/ssl") is not None
    assert validator.validate_reference_folder_path("/private/var/db") is not None
    assert validator.validate_reference_folder_path("/Library/Preferences") is not None

    assert validator.validate_reference_folder_path("/private/tmp/export") is None
    assert (
        validator.validate_reference_folder_path("/private/var/folders/ab/T/x") is None
    )


def test_blocklist_still_accepts_an_ordinary_folder_and_a_benign_symlink(tmp_path):
    """Over-blocking is its own regression: resolution must not refuse the normal case."""
    ordinary = tmp_path / "pictures"
    ordinary.mkdir()
    assert validate_reference_folder_path(str(ordinary)) is None

    link = tmp_path / "shortcut"
    try:
        link.symlink_to(ordinary, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    assert validate_reference_folder_path(str(link)) is None

    # A path that does not exist yet still resolves as far as it goes, so the
    # Docker pending-mount callers keep working rather than being refused.
    assert validate_reference_folder_path(str(ordinary / "not-created-yet")) is None

    # A relative path is still refused before any resolution happens, so it can
    # never be quietly resolved against the server's working directory.
    assert validate_reference_folder_path("pictures") is not None


def test_blocklist_refuses_a_path_with_a_nul_byte(tmp_path):
    """``realpath`` raises on a NUL byte, which no file name holds; every route
    behind this check would answer 500 instead of refusing the path."""
    assert validate_reference_folder_path(str(tmp_path / "a\x00b")) is not None


def test_every_route_taking_a_host_path_refuses_a_nul_byte(server, tmp_path):
    """Each of these resolved the caller's path before anything refused the NUL
    byte, so ``realpath`` raised and the request answered 500."""
    ref = tmp_path / "ref"
    ref.mkdir()
    folder_id = _add_reference_folder(server, str(ref))
    bad = str(tmp_path / "a\x00b")
    client = TestClient(server.api)
    login = {"username": "testuser", "password": "testpassword"}
    assert client.post("/login", json=login).status_code == 200

    requests = [
        ("get", "/filesystem/browse", {"params": {"path": bad}}),
        ("post", "/filesystem/folders", {"json": {"path": bad}}),
        ("post", "/folder-structure/read", {"json": {"path": bad}}),
        (
            "post",
            "/folder-structure/commit",
            {"json": {"read_result": {"root": {"path": bad}, "picture_count": 0}}},
        ),
        ("post", "/reference-folders", {"json": {"folder": bad}}),
        ("get", "/reference-folders/detect-sidecars", {"params": {"path": bad}}),
        ("patch", f"/reference-folders/{folder_id}", {"json": {"folder": bad}}),
        (
            "post",
            f"/reference-folders/{folder_id}/relocate",
            {"json": {"destination_folder": bad}},
        ),
        (
            "post",
            f"/reference-folders/{folder_id}/metadata/import",
            {"json": {"scope_path": bad, "types": ["tags"]}},
        ),
        ("post", f"/reference-folders/{folder_id}/open", {"params": {"subpath": bad}}),
        ("post", "/import-folders", {"json": {"folder": bad}}),
        ("post", "/libraries", {"json": {"path": bad, "name": "x"}}),
        ("get", "/libraries/inspect", {"params": {"path": bad}}),
    ]
    for method, path, kwargs in requests:
        resp = getattr(client, method)(path, **kwargs)
        assert resp.status_code == 400, f"{method.upper()} {path}: {resp.text}"


class _CaseFoldingOsPath:
    """``os.path`` with ``normcase`` folding, as it does on Windows and macOS."""

    normcase = staticmethod(str.lower)

    def __getattr__(self, name):
        return getattr(os.path, name)


class _CaseFoldingOs:
    """``os`` carrying the folding ``path`` above; everything else falls through.

    The validator module's own ``os`` name is swapped for this, rather than
    ``os.path.normcase`` being patched in place. ``os.path`` is one object for
    the whole process, and the gate's servers run background workers that walk
    paths, so folding it globally would change their behaviour for as long as
    the patch was up. Falling through by ``__getattr__`` rather than listing the
    attributes keeps a validator function this test does not call from dying on
    a missing name if one runs concurrently.
    """

    path = _CaseFoldingOsPath()

    def __getattr__(self, name):
        return getattr(os, name)


def test_has_hidden_component_answers_for_the_root_and_for_outside_it():
    """#1194 review. The helper decides which picture rows a reference-folder
    scan *keeps* instead of hard-deleting, so both of `relpath`'s non-name
    answers have to be deliberate rather than fall through `is_hidden_entry`.

    `path == root` gives `"."`, which is dot-prefixed: the helper called its own
    root hidden, contradicting the one thing its docstring promises. A path
    outside root gives `".."`, also dot-prefixed, and that one stays `True` on
    purpose - the caller subtracts this set from the rows it is about to
    delete, so it is the answer that keeps a row the walk never covered.
    """
    # The root is not examined, however it is spelled.
    assert has_hidden_component("/a/b", "/a/b") is False
    assert has_hidden_component("/a/b", "/a/b/") is False
    # ...including a library whose own folder is dotted, which is the sentence
    # the docstring makes and the case the "." answer used to break.
    assert has_hidden_component("/a/.hidden", "/a/.hidden") is False
    assert has_hidden_component("/a/.hidden/pics/x.jpg", "/a/.hidden") is False

    # Ordinary containment, both directions.
    assert has_hidden_component("/a/b/pics/x.jpg", "/a/b") is False
    assert has_hidden_component("/a/b/.cache/x.jpg", "/a/b") is True

    # Outside the root: kept, not deleted. Asserted so that flipping it to
    # False - which reads like a tidy-up - has to be a deliberate choice about
    # a hard-delete rather than a quiet consequence.
    assert has_hidden_component("/a/c/x.jpg", "/a/b") is True


def test_canonical_path_folds_case_where_the_filesystem_does(tmp_path, monkeypatch):
    """#1194 review. `canonical_path` is how two reference folder roots are
    compared, and Windows and macOS spell one directory in several cases. Left
    case-sensitive, a registered root matches nothing under another spelling:
    the path is accepted as free and two scans then index the same files.

    `normcase` is identity on this POSIX gate - `CaseRoot` and `CASEROOT` really
    are two directories here - so the folding platform is simulated. Without
    that the assertion passes with or without the fix and pins nothing.
    """
    from pixlstash.utils import reference_folder_validator

    real = tmp_path / "CaseRoot"
    real.mkdir()
    shouted = str(tmp_path / "CASEROOT")

    # Identity on POSIX, which is the over-refusal control: two directories that
    # differ only in case are two directories here, and must stay distinct.
    assert canonical_path(str(real)) != canonical_path(shouted)

    monkeypatch.setattr(reference_folder_validator, "os", _CaseFoldingOs())

    assert canonical_path(str(real)) == canonical_path(shouted)


class _PatchedNtPath:
    """``ntpath`` with its ``realpath`` replaced; everything else falls through."""

    def __init__(self, realpath):
        self.realpath = realpath

    def __getattr__(self, attr):
        return getattr(ntpath, attr)


class _WindowsOs:
    r"""``os`` as it is on Windows, for the modules that compare paths.

    Swapped in for each module's own ``os`` name, for the reason
    :class:`_CaseFoldingOs` gives. On POSIX ``ntpath.realpath`` is ``abspath``
    and resolves nothing, so a prefix the caller wrote reaches the comparison
    as Windows' ``realpath`` leaves it: Windows keeps a ``\\?\`` it was given.
    """

    name = "nt"
    path = ntpath
    sep = "\\"

    def __getattr__(self, attr):
        return getattr(os, attr)


@pytest.fixture
def windows_paths(monkeypatch):
    """The comparing modules on Windows path rules, with the Windows blocklist."""
    for module in (path_utils, reference_folder_validator, registry, bootstrap):
        monkeypatch.setattr(module, "os", _WindowsOs())
    monkeypatch.setattr(
        reference_folder_validator,
        "_get_blocklist",
        lambda: reference_folder_validator._WINDOWS_BLOCKLIST,
    )


@pytest.mark.parametrize(
    "given, expected",
    [
        (_EXTENDED + "C:\\a", "C:\\a"),
        ("\\\\.\\C:\\a", "C:\\a"),
        (_EXTENDED + "unc\\host\\share\\a", "\\\\host\\share\\a"),
        # No plain spelling exists for these, so they are compared as given.
        (_EXTENDED + "Volume{0}\\a", _EXTENDED + "Volume{0}\\a"),
        ("\\\\.\\pipe\\x", "\\\\.\\pipe\\x"),
    ],
    ids=["drive", "device-drive", "share", "volume-guid", "pipe"],
)
def test_plain_spelling_drops_a_namespace_prefix_only_where_one_exists(
    given, expected, monkeypatch
):
    """Wrong if a prefixed drive or share keeps its prefix, or if a path with
    no plain spelling is rewritten into one it does not have."""
    monkeypatch.setattr(path_utils, "os", _WindowsOs())
    assert plain_spelling(given) == expected


def test_plain_spelling_leaves_a_posix_path_alone():
    """Only Windows reads the prefix: ``//?/C:/a`` is an ordinary POSIX path."""
    if os.name == "nt":
        pytest.skip("asserts the POSIX branch")
    assert plain_spelling("//?/C:/a") == "//?/C:/a"


@pytest.mark.parametrize(
    "given",
    [
        _EXTENDED + "C:\\Windows\\System32",
        "//?/C:/Windows/System32",
        "\\\\.\\c:\\program files\\App",
        "\\??\\C:\\Windows\\System32",
    ],
    ids=["extended", "extended-slashes", "device-lowercase", "nt-object"],
)
def test_windows_blocklist_refuses_a_system_folder_spelled_with_a_prefix(
    given, windows_paths
):
    r"""Wrong if ``\\?\C:\Windows`` passes: it is ``C:\Windows``, and the
    route behind the check goes on to scan or write there."""
    assert validate_reference_folder_path(given) is not None


def test_windows_blocklist_still_accepts_an_ordinary_prefixed_folder(windows_paths):
    """A prefix is not itself a refusal, and dropping it must not turn a
    sibling of an entry into a match."""
    assert validate_reference_folder_path(_EXTENDED + "C:\\Pictures") is None
    assert validate_reference_folder_path(_EXTENDED + "C:\\Windowsill") is None


def test_path_is_within_reads_a_prefixed_spelling_as_the_folder(windows_paths):
    r"""Wrong if ``\\?\C:\lib\x`` reads as outside ``C:\lib``: the overlap
    refusal for a watch or reference folder then answers no."""
    assert path_is_within(_EXTENDED + "C:\\lib\\x", "C:\\lib")
    assert path_is_within("C:\\lib\\x", _EXTENDED + "C:\\lib")
    assert not path_is_within(_EXTENDED + "C:\\libx", "C:\\lib")
    assert not path_is_within(_EXTENDED + "D:\\lib\\x", "C:\\lib")


def test_path_is_within_compares_a_resolved_path_raced_twice_plainly(
    windows_paths, monkeypatch
):
    r"""The resolved check, reached only when the lexical one says no.

    ``C:\link`` is a junction to ``C:\lib``, and a folder made under it while
    ``realpath`` ran, twice, leaves the resolved path prefixed. Wrong if that
    reads as outside the root.
    """

    def _junction_raced(path):
        resolved = ntpath.normpath(path).replace("link", "lib")
        if resolved.endswith("\\x"):
            return _EXTENDED + resolved
        return resolved

    monkeypatch.setattr(_WindowsOs, "path", _PatchedNtPath(_junction_raced))
    assert path_is_within("C:\\link\\x", "C:\\lib")
    assert not path_is_within("C:\\link\\x", "C:\\other")


def test_canonical_path_compares_a_prefixed_spelling_equal(windows_paths):
    r"""Wrong if ``\\?\C:\Photos`` and ``C:\Photos`` compare unequal: a second
    reference folder over the same files is then accepted as free."""
    assert canonical_path(_EXTENDED + "C:\\Photos") == canonical_path("C:\\Photos")
    assert canonical_path(_EXTENDED + "C:\\Photos") != canonical_path("C:\\Photo")


def test_a_prefixed_library_folder_overlapping_a_watch_folder_is_refused(
    windows_paths, monkeypatch
):
    r"""Wrong if a library at ``\\?\C:\watch\lib`` is accepted under the watch
    folder ``C:\watch``: the watch folder then imports, and may delete, its
    pictures."""
    monkeypatch.setattr(registry, "read_vault_folder_roots", lambda _: ["C:\\watch"])
    hub = SimpleNamespace(
        list_libraries=lambda include_detached: [
            SimpleNamespace(name="Main", path="C:\\main")
        ]
    )
    with pytest.raises(LibraryOverlapError):
        LibraryRegistry.refuse_overlapping_watch_or_reference_folder(
            hub, _EXTENDED + "C:\\watch\\lib"
        )
    LibraryRegistry.refuse_overlapping_watch_or_reference_folder(
        hub, _EXTENDED + "C:\\watchers"
    )


def test_a_prefixed_replacement_folder_overlapping_a_library_is_seen(windows_paths):
    r"""Wrong if ``\\?\C:\lib\new`` reads as clear of ``C:\lib``: a new library
    there would shadow the missing one when its drive comes back."""
    assert bootstrap._folders_overlap(_EXTENDED + "C:\\lib\\new", "C:\\lib")
    assert not bootstrap._folders_overlap(_EXTENDED + "C:\\libx", "C:\\lib")


# ---------------------------------------------------------------------------
# Snapshot retention + delete
# ---------------------------------------------------------------------------


def _add_snapshot_row(server, kind, created_at, rel_path, manifest_rel):
    def _do(session):
        session.add(
            Snapshot(
                kind=kind,
                created_at=created_at,
                relative_path=rel_path,
                manifest_relative_path=manifest_rel,
                byte_size=1,
                picture_count=0,
                schema_version="test",
            )
        )
        session.commit()

    server.vault.db.run_task(_do)


def test_gfs_retention_refuses_deletes_outside_the_vault_root(server, tmp_path):
    vault_root = server.vault.image_root
    now = datetime.now(timezone.utc)

    victim = tmp_path / "victim-gfs.sqlite"
    victim.write_bytes(b"keep me")
    victim_manifest = tmp_path / "victim-gfs.manifest.json"
    victim_manifest.write_bytes(b"keep me too")
    hostile_rel = os.path.relpath(str(victim), vault_root)
    hostile_manifest_rel = os.path.relpath(str(victim_manifest), vault_root)
    assert hostile_rel.startswith("..")

    # Oldest row is hostile; second-oldest is a legitimate in-root snapshot
    # whose files retention MUST still clean up (the positive direction).
    legit_rel = "snapshots/legit-old.sqlite.zst"
    legit_manifest_rel = "snapshots/legit-old.manifest.json"
    legit_abs = os.path.join(vault_root, legit_rel)
    legit_manifest_abs = os.path.join(vault_root, legit_manifest_rel)
    os.makedirs(os.path.dirname(legit_abs), exist_ok=True)
    for p in (legit_abs, legit_manifest_abs):
        with open(p, "wb") as fh:
            fh.write(b"old snapshot bits")

    _add_snapshot_row(
        server, "DAILY", now - timedelta(days=30), hostile_rel, hostile_manifest_rel
    )
    _add_snapshot_row(
        server, "DAILY", now - timedelta(days=20), legit_rel, legit_manifest_rel
    )
    for i in range(7):
        _add_snapshot_row(
            server,
            "DAILY",
            now - timedelta(days=i),
            f"snapshots/recent-{i}.sqlite.zst",
            f"snapshots/recent-{i}.manifest.json",
        )

    server.vault.snapshot_service._apply_gfs_retention(now)

    # Hostile files survived; the legitimate pruned snapshot's files are gone.
    assert victim.read_bytes() == b"keep me"
    assert victim_manifest.read_bytes() == b"keep me too"
    assert not os.path.exists(legit_abs)
    assert not os.path.exists(legit_manifest_abs)
    remaining = server.vault.db.run_immediate_read_task(
        lambda s: s.exec(select(Snapshot)).all()
    )
    assert len(remaining) == 7


def test_delete_snapshot_refuses_files_outside_the_vault_root(server, tmp_path):
    vault_root = server.vault.image_root
    victim = tmp_path / "victim-delete.sqlite"
    victim.write_bytes(b"still here")
    hostile_rel = os.path.relpath(str(victim), vault_root)
    _add_snapshot_row(
        server,
        "MANUAL",
        datetime.now(timezone.utc),
        hostile_rel,
        hostile_rel + ".manifest.json",
    )
    snap_id = server.vault.db.run_immediate_read_task(
        lambda s: s.exec(select(Snapshot.id)).one()
    )
    assert server.vault.snapshot_service.delete_snapshot(snap_id) is True
    assert victim.read_bytes() == b"still here"


def test_delete_snapshot_still_removes_in_root_files(server):
    vault_root = server.vault.image_root
    rel = "snapshots/deletable.sqlite.zst"
    manifest_rel = "snapshots/deletable.manifest.json"
    abs_path = os.path.join(vault_root, rel)
    abs_manifest = os.path.join(vault_root, manifest_rel)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    for p in (abs_path, abs_manifest):
        with open(p, "wb") as fh:
            fh.write(b"snapshot bits")
    _add_snapshot_row(server, "MANUAL", datetime.now(timezone.utc), rel, manifest_rel)
    snap_id = server.vault.db.run_immediate_read_task(
        lambda s: s.exec(select(Snapshot.id)).one()
    )
    assert server.vault.snapshot_service.delete_snapshot(snap_id) is True
    assert not os.path.exists(abs_path)
    assert not os.path.exists(abs_manifest)


# ---------------------------------------------------------------------------
# Scrapheap purge delete
# ---------------------------------------------------------------------------


def test_scrapheap_purge_refuses_out_of_root_targets(tmp_path):
    image_root = str(tmp_path / "library")
    os.makedirs(image_root)
    victim = tmp_path / "victim-purge.png"
    victim.write_bytes(b"precious")
    unconfirmed = remove_picture_files(image_root, [(1, str(victim), False)])
    unconfirmed += remove_picture_files(image_root, [(2, "../victim-purge.png", False)])
    assert victim.read_bytes() == b"precious"
    # Refused is reported as not-confirmed-gone, so the ledger is corrected and
    # restore can still resurrect the row.
    assert len(unconfirmed) == 2


def test_scrapheap_purge_still_removes_in_root_files(tmp_path):
    image_root = str(tmp_path / "library")
    doomed = os.path.join(image_root, "doomed.png")
    _write_png(doomed)
    unconfirmed = remove_picture_files(image_root, [(1, "doomed.png", False)])
    assert not os.path.exists(doomed)
    assert unconfirmed == []


def test_scrapheap_purge_still_removes_reference_folder_files(tmp_path):
    """Over-blocking regression: reference-folder pictures live outside the
    image root and must still be deleted by delete-forever."""
    image_root = str(tmp_path / "library")
    ref_root = str(tmp_path / "external-refs")
    os.makedirs(image_root)
    doomed = os.path.join(ref_root, "sub", "ref.png")
    _write_png(doomed)
    unconfirmed = remove_picture_files(image_root, [(1, doomed, True)], (ref_root,))
    assert not os.path.exists(doomed)
    assert unconfirmed == []


def test_vault_supplies_the_reference_roots_the_purge_needs(server, tmp_path):
    """The wiring: the roots the purge is handed come from the folder table."""
    ref_root = str(tmp_path / "vault-refs")
    os.makedirs(ref_root)
    _add_reference_folder(server, ref_root)
    assert ref_root in server.vault.reference_folder_roots()


def test_an_unreadable_reference_folder_table_raises_rather_than_reporting_none(
    server, monkeypatch
):
    """#1177 item 59. ``()`` means "none are configured" and nothing else.

    The same list is an allowlist for the purge (empty is safe) and a blocklist
    for the export destination and views roots (empty permits). One value
    cannot be safe in both directions, so a read failure is made distinguishable
    and each caller decides.
    """

    def _explode(_task, *args, **kwargs):
        raise RuntimeError("test-induced reference folder read failure")

    monkeypatch.setattr(server.vault.db, "run_immediate_read_task", _explode)
    with pytest.raises(LibraryRootsUnavailable):
        server.vault.reference_folder_roots()


def test_a_purge_whose_reference_roots_are_unreadable_deletes_only_in_root(
    server, tmp_path, monkeypatch
):
    """The allowlist direction, both ways at once.

    Not knowing the roots must not widen what the unattended ``os.remove`` may
    follow a stored path to (the negative), and must not stop it clearing the
    image root either, or a failed read strands every file (the over-blocking
    regression).
    """
    image_root = server.vault.image_root
    doomed = os.path.join(image_root, "purge-in-root.png")
    _write_png(doomed)
    spared = str(tmp_path / "unreadable-refs" / "ref.png")
    _write_png(spared)

    def _explode():
        raise LibraryRootsUnavailable("test-induced read failure")

    monkeypatch.setattr(server.vault, "reference_folder_roots", _explode)
    remove_picture_files_and_reconcile_ledger(
        server.vault,
        [(1, "purge-in-root.png", False), (2, spared, True)],
        set(),
    )
    assert not os.path.exists(doomed), "an in-root file must still be deleted"
    assert os.path.exists(spared), "an unprovable root must not be deleted from"


# ---------------------------------------------------------------------------
# Caption sidecar write-back
# ---------------------------------------------------------------------------


def test_writeback_ignores_fabricated_existing_path(tmp_path):
    image_root = str(tmp_path / "library")
    os.makedirs(image_root)
    image = os.path.join(image_root, "img.png")
    # A tags_file column pointing anywhere else must not become a write target;
    # the suffix-derived sidecar path is used instead.
    assert writeback_path(
        image, SIDECAR_TYPE_TAGS, "_tags.txt", str(tmp_path / "authorized_keys")
    ) == os.path.join(image_root, "img_tags.txt")


def test_writeback_honours_a_legitimate_existing_path(tmp_path):
    image_root = str(tmp_path / "library")
    os.makedirs(image_root)
    image = os.path.join(image_root, "img.png")
    recorded = os.path.join(image_root, "img_tags.txt")
    assert writeback_path(image, SIDECAR_TYPE_TAGS, None, recorded) == recorded


# ---------------------------------------------------------------------------
# In-place rotate - the first sink that overwrites an ORIGINAL file (#950)
# ---------------------------------------------------------------------------


def _add_picture(server, file_path: str, reference_folder_id=None, fmt=None) -> int:
    def _do(session):
        pic = Picture(
            file_path=file_path, reference_folder_id=reference_folder_id, format=fmt
        )
        session.add(pic)
        session.commit()
        return pic.id

    return server.vault.db.run_task(_do)


def _rotate_in_session(
    server, picture_id: int, orientation: int, image_root: str | None = None
) -> bool:
    def _do(session):
        turned = apply_orientation(
            session,
            picture_id,
            orientation,
            image_root=image_root or server.vault.image_root,
        )
        session.commit()
        return turned

    return server.vault.db.run_task(_do)


@pytest.mark.parametrize("escape", ["absolute", "dot-dot"])
def test_rotate_refuses_to_overwrite_a_file_outside_the_vault_root(
    server, tmp_path, escape
):
    """`Picture.file_path` is a database value, and rotate WRITES to it.

    `resolve_picture_path` hands an absolute path straight back and joins a
    relative one without normalising, so a wrong row - a faulty import, an
    edited DB - resolves wherever it says. Every sibling destructive sink checks
    containment first; this one overwrites the user's original bytes, so it is
    the last place that should take the row's word for it.
    """
    victim = tmp_path / "outside" / "not-in-the-library.png"
    _write_png(str(victim))
    untouched = victim.read_bytes()

    stored = (
        str(victim)
        if escape == "absolute"
        else os.path.relpath(str(victim), server.vault.image_root)
    )
    picture_id = _add_picture(server, stored)

    assert _rotate_in_session(server, picture_id, 6) is False
    assert victim.read_bytes() == untouched
    assert read_orientation(str(victim)) == 1


def test_rotate_still_turns_an_ordinary_in_root_picture(server):
    """Over-blocking regression: the containment check must not refuse the
    normal case, which is every picture in the library."""
    in_root = os.path.join(server.vault.image_root, "rotatable.png")
    _write_png(in_root)
    picture_id = _add_picture(server, "rotatable.png")

    assert _rotate_in_session(server, picture_id, 6) is True
    assert read_orientation(in_root) == 6


def test_rotate_refuses_a_reference_folder_file_at_the_sink(server, tmp_path):
    """Refused in the applier, not only in the route, so undo inherits it.

    A picture rotated while library-managed and later re-homed to a reference
    folder would otherwise have its external file rewritten by an undo.
    """
    ref_root = str(tmp_path / "external-refs")
    external = os.path.join(ref_root, "theirs.png")
    _write_png(external)
    folder_id = _add_reference_folder(server, ref_root)
    picture_id = _add_picture(server, external, reference_folder_id=folder_id)

    assert _rotate_in_session(server, picture_id, 6) is False
    assert read_orientation(external) == 1


def _cleanup(*paths) -> None:
    """Undo what a test left in the module-scoped vault: `clean_db` wipes rows,
    not files, and a symlink pointing out of the library must not outlive its
    test."""
    for path in paths:
        if not os.path.lexists(path):
            continue
        # Windows removes a directory symlink with rmdir; POSIX with unlink.
        if os.name == "nt" and os.path.islink(path) and os.path.isdir(path):
            os.rmdir(path)
        else:
            os.unlink(path)


def test_rotate_accepts_a_library_root_reached_through_a_symlink(server, tmp_path):
    """Over-blocking guard for the strict check, not a demonstration of it.

    `path_is_within` already accepted an aliased root, so this passes either
    way; it is here so that a future tightening cannot refuse every library
    whose folder is reached through a symlink without a test going red.
    """
    linked_root = tmp_path / "linked-root"
    try:
        linked_root.symlink_to(server.vault.image_root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")

    in_root = os.path.join(server.vault.image_root, "aliased.png")
    _write_png(in_root)
    picture_id = _add_picture(server, "aliased.png")
    try:
        assert _rotate_in_session(server, picture_id, 6, image_root=str(linked_root))
        assert read_orientation(in_root) == 6
    finally:
        _cleanup(in_root)


def test_rotate_refuses_a_symlink_inside_the_root_that_points_outside(server, tmp_path):
    """The topology `path_is_within` accepts on purpose and a write sink cannot.

    The harm is a read escape, not a write one: `os.replace` replaces a symlink
    rather than following it, so the outside file is never rewritten - but
    `read_orientation` follows it, and the rotate then lands a copy of that
    file's bytes inside the library under the link's name, carrying its mode and
    owner across. Asserting the link is still a link is what fails on the
    lexical check; the byte assertion holds either way and is kept as the
    statement of what must never become true.
    """
    victim = tmp_path / "outside" / "theirs.png"
    _write_png(str(victim))
    untouched = victim.read_bytes()

    link = os.path.join(server.vault.image_root, "looks-in-root.png")
    try:
        os.symlink(str(victim), link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    picture_id = _add_picture(server, "looks-in-root.png")

    try:
        turned = _rotate_in_session(server, picture_id, 6)
        assert os.path.islink(link), "the outside file was read into the library"
        assert victim.read_bytes() == untouched
        assert turned is False
    finally:
        _cleanup(link)


def test_rotate_declines_a_symlinked_subfolder_inside_the_root(server, tmp_path):
    """The deliberate cost of the strict check, pinned so it is not a surprise.

    Realpath containment cannot tell a planted link from photos legitimately
    kept on a second disk, so both are refused. Rotate declines the picture and
    logs why; nothing else about it changes. If this ever has to be relaxed,
    relax it here and not in `path_is_within`.
    """
    elsewhere = tmp_path / "second-disk"
    elsewhere.mkdir()
    _write_png(str(elsewhere / "beach.png"))

    linked_sub = os.path.join(server.vault.image_root, "2024")
    try:
        os.symlink(str(elsewhere), linked_sub, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    picture_id = _add_picture(server, os.path.join("2024", "beach.png"))

    try:
        assert _rotate_in_session(server, picture_id, 6) is False
        assert read_orientation(str(elsewhere / "beach.png")) == 1
    finally:
        _cleanup(linked_sub)


def _exported_members(client, **params) -> list[bytes]:
    started = client.get(f"{API_PREFIX}/pictures/export", params=params)
    assert started.status_code == 200, started.text
    task_id = started.json()["task_id"]
    for _ in range(150):
        status = client.get(
            f"{API_PREFIX}/pictures/export/status", params={"task_id": task_id}
        ).json()["status"]
        if status in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status == "completed", status
    got = client.get(f"{API_PREFIX}/pictures/export/download/{task_id}")
    assert got.status_code == 200, got.text
    with zipfile.ZipFile(io.BytesIO(got.content)) as archive:
        return sorted(
            archive.read(name)
            for name in archive.namelist()
            if not name.endswith(".txt")
        )


def test_a_reference_picture_linked_into_system_or_pixlstash_data_is_not_sent(
    server, tmp_path
):
    """A reference folder's file swapped for a link after the scan.

    Refused for the owner, a READ token and a share link, and left out of the
    export, when the link leads into a blocklisted directory or into the
    library folder or config folder (``vault.db``, ``hub.db``). A plain picture
    and one linked to an ordinary file elsewhere are still sent.
    """
    if not os.path.isfile("/etc/passwd"):
        pytest.skip("no /etc/passwd on this platform")
    folder = tmp_path / "refs"
    elsewhere = tmp_path / "elsewhere" / "pic.png"
    _write_png(str(elsewhere))
    targets = {
        "system": "/etc/passwd",
        "vault_db": os.path.join(server.vault.image_root, "vault.db"),
        "hub_db": os.path.join(os.path.dirname(server.server_config_path), "hub.db"),
        "linked": str(elsewhere),
        "plain": None,
    }
    folder_id = _add_reference_folder(server, str(folder))
    ids = {}
    for name, target in targets.items():
        path = folder / f"{name}.png"
        if target is None:
            _write_png(str(path))
        else:
            os.makedirs(folder, exist_ok=True)
            try:
                os.symlink(target, path)
            except (OSError, NotImplementedError):
                pytest.skip("symlinks are not available here")

        def _do(session, path=str(path)):
            pic = Picture(file_path=path, reference_folder_id=folder_id, format="png")
            session.add(pic)
            session.commit()
            return pic.id

        ids[name] = server.vault.db.run_task(_do)

    owner = TestClient(server.api)
    login = owner.post(
        "/login", json={"username": "testuser", "password": "testpassword"}
    )
    assert login.status_code == 200, login.text
    clients = {
        "owner": owner,
        "read": bearer_client(server, mint_read_token(owner, "read", watermark=False)),
    }
    anonymous = TestClient(server.api)
    served = {}
    for name, pid in ids.items():
        for who, client in clients.items():
            got = client.get(f"{API_PREFIX}/pictures/{pid}.png")
            served[(who, name)] = got.status_code
        share = mint_read_token(
            owner, "share", resource_type="picture", resource_id=pid, watermark=False
        )
        served[("share", name)] = anonymous.get(
            f"http://testserver/share/{share}.png"
        ).status_code

    sent = {"linked", "plain"}
    assert served == {
        (who, name): 200 if name in sent else 404
        for name in targets
        for who in ("owner", "read", "share")
    }
    assert _exported_members(owner) == sorted(
        [elsewhere.read_bytes(), (folder / "plain.png").read_bytes()]
    )


def _owner(server) -> TestClient:
    owner = TestClient(server.api)
    login = owner.post(
        "/login", json={"username": "testuser", "password": "testpassword"}
    )
    assert login.status_code == 200, login.text
    return owner


def _swap_after_check(monkeypatch, module, swaps: dict) -> None:
    """Swap each stored path in *swaps* for a link to its target, once, right
    after ``module``'s ``picture_file_to_send`` passed it: a writer of the
    reference folder racing the read."""
    check = module.picture_file_to_send

    def checked_then_swapped(srv, stored_path, stored_format):
        sendable = check(srv, stored_path, stored_format)
        target = swaps.pop(stored_path, None)
        if target is not None:
            os.unlink(stored_path)
            os.symlink(target, stored_path)
        return sendable

    monkeypatch.setattr(module, "picture_file_to_send", checked_then_swapped)


@pytest.mark.parametrize(
    "ext, params",
    [
        ("gif", {}),
        ("png", {"keep_generation_data": "true"}),
        ("png", {"resolution": "half"}),
    ],
)
def test_an_export_reads_only_the_file_that_passed_the_check(
    server, tmp_path, monkeypatch, ext, params
):
    """A reference picture swapped for a link to ``vault.db`` after its check.

    Left out of the ZIP whether it would be copied as it is (a GIF, or "Keep
    the workflow" on) or resized; the picture beside it is still exported.
    """
    folder = tmp_path / "refs"
    folder_id = _add_reference_folder(server, str(folder))
    for name in ("swapped", "kept"):
        _write_png(str(folder / f"{name}.png"))
        if ext != "png":
            Image.open(folder / f"{name}.png").save(folder / f"{name}.{ext}")
        _add_picture(server, str(folder / f"{name}.{ext}"), folder_id)
    vault_db = os.path.join(server.vault.image_root, "vault.db")
    _swap_after_check(
        monkeypatch, export_utils, {str(folder / f"swapped.{ext}"): vault_db}
    )

    members = _exported_members(_owner(server), **params)

    assert [m for m in members if m.startswith(b"SQLite format 3")] == []
    assert len(members) == 1
    Image.open(io.BytesIO(members[0])).verify()


def test_an_export_at_a_smaller_size_leaves_out_a_picture_pil_cannot_identify(
    server, tmp_path
):
    """A ``.png`` whose bytes open as a PNG and then are not one: a resized
    export that keeps the workflow (so nothing strips the file) leaves it out
    rather than copying its bytes as they are."""
    folder = tmp_path / "refs"
    folder_id = _add_reference_folder(server, str(folder))
    _write_png(str(folder / "kept.png"))
    (folder / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"not a PNG" * 8)
    for name in ("kept", "broken"):
        _add_picture(server, str(folder / f"{name}.png"), folder_id, "PNG")

    members = _exported_members(
        _owner(server), resolution="half", keep_generation_data="true"
    )

    assert len(members) == 1
    Image.open(io.BytesIO(members[0])).verify()


def test_a_picture_re_encoded_to_be_served_is_read_from_the_file_that_passed_the_check(
    server, tmp_path, monkeypatch
):
    """Swapped, after its check, for a link to a picture in the library folder.

    A watermarked READ token and a watermarked share link re-encode the
    picture rather than send its file; neither sends the library's picture,
    and the picture nobody swapped is still sent to both.
    """
    private = os.path.join(server.vault.image_root, "private.png")
    _write_png(private)
    folder = tmp_path / "refs"
    folder_id = _add_reference_folder(server, str(folder))
    ids = {}
    for name in ("read", "share", "kept"):
        _write_png(str(folder / f"{name}.png"))
        ids[name] = _add_picture(server, str(folder / f"{name}.png"), folder_id, "PNG")
    owner = _owner(server)
    reader = bearer_client(server, mint_read_token(owner, "read", watermark=True))

    def shared(pid):
        share = mint_read_token(
            owner, "share", resource_type="picture", resource_id=pid, watermark=True
        )
        return TestClient(server.api).get(f"http://testserver/share/{share}.png")

    _swap_after_check(monkeypatch, _serving, {str(folder / "read.png"): private})
    _swap_after_check(monkeypatch, share_routes, {str(folder / "share.png"): private})
    try:
        assert reader.get(f"{API_PREFIX}/pictures/{ids['read']}.png").status_code == 500
        assert shared(ids["share"]).status_code == 500
        assert reader.get(f"{API_PREFIX}/pictures/{ids['kept']}.png").status_code == 200
        assert shared(ids["kept"]).status_code == 200
    finally:
        os.remove(private)


def test_a_reference_picture_that_does_not_hold_its_format_is_not_sent(
    server, tmp_path
):
    """A reference folder's ``.png`` that is no PNG: a link to a key outside
    every refused folder, or a hard link to ``vault.db``, which the folder
    check cannot tell from the folder's own file. Refused for the owner, a
    READ token and a share link, and left out of the export; a genuine PNG
    beside them is sent.
    """
    folder = tmp_path / "refs"
    _write_png(str(folder / "plain.png"))
    key = tmp_path / "ssl" / "key.pem"
    key.parent.mkdir()
    key.write_bytes(b"-----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY-----\n")
    try:
        os.symlink(key, folder / "key.png")
        os.link(os.path.join(server.vault.image_root, "vault.db"), folder / "vault.png")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks or hard links are not available here")
    folder_id = _add_reference_folder(server, str(folder))
    ids = {
        name: _add_picture(server, str(folder / f"{name}.png"), folder_id, "PNG")
        for name in ("plain", "key", "vault")
    }

    owner = _owner(server)
    reader = bearer_client(server, mint_read_token(owner, "read", watermark=False))
    anonymous = TestClient(server.api)
    served = {}
    for name, pid in ids.items():
        share = mint_read_token(
            owner, "share", resource_type="picture", resource_id=pid, watermark=False
        )
        served[name] = (
            owner.get(f"{API_PREFIX}/pictures/{pid}.png").status_code,
            reader.get(f"{API_PREFIX}/pictures/{pid}.png").status_code,
            anonymous.get(f"http://testserver/share/{share}.png").status_code,
        )

    assert served == {"plain": (200, 200, 200), "key": (404,) * 3, "vault": (404,) * 3}
    assert _exported_members(owner, keep_generation_data="true") == [
        (folder / "plain.png").read_bytes()
    ]


def test_share_and_edit_copies_hand_over_only_a_reference_picture_that_is_sent(
    server, tmp_path, monkeypatch
):
    """POST /pictures/share-copies, copying or hard-linking, and POST /open-with
    hand over none of these reference pictures: one linked to a key, one
    hard-linked to ``vault.db``, and one swapped for a link to ``vault.db``
    after its check. The genuine picture beside them is handed over."""
    folder = tmp_path / "refs"
    _write_png(str(folder / "plain.png"))
    key = tmp_path / "ssl" / "key.pem"
    key.parent.mkdir()
    key.write_bytes(b"-----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY-----\n")
    vault_db = os.path.join(server.vault.image_root, "vault.db")
    try:
        os.symlink(key, folder / "key.png")
        os.link(vault_db, folder / "vault.png")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks or hard links are not available here")
    folder_id = _add_reference_folder(server, str(folder))
    ids = {
        name: _add_picture(server, str(folder / f"{name}.png"), folder_id, "PNG")
        for name in ("plain", "key", "vault", "swapped")
    }
    swapped = str(folder / "swapped.png")

    def swap_after_check(module):
        if os.path.islink(swapped):
            os.unlink(swapped)
        _write_png(swapped)
        _swap_after_check(monkeypatch, module, {swapped: vault_db})

    owner = _owner(server)
    for options in ({}, {"link_originals": True}):
        swap_after_check(_export)
        got = owner.post(
            f"{API_PREFIX}/pictures/share-copies",
            json={"picture_ids": list(ids.values()), **options},
        )

        assert got.status_code == 200, got.text
        body = got.json()
        assert [entry["picture_id"] for entry in body["files"]] == [ids["plain"]]
        assert body["skipped"] == [
            {"picture_id": ids["key"], "reason": "missing"},
            {"picture_id": ids["vault"], "reason": "missing"},
            {"picture_id": ids["swapped"], "reason": "unreadable"},
        ]
        with Image.open(body["files"][0]["path"]) as copy:
            copy.verify()

    app = open_with.OpenWithApp(id="editor.desktop", name="Editor", launch="")
    launched = []
    monkeypatch.setattr(open_with, "list_apps", lambda path: [app])
    monkeypatch.setattr(open_with, "launch", lambda app, path: launched.append(path))
    opened = {}
    for name, pid in ids.items():
        swap_after_check(pictures_misc)
        opened[name] = owner.post(
            f"{API_PREFIX}/open-with", json={"picture_id": pid, "app_id": app.id}
        ).status_code

    assert opened == {"plain": 200, "key": 404, "vault": 404, "swapped": 404}
    (copy_path,) = launched
    with Image.open(copy_path) as copy:
        copy.verify()


def test_a_reference_video_stored_with_no_format_is_served_by_its_extension(
    server, tmp_path
):
    """A scan stores a reference video with no format until the quality task
    reads it, and the grid asks for it by its extension meanwhile; a share
    link carries the file's extension too. Its extension is what it is held
    to: the same clip asked for as a PNG is not."""
    folder = tmp_path / "refs"
    folder.mkdir()
    clip = folder / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 5, (16, 16))
    for _ in range(3):
        writer.write(np.zeros((16, 16, 3), np.uint8))
    writer.release()
    pic_id = _add_picture(server, str(clip), _add_reference_folder(server, str(folder)))
    owner = _owner(server)
    share = mint_read_token(
        owner, "share", resource_type="picture", resource_id=pic_id, watermark=False
    )
    anonymous = TestClient(server.api)

    served = owner.get(f"/pictures/{pic_id}.mp4")
    as_png = owner.get(f"/pictures/{pic_id}.png")
    shared = anonymous.get(f"http://testserver/share/{share}.mp4")
    shared_as_png = anonymous.get(f"http://testserver/share/{share}.png")

    assert (served.status_code, served.content) == (200, clip.read_bytes())
    assert as_png.status_code == 400
    assert (shared.status_code, shared.content) == (200, clip.read_bytes())
    assert shared_as_png.status_code == 404


def test_an_unchanged_original_is_answered_304_for_the_owner_and_a_share_link(
    server, tmp_path
):
    """Both routes tell the browser to revalidate on every open, so a matching
    If-None-Match is answered with an empty 304 that carries the validator and
    policy again; any other validator still gets the whole file, and a revoked
    link gets nothing, validator or not."""
    folder = tmp_path / "refs"
    picture = folder / "plain.png"
    _write_png(str(picture))
    pic_id = _add_picture(
        server, str(picture), _add_reference_folder(server, str(folder))
    )
    owner = _owner(server)
    share = mint_read_token(
        owner, "share", resource_type="picture", resource_id=pic_id, watermark=False
    )
    anonymous = TestClient(server.api)
    shared = f"http://testserver/share/{share}.png"

    for client, url in ((owner, f"/pictures/{pic_id}.png"), (anonymous, shared)):
        first = client.get(url)
        assert (first.status_code, first.content) == (200, picture.read_bytes())
        etag, policy = first.headers["etag"], first.headers["cache-control"]

        again = client.get(url, headers={"If-None-Match": etag})
        assert (again.status_code, again.content) == (304, b""), url
        assert (again.headers["etag"], again.headers["cache-control"]) == (
            etag,
            policy,
        )

        stale = client.get(url, headers={"If-None-Match": 'W/"0-0"'})
        assert (stale.status_code, stale.content) == (200, picture.read_bytes())

    revoked = owner.delete(
        f"{API_PREFIX}/users/me/tokens/by-resource",
        params={"resource_type": "picture", "resource_id": pic_id},
    )
    assert revoked.status_code == 200, revoked.text
    assert anonymous.get(shared, headers={"If-None-Match": etag}).status_code == 404


def test_an_original_named_outside_latin_1_is_served_with_its_name(server, tmp_path):
    """Header values are Latin-1, so the suggested name is sent percent-encoded
    as ``filename*`` instead of failing the response."""
    folder = tmp_path / "refs"
    picture = folder / "写真.png"
    _write_png(str(picture))
    pic_id = _add_picture(
        server, str(picture), _add_reference_folder(server, str(folder))
    )

    def _name(session):
        pic = session.get(Picture, pic_id)
        pic.original_file_name = picture.name
        session.add(pic)
        session.commit()

    server.vault.db.run_task(_name)

    served = _owner(server).get(f"/pictures/{pic_id}.png")
    assert (served.status_code, served.content) == (200, picture.read_bytes())
    assert served.headers["content-disposition"] == (
        "inline; filename*=utf-8''%E5%86%99%E7%9C%9F.png"
    )


def test_a_converted_original_is_answered_304_until_its_rendering_changes(
    server, tmp_path
):
    """A HEIC is converted to JPEG on every request, so a matching
    If-None-Match is answered 304 on both routes; any other validator still
    gets the converted file. A recorded turn changes what is sent without
    changing the file, so it changes the validator too."""
    folder = tmp_path / "refs"
    folder.mkdir()
    folder_id = _add_reference_folder(server, str(folder))
    heic = folder / "phone.heic"
    Image.new("RGB", (16, 8), (200, 30, 30)).save(heic, format="HEIF")
    heic_id = _add_picture(server, str(heic), folder_id, "HEIF")
    owner = _owner(server)
    share = mint_read_token(
        owner, "share", resource_type="picture", resource_id=heic_id, watermark=False
    )
    anonymous = TestClient(server.api)

    for client, url in (
        (owner, f"/pictures/{heic_id}.heif"),
        (anonymous, f"http://testserver/share/{share}.heif"),
    ):
        first = client.get(url)
        assert (first.status_code, first.headers["content-type"]) == (
            200,
            "image/jpeg",
        ), url
        etag, policy = first.headers["etag"], first.headers["cache-control"]

        again = client.get(url, headers={"If-None-Match": etag})
        assert (again.status_code, again.content) == (304, b""), url
        assert (again.headers["etag"], again.headers["cache-control"]) == (
            etag,
            policy,
        )

        stale = client.get(url, headers={"If-None-Match": 'W/"0-0"'})
        assert (stale.status_code, stale.content) == (200, first.content), url

    # Stored on its side, with no turn recorded yet: sent as stored.
    png = folder / "sideways.png"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (16, 8), (200, 30, 30)).save(png, format="PNG", exif=exif)
    png_id = _add_picture(server, str(png), folder_id, "PNG")
    unturned = owner.get(f"/pictures/{png_id}.png")
    assert unturned.status_code == 200, unturned.text

    def _record_turn(session):
        session.get(Picture, png_id).orientation = 6
        session.commit()

    server.vault.db.run_task(_record_turn)
    turned = owner.get(
        f"/pictures/{png_id}.png", headers={"If-None-Match": unturned.headers["etag"]}
    )
    assert turned.status_code == 200
    assert turned.headers["etag"] != unturned.headers["etag"]
    assert Image.open(io.BytesIO(turned.content)).size == (8, 16)
    unchanged = owner.get(
        f"/pictures/{png_id}.png", headers={"If-None-Match": turned.headers["etag"]}
    )
    assert unchanged.status_code == 304


def test_a_share_link_sends_a_picture_stored_on_its_side_upright(server, tmp_path):
    """A browser turns only a JPEG by its tag, so a share link sends any other
    picture with a recorded turn already turned, watermarked or not, and a PNG
    keeps the text it was sent with as stored."""
    folder = tmp_path / "refs"
    folder.mkdir()
    png = folder / "sideways.png"
    exif = Image.Exif()
    exif[0x0112] = 6
    text = PngImagePlugin.PngInfo()
    text.add_text("workflow", "{}")
    Image.new("RGB", (16, 8), (200, 30, 30)).save(
        png, format="PNG", exif=exif, pnginfo=text
    )
    pic_id = _add_picture(
        server, str(png), _add_reference_folder(server, str(folder)), "PNG"
    )

    def _record_turn(session):
        session.get(Picture, pic_id).orientation = 6
        session.commit()

    server.vault.db.run_task(_record_turn)
    owner = _owner(server)
    anonymous = TestClient(server.api)
    for watermark in (False, True):
        share = mint_read_token(
            owner,
            "share",
            resource_type="picture",
            resource_id=pic_id,
            watermark=watermark,
        )
        sent = anonymous.get(f"http://testserver/share/{share}.png")
        assert sent.status_code == 200, sent.text
        image = Image.open(io.BytesIO(sent.content))
        assert image.size == (8, 16), watermark
        if not watermark:
            assert image.info.get("workflow") == "{}"


def test_a_watermark_read_token_shows_the_watermark_the_owner_has_now(server):
    """A watermarked render is kept beside the original, and the owner can
    replace the watermark without touching the picture, so the next request
    is drawn with the new one."""
    name = "marked-by-the-owner.png"
    path = os.path.join(server.vault.image_root, name)
    Image.new("RGB", (256, 256), (255, 255, 255)).save(path, format="PNG")
    pid = _add_picture(server, name, fmt="PNG")
    owner = _owner(server)
    reader = bearer_client(server, mint_read_token(owner, "read", watermark=True))

    def _corner_with(colour):
        mark = io.BytesIO()
        Image.new("RGB", (64, 64), colour).save(mark, format="PNG")
        uploaded = owner.post(
            f"{API_PREFIX}/users/me/watermark",
            files={"file": ("mark.png", mark.getvalue(), "image/png")},
        )
        assert uploaded.status_code == 200, uploaded.text
        sent = reader.get(f"{API_PREFIX}/pictures/{pid}.png")
        assert sent.status_code == 200, sent.text
        # The watermark sits in the bottom-right corner.
        return Image.open(io.BytesIO(sent.content)).convert("RGB").getpixel((208, 208))

    try:
        red, _, blue = _corner_with((255, 0, 0))
        assert red > 200 and blue < 100, (red, blue)
        red, _, blue = _corner_with((0, 0, 255))
        assert blue > 200 and red < 100, (red, blue)
    finally:
        assert owner.delete(f"{API_PREFIX}/users/me/watermark").status_code == 200
        stem = os.path.splitext(path)[0]
        for written in glob.glob(f"{glob.escape(stem)}*"):
            os.remove(written)


def test_an_unchanged_thumbnail_is_answered_304_once_its_hour_is_up(server, tmp_path):
    """A thumbnail may be reused for an hour and is then revalidated, so a
    matching If-None-Match, from the response that built the bitmap or one
    that read it back, is answered with an empty 304 that carries the
    validator and policy again; any other validator gets the bitmap."""
    folder = tmp_path / "refs"
    picture = folder / "thumbed.png"
    _write_png(str(picture))
    pid = _add_picture(server, str(picture), _add_reference_folder(server, str(folder)))
    owner = _owner(server)
    url = f"{API_PREFIX}/pictures/thumbnails/{pid}.webp"

    for first in (owner.get(url), owner.get(url)):
        assert first.status_code == 200, first.text
        etag, policy = first.headers["etag"], first.headers["cache-control"]
        assert policy == "private, max-age=3600, must-revalidate"

        again = owner.get(url, headers={"If-None-Match": etag})
        assert (again.status_code, again.content) == (304, b"")
        assert (again.headers["etag"], again.headers["cache-control"]) == (
            etag,
            policy,
        )

        stale = owner.get(url, headers={"If-None-Match": 'W/"0-0"'})
        assert (stale.status_code, stale.content) == (200, first.content)


def test_a_reference_picture_of_every_imported_format_is_still_sent(server, tmp_path):
    """A genuine file of each format a picture is imported as, stored as the
    import stores it: an image under the name Pillow gives it, a reference
    video with no format, so that its extension is what it is held to. Every
    one is exported as it is."""
    folder = tmp_path / "refs"
    folder.mkdir()
    folder_id = _add_reference_folder(server, str(folder))
    frame = Image.new("RGB", (16, 16), (200, 30, 30))
    stored = []
    for fmt, name, extra in [
        ("PNG", "picture.png", {}),
        ("JPEG", "picture.jpg", {}),
        ("MPO", "pair.jpg", {"save_all": True, "append_images": [frame]}),
        ("GIF", "picture.gif", {}),
        ("WEBP", "picture.webp", {}),
        ("BMP", "picture.bmp", {}),
        ("TIFF", "picture.tif", {}),
        ("HEIF", "picture.heic", {}),
        ("AVIF", "picture.avif", {}),
    ]:
        frame.save(folder / name, format=fmt, **extra)
        with Image.open(folder / name) as image:
            stored.append(image.format)
        _add_picture(server, str(folder / name), folder_id, stored[-1])
    for name, codec in [
        ("clip.mp4", "mp4v"),
        ("clip.mov", "mp4v"),
        ("clip.avi", "MJPG"),
        ("clip.mkv", "MJPG"),
        ("clip.webm", "VP80"),
    ]:
        writer = cv2.VideoWriter(
            str(folder / name), cv2.VideoWriter_fourcc(*codec), 5, (16, 16)
        )
        for _ in range(3):
            writer.write(np.zeros((16, 16, 3), np.uint8))
        writer.release()
        _add_picture(server, str(folder / name), folder_id)
    assert sorted(stored) == [
        "AVIF",
        "BMP",
        "GIF",
        "HEIF",
        "JPEG",
        "MPO",
        "PNG",
        "TIFF",
        "WEBP",
    ]

    members = _exported_members(_owner(server), keep_generation_data="true")

    assert members == sorted(path.read_bytes() for path in folder.iterdir())


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_thumbnail_is_not_built_from_a_named_pipe_put_in_for_a_reference_picture(
    server, tmp_path
):
    """Opening a named pipe to read waits for a writer, so whoever can write
    the reference folder would hold a thumbnail worker for as long as they
    liked, from any view of the picture. The build refuses it unread; the
    picture it replaced had its thumbnail built."""
    folder = tmp_path / "refs"
    path = folder / "pic.png"
    _write_png(str(path))
    pid = _add_picture(server, str(path), _add_reference_folder(server, str(folder)))
    owner = _owner(server)
    url = f"{API_PREFIX}/pictures/thumbnails/{pid}.webp"
    assert owner.get(url).status_code == 200

    path.unlink()
    with named_pipe(str(path)) as freed:
        # Newer than the thumbnail, so the thumbnail is stale and is rebuilt.
        later = time.time() + 30
        os.utime(path, (later, later))
        reader = bearer_client(server, mint_read_token(owner, "read", watermark=False))
        status = reader.get(url).status_code

    assert (status, freed) == (404, [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_person_thumbnail_is_not_cropped_from_a_named_pipe(server, tmp_path):
    """The same wait, on the route that crops a person's thumbnail from the
    picture holding their face."""
    folder = tmp_path / "refs"
    folder.mkdir()
    path = folder / "face.png"
    pid = _add_picture(server, str(path), _add_reference_folder(server, str(folder)))
    owner = _owner(server)
    person = owner.post(f"{API_PREFIX}/characters", json={"name": "Pipe"})
    char_id = person.json()["character"]["id"]

    def add_face(session):
        session.add(Face(picture_id=pid, character_id=char_id, bbox=[0, 0, 8, 8]))
        session.commit()

    server.vault.db.run_task(add_face)

    with named_pipe(str(path)) as freed:
        status = owner.get(f"{API_PREFIX}/characters/{char_id}/thumbnail").status_code

    assert (status, freed) == (404, [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_picture_info_panel_does_not_read_a_named_pipe(server, tmp_path):
    """The picture's info, open to any READ or share token, reads the file's
    embedded metadata and frame count: a named pipe put in for a reference
    picture or video is not opened, and the picture it replaced had both
    read."""
    folder = tmp_path / "refs"
    folder.mkdir()
    path = folder / "pic.png"
    text = PngImagePlugin.PngInfo()
    text.add_text("prompt", "a lighthouse at dusk")
    Image.new("RGB", (8, 8), (200, 30, 30)).save(path, format="PNG", pnginfo=text)
    video = folder / "clip.mp4"
    folder_id = _add_reference_folder(server, str(folder))
    pid = _add_picture(server, str(path), folder_id)
    vid = _add_picture(server, str(video), folder_id)
    owner = _owner(server)
    info = owner.get(f"{API_PREFIX}/pictures/{pid}/metadata").json()
    assert (info["frame_count"], info["metadata"]["png"]["prompt"]) == (
        1,
        "a lighthouse at dusk",
    )

    path.unlink()
    reader = bearer_client(server, mint_read_token(owner, "read", watermark=False))
    with named_pipe(str(path)) as freed, named_pipe(str(video)) as freed_video:
        # Newer than the read above, which is cached by modification time.
        later = time.time() + 30
        os.utime(path, (later, later))
        statuses = [
            reader.get(f"{API_PREFIX}/pictures/{pic_id}/metadata").status_code
            for pic_id in (pid, vid)
        ]

    assert (statuses, freed, freed_video) == ([200, 200], [], [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_set_thumbnail_is_not_built_from_a_named_pipe(server, tmp_path):
    """A token shared for a set reads the set's thumbnail, built from its top
    pictures: a named pipe put in for one is not opened, and the picture it
    replaced was drawn into the thumbnail."""
    folder = tmp_path / "refs"
    path = folder / "pic.png"
    _write_png(str(path))
    pid = _add_picture(server, str(path), _add_reference_folder(server, str(folder)))
    owner = _owner(server)
    made = owner.post(f"{API_PREFIX}/picture_sets", json={"name": "Fan"})
    set_id = made.json()["picture_set"]["id"]
    added = owner.post(f"{API_PREFIX}/picture_sets/{set_id}/members/{pid}")
    assert added.status_code == 200, added.text
    url = f"{API_PREFIX}/picture_sets/{set_id}/thumbnail"
    fan = Image.open(io.BytesIO(owner.get(url).content)).convert("RGB")
    assert (200, 30, 30) in set(fan.getdata())

    cache = os.path.join(server.vault.image_root, "tmp", "set_thumbnails")
    os.remove(os.path.join(cache, f"picture_set_{set_id}.png"))
    path.unlink()
    token = mint_read_token(
        owner, "set", resource_type="picture_set", resource_id=set_id
    )
    with named_pipe(str(path)) as freed:
        status = bearer_client(server, token).get(url).status_code

    assert (status, freed) == (200, [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_an_anomaly_region_is_not_read_from_a_named_pipe_put_in_after_the_check(
    server, tmp_path, monkeypatch
):
    """The anomaly route checks that the picture is a file, then reads it: a
    named pipe put in between is not opened, and the picture still is read."""
    from pixlstash.routes.pictures import _anomaly
    from tests.test_anomaly_region_scope import _FakeEngine

    folder = tmp_path / "refs"
    path = folder / "pic.png"
    _write_png(str(path))
    pid = _add_picture(server, str(path), _add_reference_folder(server, str(folder)))
    monkeypatch.setattr(server.vault, "_engine", _FakeEngine())
    # This module's server runs no workers: the localising task runs inline.
    inline = SimpleNamespace(submit_and_wait=lambda task, _timeout: task._run_task())
    monkeypatch.setattr(server.vault, "_task_runner", inline)
    url = f"{API_PREFIX}/pictures/{pid}/anomaly_region"
    params = {"tag": "malformed hand"}
    owner = _owner(server)
    _anomaly._anomaly_region_cache.clear()
    answer = owner.get(url, params=params)
    assert answer.status_code == 200, answer.text
    assert answer.json()["diffuse"] is False, answer.text
    _anomaly._anomaly_region_cache.clear()

    pipes = contextlib.ExitStack()
    freed = []
    is_file = os.path.isfile

    def checked_then_piped(candidate):
        found = is_file(candidate)
        if candidate == str(path) and not freed:
            os.unlink(candidate)
            freed.append(pipes.enter_context(named_pipe(candidate)))
        return found

    monkeypatch.setattr(_anomaly.os.path, "isfile", checked_then_piped)
    reader = TestClient(server.api, raise_server_exceptions=False)
    token = mint_read_token(owner, "read", watermark=False)
    reader.headers.update({"Authorization": f"Bearer {token}"})
    with pipes:
        status = reader.get(url, params=params).status_code

    assert freed == [[]] and status != 200, (freed, status)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_picture_is_not_hashed_from_a_named_pipe(server, tmp_path):
    """The fingerprint backfill hashes each picture's file in the background,
    and an import hashes a file in full to tell it from a duplicate: a named
    pipe put in for a reference picture is not opened by either, and the
    picture beside it is still hashed."""
    folder = tmp_path / "refs"
    kept = folder / "kept.png"
    _write_png(str(kept))
    piped = folder / "piped.png"
    folder_id = _add_reference_folder(server, str(folder))
    ids = [_add_picture(server, str(path), folder_id) for path in (kept, piped)]
    pictures = server.vault.db.run_task(
        lambda session: session.exec(select(Picture).where(Picture.id.in_(ids))).all()
    )

    with named_pipe(str(piped)) as freed:
        backfill = PixelShaTask(server.vault.db, pictures)._run_task()
        with pytest.raises(OSError):
            ImageUtils.calculate_full_hash_from_file_path(str(piped))

    hashed = [picture_id for _, picture_id, _, _ in backfill["changed"]]
    assert (hashed, backfill["deferred"], freed) == ([ids[0]], [ids[1]], [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_picture_date_or_likeness_hash_is_not_read_from_a_named_pipe(
    server, tmp_path
):
    """The likeness stage reads a picture's date and perceptual hash from its
    file when the row has none, in the background: a named pipe put in for a
    reference picture or video is not opened, and the picture beside them is
    still read."""
    folder = tmp_path / "refs"
    kept = folder / "kept.png"
    _write_png(str(kept))
    paths = (kept, folder / "piped.png", folder / "piped.mp4")
    folder_id = _add_reference_folder(server, str(folder))
    ids = [_add_picture(server, str(path), folder_id) for path in paths]

    with named_pipe(str(paths[1])) as freed, named_pipe(str(paths[2])) as freed_video:
        _, updates = server.vault.db.run_immediate_read_task(
            LikenessParameterUtils.fetch_picture_params_for_ids,
            ids,
            server.vault.image_root,
        )

    hashed = [pid for pid in ids if "perceptual_hash" in updates.get(pid, {})]
    assert (hashed, freed, freed_video) == ([ids[0]], [], [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_picture_is_not_described_or_read_from_a_named_pipe(tmp_path):
    """Florence-2 captions, detects objects in and reads the text of a picture
    by its path, and JoyCaption describes one, in the background: a named pipe
    put in for a picture is not opened by any of them, and the picture beside
    it is still described."""
    real = str(tmp_path / "real.png")
    _write_png(real)
    pipe = str(tmp_path / "piped.png")
    florence = Florence2Service(device="cpu")
    florence._model = object()
    florence._infer_single = lambda image: f"{image.size}"
    joycaption = JoyCaptionPlugin()
    joycaption._service = SimpleNamespace(
        generate_caption=lambda image, *_a: f"{image.size}"
    )

    with named_pipe(pipe) as freed:
        captions = [florence.generate_caption(path) for path in (pipe, real)]
        batches = [
            florence.generate_captions_batch([pipe]),
            florence.detect_objects([pipe]),
            florence.read_text([pipe]),
        ]
        described = joycaption.generate_descriptions([pipe, real], {})

    assert (captions, batches, described, freed) == (
        [None, "(8, 8)"],
        [{}, {}, {}],
        {pipe: None, real: "(8, 8)"},
        [],
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_named_pipe_put_in_after_the_check_is_not_decoded_for_a_new_picture(
    server, tmp_path, monkeypatch
):
    """The scan and an import hash a new file before they decode it, and the
    import's folder read checks that a sample is a file first: a named pipe
    put in after that is not opened, and the picture beside it is still
    decoded."""
    folder = tmp_path / "refs"
    kept = str(folder / "kept.png")
    _write_png(kept)
    pipe = str(folder / "piped.png")
    folder_id = _add_reference_folder(server, str(folder))
    scan = ReferenceFolderScanTask(server.vault.db, folder_id, str(folder), str(folder))
    # Each check passed on the file the pipe replaced.
    monkeypatch.setattr(ImageUtils, "calculate_hash_from_file_path", lambda _p: "sha")
    is_file = os.path.isfile
    monkeypatch.setattr(
        folder_structure_service.os.path,
        "isfile",
        lambda path: path == pipe or is_file(path),
    )

    with named_pipe(pipe) as freed:
        built = [
            scan._build_picture(pipe, "sha", folder_id),
            _build_managed_picture(pipe, "piped.png", str(folder)),
            scan._build_picture(kept, "sha", folder_id),
        ]
        sampled = [folder_structure_service._load_sample(p, True) for p in (pipe, kept)]

    sizes = [picture.width for picture in built]
    shapes = [None if bgr is None else bgr.shape for bgr, _ in sampled]
    assert (sizes, shapes, freed) == ([None, None, 8], [None, (8, 8, 3)], [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on Windows")
def test_a_named_pipe_put_in_after_the_check_is_not_read_as_a_caption(
    tmp_path, monkeypatch
):
    """The folder scan's caption sniff and the tag write-back's compare read
    each check that the caption is a file, then read it: a named pipe put in
    after that is not opened. The sniff finds no caption; the write-back
    replaces the pipe with the caption."""
    sniffed_pipe = str(tmp_path / "cat_tags.txt")
    written_pipe = str(tmp_path / "dog_tags.txt")
    is_file = os.path.isfile
    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda path: path in (sniffed_pipe, written_pipe) or is_file(path),
    )
    # What the compare read opened, taken before the rewrite replaces the pipe.
    compared = []
    mkstemp = tempfile.mkstemp

    def rewrite(*args, **kwargs):
        compared.append(list(written_freed))
        return mkstemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", rewrite)

    with named_pipe(sniffed_pipe) as sniffed_freed:
        sniffed = sniff_caption(sniffed_pipe)
    with named_pipe(written_pipe) as written_freed:
        written = write_sidecar(written_pipe, "dog")
        with open(written_pipe, encoding="utf-8") as handle:
            content = handle.read()

    assert (sniffed, sniffed_freed) == (None, [])
    assert (compared, written is not None, content) == ([[]], True, "dog")
