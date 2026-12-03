"""Shared route helpers. Import these instead of duplicating an inline guard."""

import json
import os
import stat
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import quote

import anyio
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from sqlmodel import Session, select

from pixlstash.db_models import (
    Character,
    CharacterProjectMember,
    Face,
    PictureSet,
    PictureSetMember,
    PictureSetProjectMember,
)
from pixlstash.pixl_logging import get_logger
from pixlstash.utils.image_processing.image_utils import ImageUtils
from pixlstash.utils.library_roots import library_folders
from pixlstash.utils.media_files import holds_format
from pixlstash.utils.path_utils import checked_opener, path_is_within, real_path
from pixlstash.utils.reference_folder_validator import validate_reference_folder_path

logger = get_logger(__name__)


def picture_referenced_by_project(
    session: Session,
    picture_id: int,
    project_id: int,
    *,
    exclude_character_id: int | None = None,
    exclude_set_id: int | None = None,
) -> bool:
    """Return True if a character or picture set still assigned to ``project_id``
    references ``picture_id``.

    Used when a character or picture set is moved out of a project to decide
    whether the picture's membership in the old project must be retained
    (another entity still anchors it there) or can be removed.  The entity being
    moved is excluded from the check via ``exclude_character_id`` /
    ``exclude_set_id`` so it does not count as a reason to keep the picture.

    Since issue #125 an entity may belong to several projects, so "still assigned
    to ``project_id``" is read from the ``CharacterProjectMember`` /
    ``PictureSetProjectMember`` join tables rather than the scalar primary-project
    FK. Reading the FK here would drop a picture out of a project that one of its
    entities is still (secondarily) a member of.
    """
    char_query = (
        select(Character.id)
        .join(Face, Face.character_id == Character.id)
        .join(
            CharacterProjectMember,
            CharacterProjectMember.character_id == Character.id,
        )
        .where(
            Face.picture_id == picture_id,
            CharacterProjectMember.project_id == project_id,
        )
    )
    if exclude_character_id is not None:
        char_query = char_query.where(Character.id != exclude_character_id)
    if session.exec(char_query).first() is not None:
        return True

    set_query = (
        select(PictureSet.id)
        .join(PictureSetMember, PictureSetMember.set_id == PictureSet.id)
        .join(
            PictureSetProjectMember,
            PictureSetProjectMember.set_id == PictureSet.id,
        )
        .where(
            PictureSetMember.picture_id == picture_id,
            PictureSetProjectMember.project_id == project_id,
        )
    )
    if exclude_set_id is not None:
        set_query = set_query.where(PictureSet.id != exclude_set_id)
    if session.exec(set_query).first() is not None:
        return True

    return False


def require_hub(
    server,
    detail: str = "No hub is attached, so this machine has no workflow library.",
):
    """The server's hub, or a 503 saying *detail*.

    A vault opened without a hub has no workflow library at all: a
    configuration state rather than a fault, so it is said instead of raising
    an AttributeError out of a read.
    """
    hub = getattr(server, "hub", None)
    if hub is None:
        raise HTTPException(status_code=503, detail=detail)
    return hub


async def read_json_object(request: Request) -> dict:
    """The request body as a JSON object, or a 422 saying why it is not one.

    For a handler that reads its body itself instead of declaring a model; a
    route whose body FastAPI parses answers the same two mistakes with 422.
    """
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=422, detail="The request body is not valid JSON."
        ) from exc
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=422, detail="The request body must be a JSON object."
        )
    return body


def regular_file_stat(path: str) -> os.stat_result | None:
    """The ``os.lstat`` of *path* when it is a regular file, else ``None``.

    A link at *path* is not a regular file here; pass the resolved path.
    """
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return info if stat.S_ISREG(info.st_mode) else None


def picture_file_to_send(
    server, stored_path: str, stored_format: str | None
) -> tuple[str, os.stat_result] | None:
    """The file a picture's stored path leads to, as ``(resolved, checked)``.

    *checked* is *resolved*'s :func:`regular_file_stat`. Send *resolved* with
    *checked* through :class:`CheckedFileResponse`, or read it only through
    ``open(resolved, "rb", opener=checked_opener(checked))``: opened again by
    name, it would follow a link swapped in since this check.

    ``None`` when no regular file is there, and when a reference picture (an
    absolute stored path) leads into a restricted system directory or into
    PixlStash's own data: a library folder, where ``vault.db`` lives, or the
    config folder beside ``hub.db``. A reference folder's files belong to
    whoever can write there, and any of them can become a link after the scan.
    A picture whose own folder is inside one of those is the owner's doing and
    is not refused. ``None`` too when a reference picture's first bytes are
    not a picture of *stored_format* (its ``format``; with none stored, its
    extension's): a hard link, or a link to a file outside every refused
    folder, can lead to any file.

    Raises:
        LibraryRootsUnavailable: The library folders could not be listed.
    """
    path = ImageUtils.resolve_picture_path(server.vault.image_root, stored_path)
    if not path:
        return None
    resolved = real_path(path)
    if os.path.isabs(stored_path):
        refusal = validate_reference_folder_path(resolved)
        if refusal is None:
            data_folders = [
                *library_folders(server.library_registry, server.vault),
                os.path.dirname(server.server_config_path),
            ]
            for folder in data_folders:
                if path_is_within(resolved, folder) and not path_is_within(
                    os.path.dirname(path), folder
                ):
                    refusal = f"it leads into PixlStash's own data in {folder}"
                    break
        if refusal:
            logger.warning("Refusing to send %s: %s", path, refusal)
            return None
    checked = regular_file_stat(resolved)
    if checked is None:
        return None
    if os.path.isabs(stored_path):
        expected = stored_format or os.path.splitext(stored_path)[1].lstrip(".")
        try:
            with open(resolved, "rb", opener=checked_opener(checked)) as source:
                head = source.read(16)
        except OSError as exc:
            logger.warning("Refusing to send %s: %s", path, exc)
            return None
        if not holds_format(head, expected):
            logger.warning(
                "Refusing to send %s: it does not hold a %s picture", path, expected
            )
            return None
    return resolved, checked


def content_disposition(disposition: str, filename: str) -> str:
    """A Content-Disposition value suggesting *filename* for a download.

    Header values are sent as Latin-1, so a name that URL quoting would change
    goes out percent-encoded as ``filename*``, as ``FileResponse`` does it.
    """
    quoted = quote(filename)
    if quoted != filename:
        return f"{disposition}; filename*=utf-8''{quoted}"
    return f'{disposition}; filename="{filename}"'


class CheckedFileResponse(FileResponse):
    """A ``FileResponse`` that sends only the file its ``stat_result`` describes.

    The route checks a path, takes its :func:`regular_file_stat` and passes it
    as ``stat_result``. The file is opened later, while the response is sent,
    through :func:`~pixlstash.utils.path_utils.checked_opener`, so a file
    swapped since the check ends the response before any byte of it.
    ``_open_file`` is Starlette's private opener, used on every send path
    uvicorn takes; the tests that swap the file at the open fail if it is not.
    """

    @asynccontextmanager
    async def _open_file(self) -> AsyncIterator:
        file = await anyio.open_file(
            self.path, mode="rb", opener=checked_opener(self.stat_result)
        )
        try:
            yield file
        finally:
            # As Starlette's opener: the close must finish even when the
            # transfer is cancelled.
            with anyio.CancelScope(shield=True):
                await file.aclose()
