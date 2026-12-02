from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session, delete, select

from pixlstash.auth import READ_SAFE_POST_MAX_IDS
from pixlstash.db_models import (
    Picture,
    Tag,
    TAG_SENTINEL_LIKE_PATTERN,
    TAG_SENTINEL_ESCAPE_CHAR,
    is_tag_sentinel,
)
from pixlstash.event_types import EventType
from pixlstash.pixl_logging import get_logger
from pixlstash.utils.quality.tag_exclusion import (
    TagExcludedError,
    is_excluded,
    normalise_tag,
    session_tag_exclusions,
)
from pixlstash.utils.service.caption_utils import (
    serialize_tag_objects,
    sync_picture_sidecar,
)
from pixlstash.utils.service.label_ledger import (
    NEG,
    POS,
    record_human_label_if_relevant,
)
from pixlstash.utils.service.smart_score_invalidation import (
    invalidate_on_anomaly_change,
)
from pixlstash.utils.service.tag_prediction_utils import (
    recompute_anomaly_tag_uncertainties,
    recompute_anomaly_tag_uncertainty,
)
from pixlstash.utils.service.filter_helpers import fetch_scope_allowed_picture_ids
from pixlstash.services import operation_log_service
from pixlstash.services.set_lock_service import (
    enforce_pictures_not_locked,
    locked_picture_ids,
)
from pixlstash.services.impossible_tag_clear_service import (
    VALID_FILTERS,
    clear_impossible_tags,
    restore_cleared_tags,
)
from pixlstash.utils.sql_chunking import in_json
from pixlstash.utils.sqlite_ints import SqliteInt, parse_sqlite_int

logger = get_logger(__name__)


class TagItemResponse(BaseModel):
    """A single tag attached to a picture."""

    model_config = ConfigDict(extra="allow")

    id: Optional[int] = None
    tag: str


class PictureTagsResponse(BaseModel):
    """Result of mutating a picture's tags (add/remove/clear)."""

    model_config = ConfigDict(extra="allow")

    status: str
    tags: list[TagItemResponse] = []


class ListPictureTagsResponse(BaseModel):
    """Result of listing a single picture's tags."""

    model_config = ConfigDict(extra="allow")

    id: Optional[int] = None
    tags: list[TagItemResponse] = []


class TagCountResponse(BaseModel):
    """A unique tag value with its usage count."""

    model_config = ConfigDict(extra="allow")

    tag: str
    count: int


class BulkPictureTagsResponse(BaseModel):
    """Tags for a single picture in a bulk-fetch response."""

    model_config = ConfigDict(extra="allow")

    id: int
    tags: list[TagItemResponse] = []


class ClearedTagPair(BaseModel):
    """One removed ``(picture, tag)``, returned for the undo and echoed back to restore."""

    picture_id: SqliteInt = Field(..., description="Picture the tag was removed from.")
    tag: str = Field(..., description="The removed tag value.")


class ClearImpossibleTagsRequest(BaseModel):
    """Bulk-clear request: the selected pictures and the active grid filters to apply."""

    picture_ids: list[SqliteInt] = Field(
        ..., description="Selected picture ids to clear wrong tags from."
    )
    filters: list[str] = Field(
        ...,
        description='Active Impossible-tags filter kinds: "no_face", "no_humans", and/or "object".',
    )


class ClearImpossibleTagsResponse(BaseModel):
    """Result of a bulk clear: how many tags were removed, and which (for undo)."""

    status: str
    count: int = Field(..., description="Number of (picture, tag) removals.")
    removed: list[ClearedTagPair] = Field(
        default=[], description="The removed pairs, to pass back to /restore for undo."
    )
    skipped_locked: list[int] = Field(
        default=[],
        description=(
            "Picture ids skipped because a locked set freezes their labels; "
            "unlock the set to clear them."
        ),
    )


class RestoreClearedTagsRequest(BaseModel):
    """Undo request: re-add the pairs a previous clear removed."""

    pairs: list[ClearedTagPair] = Field(
        ..., description="The (picture, tag) pairs to re-add."
    )


class RestoreClearedTagsResponse(BaseModel):
    """Result of an undo."""

    status: str
    restored: int = Field(..., description="Number of pairs re-added.")
    skipped_locked: list[int] = Field(
        default=[],
        description=(
            "Picture ids skipped because a locked set freezes their labels; "
            "unlock the set to restore them."
        ),
    )
    skipped_excluded: int = Field(
        default=0,
        description=(
            "Pairs left out because the owner removed the tag from tagging; "
            "their tag is not put back."
        ),
    )


# Upper bound on each list in a bulk tag request, the DELETE /pictures cap: a
# chunk's tag rows are one writer task (each changed picture's sidecar is its
# own), so the client sends larger selections in chunks.
BULK_TAG_MAX_ITEMS = 1000


class BulkTagRequest(BaseModel):
    """Tags to add to, or remove from, every listed picture."""

    picture_ids: list[SqliteInt] = Field(
        ..., min_length=1, max_length=BULK_TAG_MAX_ITEMS
    )
    tags: list[str] = Field(..., min_length=1, max_length=BULK_TAG_MAX_ITEMS)


class BulkTagResponse(BaseModel):
    """Result of a bulk tag add or remove."""

    status: str
    picture_ids: list[int] = Field(
        ...,
        description=(
            "Requested pictures the change now holds for, whether or not they "
            "needed it; locked and missing pictures are left out."
        ),
    )
    skipped_locked: list[int] = Field(
        default=[],
        description=(
            "Picture ids skipped because a locked set freezes their labels; "
            "unlock the set to change them."
        ),
    )
    excluded: list[str] = Field(
        default=[],
        description=(
            "Tags left out because the owner removed them from tagging (add only)."
        ),
    )


def _sync_sidecar(server, pic_id: int) -> list[dict]:
    return sync_picture_sidecar(server, pic_id)


def create_router(server) -> APIRouter:
    router = APIRouter()

    @router.post(
        "/pictures/{id}/tags",
        summary="Add tag to picture",
        description=(
            "Adds a tag to a picture and removes empty-tag sentinel when "
            "appropriate. Returns 409 for a tag the owner removed from tagging."
        ),
        response_model=PictureTagsResponse,
    )
    def add_tag_to_picture(request: Request, id: str, payload: dict = Body(...)):
        origin_client_id = getattr(request.state, "origin_client_id", None)
        try:
            try:
                pic_id = parse_sqlite_int(id)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="Invalid picture id")
            tag = payload.get("tag")
            if not tag:
                raise HTTPException(status_code=400, detail="Tag is required")

            pic_list = server.vault.db.run_task(
                lambda session: Picture.find(
                    session,
                    id=pic_id,
                    select_fields=["tags"],
                    include_deleted=True,
                    include_unimported=True,
                )
            )
            if not pic_list:
                raise HTTPException(status_code=404, detail="Picture not found")
            pic = pic_list[0]

            existing = next((t for t in pic.tags if t.tag == tag), None)
            if existing is None:

                def update_picture(session, pic_id, tag):
                    if is_excluded(tag, session_tag_exclusions(session)):
                        raise TagExcludedError(normalise_tag(tag))
                    # A picture frozen by a locked set has read-only label data.
                    enforce_pictures_not_locked(
                        session, [pic_id], "add a tag to a locked picture"
                    )
                    pic = Picture.find(
                        session,
                        id=pic_id,
                        select_fields=["tags"],
                        include_deleted=True,
                        include_unimported=True,
                    )[0]
                    sentinel = next(
                        (t for t in pic.tags if is_tag_sentinel(t.tag)),
                        None,
                    )
                    # Adding a penalised tag records a human POS, which the smart
                    # score's anomaly penalty reads - drop the cached score if so.
                    with invalidate_on_anomaly_change(
                        session,
                        [pic_id],
                        context="add tag to picture",
                        registry=server.vault.interactive_rescore_registry,
                        origin_client_id=origin_client_id,
                    ):
                        if sentinel is not None:
                            session.delete(sentinel)
                        if not any(t.tag == tag for t in pic.tags):
                            pic.tags.append(Tag(tag=tag, picture_id=pic_id))
                        session.add(pic)
                        # Manually applying an anomaly tag is a human POS decision.
                        record_human_label_if_relevant(session, pic_id, tag, POS)
                        session.flush()
                        recompute_anomaly_tag_uncertainty(session, pic_id)
                    session.flush()
                    session.refresh(pic)
                    return pic

                # Recorded in the operation log so Ctrl+Z can revert it: the
                # before/after tag state of this picture is captured inside the
                # same DB task as the write (see operation_log_service).
                operation_log_service.run_recorded_metadata_task(
                    server.vault,
                    update_picture,
                    pic.id,
                    tag,
                    op_type="pictures.tags.add",
                    picture_ids=[pic_id],
                    summary=f"Added tag '{tag}'",
                    **operation_log_service.request_context(request),
                )
                server.vault.notify(
                    EventType.CHANGED_TAGS,
                    {
                        "picture_ids": [pic_id],
                        "origin_client_id": origin_client_id,
                        "change_kind": "updated",
                    },
                )

            fresh_tags = _sync_sidecar(server, pic_id)

            return {"status": "success", "tags": fresh_tags}
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to add tag: {e}")
            raise HTTPException(status_code=500, detail="Failed to add tag")

    @router.get(
        "/pictures/{id}/tags",
        summary="List picture tags",
        description="Returns all tags currently attached to a picture.",
        response_model=ListPictureTagsResponse,
    )
    def list_picture_tags(request: Request, id: str):
        try:
            try:
                pic_id = parse_sqlite_int(id)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="Invalid picture id")
            pic_list = server.vault.db.run_immediate_read_task(
                lambda session: Picture.find(
                    session,
                    id=pic_id,
                    select_fields=["tags"],
                    include_deleted=True,
                    include_unimported=True,
                )
            )
            if not pic_list:
                raise HTTPException(status_code=404, detail="Picture not found")
            pic = pic_list[0]
            return {
                "id": getattr(pic, "id", None),
                "tags": serialize_tag_objects(pic.tags),
            }
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Failed to list tags for picture %s: %s", id, exc)
            raise HTTPException(
                status_code=500, detail="Failed to list tags for picture"
            )

    @router.delete(
        "/pictures/{id}/tags/{tag_id}",
        summary="Remove picture tag",
        description="Removes one tag from a picture by numeric tag id and restores empty-tag sentinel when needed.",
        response_model=PictureTagsResponse,
    )
    def remove_tag_from_picture(request: Request, id: str, tag_id: str):
        origin_client_id = getattr(request.state, "origin_client_id", None)
        try:
            try:
                pic_id = parse_sqlite_int(id)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="Invalid picture id")
            if not tag_id.isdigit():
                raise HTTPException(status_code=400, detail="tag_id must be numeric")
            try:
                tag_id_int = parse_sqlite_int(tag_id)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid tag_id") from None

            def update_picture(session, pic_id, tag_id_value):
                # A picture frozen by a locked set has read-only label data.
                enforce_pictures_not_locked(
                    session, [pic_id], "remove a tag from a locked picture"
                )
                pic = Picture.find(
                    session,
                    id=pic_id,
                    select_fields=["tags"],
                    include_deleted=True,
                    include_unimported=True,
                )[0]
                target = session.exec(
                    select(Tag).where(
                        Tag.picture_id == pic_id,
                        Tag.id == tag_id_value,
                    )
                ).first()
                if target is None:
                    raise HTTPException(
                        status_code=404, detail="Tag not found on picture"
                    )
                # Removing a penalised tag records a human NEG, which the smart
                # score's anomaly penalty reads - drop the cached score if so.
                with invalidate_on_anomaly_change(
                    session,
                    [pic_id],
                    context="remove tag from picture",
                    registry=server.vault.interactive_rescore_registry,
                    origin_client_id=origin_client_id,
                ):
                    # Manually removing an anomaly tag is a human NEG decision - record it
                    # before the delete so the reviewed negative survives the lost Tag row.
                    record_human_label_if_relevant(session, pic_id, target.tag, NEG)
                    session.delete(target)
                    session.flush()
                    recompute_anomaly_tag_uncertainty(session, pic_id)
                session.flush()
                session.refresh(pic)
                return pic

            operation_log_service.run_recorded_metadata_task(
                server.vault,
                update_picture,
                pic_id,
                tag_id_int,
                op_type="pictures.tags.remove",
                picture_ids=[pic_id],
                summary="Removed a tag",
                **operation_log_service.request_context(request),
            )
            server.vault.notify(
                EventType.CHANGED_TAGS,
                {
                    "picture_ids": [pic_id],
                    "origin_client_id": origin_client_id,
                    "change_kind": "updated",
                },
            )

            fresh_tags = _sync_sidecar(server, pic_id)

            return {"status": "success", "tags": fresh_tags}
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to remove tag: {e}")
            raise HTTPException(status_code=500, detail="Failed to remove tag")

    @router.post(
        "/pictures/{id}/tags/remove_all",
        summary="Remove tag everywhere on picture",
        description="Removes a tag value from the picture and its face/hand associations for that picture.",
        response_model=PictureTagsResponse,
    )
    def remove_tag_from_picture_everywhere(
        request: Request, id: str, payload: dict = Body(...)
    ):
        origin_client_id = getattr(request.state, "origin_client_id", None)
        try:
            pic_id = parse_sqlite_int(id)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid picture id")
        tag_value = (payload or {}).get("tag")
        if not tag_value:
            raise HTTPException(status_code=400, detail="Tag is required")

        def update_picture(session: Session, pic_id: str, tag_value: str):
            # A picture frozen by a locked set has read-only label data.
            enforce_pictures_not_locked(
                session, [pic_id], "remove a tag from a locked picture"
            )
            pic_list = Picture.find(
                session,
                id=pic_id,
                select_fields=["tags"],
                include_deleted=True,
                include_unimported=True,
            )
            if not pic_list:
                raise HTTPException(status_code=404, detail="Picture not found")
            pic = pic_list[0]
            tag_ids = [
                t.id for t in pic.tags if t.tag == tag_value and t.id is not None
            ]
            # Removing a penalised tag everywhere records a human NEG, which the
            # smart score's anomaly penalty reads - drop the cached score if so.
            with invalidate_on_anomaly_change(
                session,
                [pic_id],
                context="remove tag everywhere",
                registry=server.vault.interactive_rescore_registry,
                origin_client_id=origin_client_id,
            ):
                if tag_ids:
                    # Explicit single-tag removal is a human NEG decision; record it.
                    record_human_label_if_relevant(session, pic_id, tag_value, NEG)
                    session.exec(delete(Tag).where(Tag.id.in_(tag_ids)))
                session.flush()
                recompute_anomaly_tag_uncertainty(session, pic_id)
            session.flush()
            session.refresh(pic)
            return pic

        operation_log_service.run_recorded_metadata_task(
            server.vault,
            update_picture,
            pic_id,
            tag_value,
            op_type="pictures.tags.remove_all",
            picture_ids=[pic_id],
            summary=f"Removed tag '{tag_value}' from the picture",
            **operation_log_service.request_context(request),
        )
        server.vault.notify(
            EventType.CHANGED_TAGS,
            {
                "picture_ids": [pic_id],
                "origin_client_id": origin_client_id,
                "change_kind": "updated",
            },
        )
        fresh_tags = _sync_sidecar(server, pic_id)
        return {"status": "success", "tags": fresh_tags}

    @router.delete(
        "/pictures/{id}/tags",
        summary="Clear all tags on picture",
        description="Removes all tags from a picture in a single operation and restores the empty-tag sentinel.",
        response_model=PictureTagsResponse,
    )
    def clear_all_tags_on_picture(request: Request, id: str):
        origin_client_id = getattr(request.state, "origin_client_id", None)
        try:
            pic_id = parse_sqlite_int(id)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid picture id")

        def do_clear(session: Session, pic_id: int):
            # A picture frozen by a locked set has read-only label data.
            enforce_pictures_not_locked(
                session, [pic_id], "clear tags on a locked picture"
            )
            pic_list = Picture.find(
                session,
                id=pic_id,
                select_fields=["tags"],
                include_deleted=True,
                include_unimported=True,
            )
            if not pic_list:
                raise HTTPException(status_code=404, detail="Picture not found")
            pic = pic_list[0]
            # Clearing tags leaves the prediction ledger intact, but an applied Tag row
            # is itself an input to the anomaly penalty (a model prediction is only
            # charged when the defect is visible in the tag list), so dropping an anomaly
            # tag here does move the scorer's inputs. The guard still no-ops for a picture
            # that carried no anomaly tag.
            with invalidate_on_anomaly_change(
                session,
                [pic_id],
                context="clear all tags on picture",
                registry=server.vault.interactive_rescore_registry,
                origin_client_id=origin_client_id,
            ):
                session.exec(delete(Tag).where(Tag.picture_id == pic_id))
                session.flush()
                recompute_anomaly_tag_uncertainty(session, pic_id)
            session.flush()
            session.refresh(pic)
            return pic

        operation_log_service.run_recorded_metadata_task(
            server.vault,
            do_clear,
            pic_id,
            op_type="pictures.tags.clear",
            picture_ids=[pic_id],
            summary="Cleared all tags on the picture",
            **operation_log_service.request_context(request),
        )
        server.vault.notify(
            EventType.CHANGED_TAGS,
            {
                "picture_ids": [pic_id],
                "origin_client_id": origin_client_id,
                "change_kind": "updated",
            },
        )
        fresh_tags = _sync_sidecar(server, pic_id)
        return {"status": "success", "tags": fresh_tags}

    @router.post(
        "/pictures/impossible-tags/clear",
        summary="Bulk-clear impossible tags",
        description=(
            "Remove the wrong tags surfaced by the live Impossible-tags grid filters "
            "from the selected pictures, recording a human NEG per removed tag so the "
            "cleanup is durable training signal. Owner-only; returns the removed "
            "(picture, tag) pairs for an undo."
        ),
        response_model=ClearImpossibleTagsResponse,
    )
    def clear_impossible_tags_endpoint(
        request: Request, payload: ClearImpossibleTagsRequest
    ):
        origin_client_id = getattr(request.state, "origin_client_id", None)
        filters = [f for f in payload.filters if f in VALID_FILTERS]
        if not filters:
            raise HTTPException(
                status_code=400,
                detail=f"filters must be a non-empty subset of {list(VALID_FILTERS)}",
            )
        picture_ids = [int(p) for p in payload.picture_ids]
        # Defense in depth: a scoped token cannot reach this POST (owner-only by the
        # middleware gate), but if a scoped picture set is ever active, never act on a
        # picture outside it.
        allowed = fetch_scope_allowed_picture_ids(server, request)
        if allowed is not None:
            picture_ids = [p for p in picture_ids if p in allowed]
        if not picture_ids:
            return {"status": "success", "count": 0, "removed": []}

        result = clear_impossible_tags(server.vault, picture_ids, filters)
        touched = sorted({r["picture_id"] for r in result["removed"]})
        if touched:
            server.vault.notify(
                EventType.CHANGED_TAGS,
                {
                    "picture_ids": touched,
                    "origin_client_id": origin_client_id,
                    "change_kind": "updated",
                },
            )
            for pid in touched:
                _sync_sidecar(server, pid)
        return {"status": "success", **result}

    @router.post(
        "/pictures/impossible-tags/restore",
        summary="Undo a bulk impossible-tags clear",
        description=(
            "Re-add tags removed by a previous /clear and reset their human-label "
            "ledger entries. A tag the owner has since removed from tagging is "
            "not put back; `skipped_excluded` counts those pairs. Owner-only."
        ),
        response_model=RestoreClearedTagsResponse,
    )
    def restore_impossible_tags_endpoint(
        request: Request, payload: RestoreClearedTagsRequest
    ):
        origin_client_id = getattr(request.state, "origin_client_id", None)
        pairs = [(int(p.picture_id), p.tag) for p in payload.pairs]
        allowed = fetch_scope_allowed_picture_ids(server, request)
        if allowed is not None:
            pairs = [(p, t) for (p, t) in pairs if p in allowed]
        if not pairs:
            return {"status": "success", "restored": 0}

        result = restore_cleared_tags(server.vault, pairs)
        touched = result.get("picture_ids") or []
        if touched:
            server.vault.notify(
                EventType.CHANGED_TAGS,
                {
                    "picture_ids": touched,
                    "origin_client_id": origin_client_id,
                    "change_kind": "updated",
                },
            )
            for pid in touched:
                _sync_sidecar(server, pid)
        return {
            "status": "success",
            "restored": result["restored"],
            "skipped_excluded": result["skipped_excluded"],
        }

    @router.get(
        "/tags",
        summary="List all tags",
        description=(
            "Returns all unique tag values with their usage count, sorted by "
            "count descending then alphabetically. Tags the owner removed from "
            "tagging, and pictures in the Scrapheap, are left out."
        ),
        response_model=list[TagCountResponse],
    )
    def list_all_tags(request: Request):
        try:
            from sqlalchemy import func, union_all

            # Scope guard (BOLA): a READ-scoped share token may only see the tag
            # vocabulary (and counts) drawn from pictures within its granted
            # resource. None == owner / unscoped == no filter (full list). An
            # empty set means the scope matched nothing, so return nothing
            # rather than the full list. Mirrors bulk_fetch_tags below.
            scope_allowed = fetch_scope_allowed_picture_ids(server, request)
            if scope_allowed is not None and not scope_allowed:
                return []
            allowed_ids = list(scope_allowed) if scope_allowed is not None else None

            def fetch(session: Session):
                named = (
                    Tag.tag.is_not(None),
                    ~Tag.tag.like(
                        TAG_SENTINEL_LIKE_PATTERN, escape=TAG_SENTINEL_ESCAPE_CHAR
                    ),
                )
                if allowed_ids is None:
                    # Every tag is counted from its index alone, less its rows
                    # in the Scrapheap: joined to the kept pictures instead,
                    # the count walks each of them and sorts every tag row.
                    counted = union_all(
                        select(Tag.tag.label("tag"), func.count(Tag.id).label("n"))
                        .where(*named)
                        .group_by(Tag.tag),
                        select(Tag.tag, -func.count(Tag.id))
                        .join(Picture, Picture.id == Tag.picture_id)
                        .where(Picture.deleted.is_(True), *named)
                        .group_by(Tag.tag),
                    ).subquery()
                    tag, total = counted.c.tag, func.sum(counted.c.n)
                    query = select(tag, total).group_by(tag).having(total > 0)
                else:
                    tag, total = Tag.tag, func.count(Tag.id)
                    query = (
                        select(tag, total)
                        .join(Picture, Picture.id == Tag.picture_id)
                        .where(
                            Picture.deleted.is_(False),
                            *named,
                            in_json(Tag.picture_id, allowed_ids),
                        )
                        .group_by(tag)
                    )
                rows = session.exec(query.order_by(total.desc(), tag)).all()
                # A tag the owner removed from tagging is not offered for use,
                # even while pictures it could not be removed from still carry it.
                exclusions = session_tag_exclusions(session)
                return [
                    {"tag": tag, "count": count}
                    for tag, count in rows
                    if tag and not is_excluded(tag, exclusions)
                ]

            return server.vault.db.run_immediate_read_task(fetch)
        except Exception as exc:
            logger.error("Failed to list all tags: %s", exc)
            raise HTTPException(status_code=500, detail="Failed to list tags")

    def run_bulk_tag_change(
        request: Request, payload: BulkTagRequest, work, *, op_type: str, verb: str
    ) -> dict:
        """Run one bulk tag *work* as one recorded writer task, then announce it.

        *work* is ``(session, ids, tags, origin_client_id)`` and returns
        ``(changed, applied, skipped_locked, excluded)``.
        """
        origin_client_id = getattr(request.state, "origin_client_id", None)
        if any(not normalise_tag(tag) for tag in payload.tags):
            raise HTTPException(status_code=400, detail="Tag is required")
        tags = list(dict.fromkeys(payload.tags))
        ids = list(dict.fromkeys(int(pid) for pid in payload.picture_ids))
        names = ", ".join(f"'{tag}'" for tag in tags)
        try:
            (changed, applied, skipped_locked, excluded), _op = (
                operation_log_service.run_recorded_metadata_task(
                    server.vault,
                    work,
                    ids,
                    tags,
                    origin_client_id,
                    op_type=op_type,
                    picture_ids=ids,
                    summary=f"{verb} tag{'s' if len(tags) > 1 else ''} {names}",
                    **operation_log_service.request_context(request),
                )
            )
            if changed:
                server.vault.notify(
                    EventType.CHANGED_TAGS,
                    {
                        "picture_ids": changed,
                        "origin_client_id": origin_client_id,
                        "change_kind": "updated",
                    },
                )
                for pid in changed:
                    _sync_sidecar(server, pid)
        except HTTPException:
            raise
        except Exception as exc:
            logger.error(
                "Failed to run %s for tags %s on %d pictures: %s",
                op_type,
                names,
                len(ids),
                exc,
            )
            raise HTTPException(status_code=500, detail=f"Failed to {op_type}")
        return {
            "status": "success",
            "picture_ids": applied,
            "skipped_locked": skipped_locked,
            "excluded": excluded,
        }

    @router.post(
        "/pictures/tags/add",
        summary="Add tags to many pictures",
        description=(
            f"Adds every tag to every listed picture (at most {BULK_TAG_MAX_ITEMS} "
            "of each), as POST /pictures/{id}/tags does for one, in one recorded "
            "operation. A tag the picture already has is left as it is; a "
            "picture a locked set freezes is skipped; a tag the owner removed "
            "from tagging is dropped and reported."
        ),
        response_model=BulkTagResponse,
    )
    def add_tags_to_pictures(request: Request, payload: BulkTagRequest):
        def add_tags(session: Session, ids, tags, origin_client_id):
            exclusions = session_tag_exclusions(session)
            allowed = [tag for tag in tags if not is_excluded(tag, exclusions)]
            excluded = sorted(
                {normalise_tag(tag) for tag in tags if is_excluded(tag, exclusions)}
            )
            existing = set(
                session.exec(select(Picture.id).where(in_json(Picture.id, ids))).all()
            )
            held: dict[int, set] = {}
            sentinel_ids: dict[int, list[int]] = {}
            for tag_id, pid, value in session.exec(
                select(Tag.id, Tag.picture_id, Tag.tag).where(
                    in_json(Tag.picture_id, existing)
                )
            ).all():
                held.setdefault(pid, set()).add(value)
                if is_tag_sentinel(value):
                    sentinel_ids.setdefault(pid, []).append(tag_id)
            missing = {}
            for pid in existing:
                wanted = [tag for tag in allowed if tag not in held.get(pid, ())]
                if wanted:
                    missing[pid] = wanted
            # As on the single route, only a picture the add would change is
            # checked against the locked sets.
            locked = locked_picture_ids(session, missing)
            changed = sorted(set(missing) - locked)
            if changed:
                # Adding a penalised tag records a human POS, which the smart
                # score's anomaly penalty reads - drop the cached scores if so.
                with invalidate_on_anomaly_change(
                    session,
                    changed,
                    context="add tags to pictures",
                    registry=server.vault.interactive_rescore_registry,
                    origin_client_id=origin_client_id,
                ):
                    for pid in changed:
                        for tag in missing[pid]:
                            record_human_label_if_relevant(session, pid, tag, POS)
                    stale = [
                        tid for pid in changed for tid in sentinel_ids.get(pid, ())
                    ]
                    if stale:
                        for row in session.exec(
                            select(Tag).where(in_json(Tag.id, stale))
                        ).all():
                            session.delete(row)
                    for pid in changed:
                        for tag in missing[pid]:
                            session.add(Tag(tag=tag, picture_id=pid))
                    session.flush()
                    recompute_anomaly_tag_uncertainties(session, changed)
                session.flush()
            return changed, sorted(existing - locked), sorted(locked), excluded

        return run_bulk_tag_change(
            request, payload, add_tags, op_type="pictures.tags.add", verb="Added"
        )

    @router.post(
        "/pictures/tags/remove",
        summary="Remove tags from many pictures",
        description=(
            f"Removes every tag, by value, from every listed picture (at most "
            f"{BULK_TAG_MAX_ITEMS} of each), as DELETE /pictures/{{id}}/tags/{{tag_id}} "
            "does for one, in one recorded operation. A picture without the tag "
            "is left as it is; a picture a locked set freezes is skipped."
        ),
        response_model=BulkTagResponse,
    )
    def remove_tags_from_pictures(request: Request, payload: BulkTagRequest):
        def remove_tags(session: Session, ids, tags, origin_client_id):
            existing = set(
                session.exec(select(Picture.id).where(in_json(Picture.id, ids))).all()
            )
            rows = session.exec(
                select(Tag).where(
                    in_json(Tag.picture_id, existing), in_json(Tag.tag, tags)
                )
            ).all()
            # As on the single route, only a picture the removal would change is
            # checked against the locked sets.
            locked = locked_picture_ids(session, {row.picture_id for row in rows})
            rows = [row for row in rows if row.picture_id not in locked]
            changed = sorted({row.picture_id for row in rows})
            if changed:
                # Removing a penalised tag records a human NEG, which the smart
                # score's anomaly penalty reads - drop the cached scores if so.
                with invalidate_on_anomaly_change(
                    session,
                    changed,
                    context="remove tags from pictures",
                    registry=server.vault.interactive_rescore_registry,
                    origin_client_id=origin_client_id,
                ):
                    # Recorded before the deletes so the reviewed negative
                    # survives the lost Tag rows.
                    for row in rows:
                        record_human_label_if_relevant(
                            session, row.picture_id, row.tag, NEG
                        )
                    for row in rows:
                        session.delete(row)
                    session.flush()
                    recompute_anomaly_tag_uncertainties(session, changed)
                session.flush()
            return changed, sorted(existing - locked), sorted(locked), []

        return run_bulk_tag_change(
            request,
            payload,
            remove_tags,
            op_type="pictures.tags.remove",
            verb="Removed",
        )

    class BulkFetchTagsRequest(BaseModel):
        picture_ids: list[SqliteInt] = Field([], max_length=READ_SAFE_POST_MAX_IDS)

    @router.post(
        "/pictures/tags/bulk_fetch",
        summary="Fetch tags for multiple pictures",
        description="Returns tags for each requested picture id. At most 200 ids accepted per call.",
        response_model=list[BulkPictureTagsResponse],
    )
    def bulk_fetch_tags(request: Request, payload: BulkFetchTagsRequest):
        try:
            ids = payload.picture_ids[:200]
            if not ids:
                return []

            # Scope guard (BOLA): a READ-scoped share token may only read tags
            # for pictures within its granted resource.  None == owner /
            # unscoped == no filter.
            scope_allowed = fetch_scope_allowed_picture_ids(server, request)
            if scope_allowed is not None:
                ids = [pic_id for pic_id in ids if pic_id in scope_allowed]
                if not ids:
                    return []

            def fetch(session: Session, ids: list):
                rows = session.exec(
                    select(Tag.picture_id, Tag.id, Tag.tag).where(
                        Tag.picture_id.in_(ids),
                        Tag.tag.is_not(None),
                        ~Tag.tag.like(
                            TAG_SENTINEL_LIKE_PATTERN, escape=TAG_SENTINEL_ESCAPE_CHAR
                        ),
                    )
                ).all()
                by_pic: dict = {i: [] for i in ids}
                for pic_id, tag_id, tag_val in rows:
                    if tag_val and pic_id in by_pic:
                        by_pic[pic_id].append({"id": tag_id, "tag": tag_val})
                return [
                    {
                        "id": pic_id,
                        "tags": by_pic[pic_id],
                    }
                    for pic_id in ids
                ]

            return server.vault.db.run_immediate_read_task(fetch, ids)
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Failed to bulk fetch tags: %s", exc)
            raise HTTPException(status_code=500, detail="Failed to bulk fetch tags")

    return router
