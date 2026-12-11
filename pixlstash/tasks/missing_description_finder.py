import math
import time
from typing import Callable

from sqlmodel import Session, select
from sqlalchemy import or_

from pixlstash.db_models import (
    Picture,
    DESCRIPTION_SENTINEL_LIKE_PATTERN,
    DESCRIPTION_SENTINEL_ESCAPE_CHAR,
    parse_engine_from_description_sentinel,
    is_description_sentinel,
)
from pixlstash.pixl_logging import get_logger
from pixlstash.services.set_lock_service import locked_picture_id_subquery
from pixlstash.task_runner import TaskCancelledError
from pixlstash.utils.service.scope_table import without_ids
from pixlstash.utils.vram_utils import is_vram_oom

from .description_task import DescriptionTask
from .task_type import TaskType
from .base_task_finder import BaseTaskFinder

logger = get_logger(__name__)

# How long a failed task (most likely a captioner that cannot load) waits
# before it is tried again, so the load is not tried on every planner sweep.
RETRY_AFTER_FAILURE_S = 600.0
# Failed tasks in a row after which a captioner is not tried again until
# PixlStash restarts, so one that never loads is not retried for ever.
MAX_FAILED_TRIES = 3


class MissingDescriptionFinder(BaseTaskFinder):
    """Find a batch of pictures missing descriptions and create a DescriptionTask."""

    def __init__(
        self,
        database,
        engine_getter: Callable,
    ):
        super().__init__()
        self._db = database
        self._engine_getter = engine_getter
        self._paused_until = 0.0
        # Pictures of a failed request that named a captioner, until when.
        self._held_until: dict[int, float] = {}
        # Failed tasks in a row per captioner: the one a request named, or
        # None for the active one.
        self._failed_tries: dict[str | None, int] = {}

    def finder_name(self) -> str:
        return "MissingDescriptionFinder"

    def depends_on(self) -> list[TaskType]:
        return [TaskType.FACE_EXTRACTION, TaskType.TAGGER]

    def find_task(self):
        engine = self._engine_getter()
        now = time.monotonic()
        if engine is None or now < self._paused_until:
            return None

        # Only queue description work when an active description plugin is configured.
        tagger_settings = getattr(engine, "tagger_settings", None)
        if tagger_settings is not None:
            active_plugin = tagger_settings.get("active_description_plugin")
            if not active_plugin:
                return None
        # If no tagger_settings at all, fall through to the old behaviour
        # (Florence-2 always active).

        batch_limit = max(
            1,
            int(engine.description_batch_size()),
        )

        # The planner can run a sweep while a task's completion callback is
        # still adding holds, so both sides take the claim lock.
        with self._claim_lock:
            self._held_until = {
                pid: until for pid, until in self._held_until.items() if until > now
            }
            held = set(self._held_until)
        suppressed_ids = self._db.unprocessable_images.active_suppressed_ids() | held
        pictures = self._db.run_immediate_read_task(
            lambda session: self._fetch_missing_descriptions(
                session, batch_limit * 3, suppressed_ids
            )
        )
        if not pictures:
            return None

        # A sentinel is a user's reset (#1162): those pictures come first, as
        # an urgent task, ahead of the NULL backlog the import left behind.
        # Group them by the engine embedded in the sentinel (None = use
        # active_description_plugin) and process one group per cycle.
        requested = [
            pic for pic in pictures if is_description_sentinel(pic.description)
        ]
        if requested:
            groups: dict[str | None, list] = {}
            for pic in requested:
                engine_name = parse_engine_from_description_sentinel(pic.description)
                groups.setdefault(engine_name, []).append(pic)
            first_engine = next((k for k in groups if k is not None), None)
            first_pics = groups[first_engine]
        else:
            first_engine = None
            first_pics = pictures
        selected = self._filter_and_claim(first_pics, batch_limit)
        if not selected:
            return None

        return DescriptionTask(
            database=self._db,
            workflow=engine.description_workflow,
            pictures=selected,
            engine_override=first_engine,
            interactive=bool(requested),
        )

    def on_task_complete(self, task, error) -> None:
        if error is None:
            self._failed_tries.pop(task.engine_override, None)
        # A cancel (the GPU taken for ComfyUI) or a full GPU says nothing
        # about the captioner, so the next sweep may try again at once.
        elif not isinstance(error, TaskCancelledError) and not is_vram_oom(error):
            tries = self._failed_tries.get(task.engine_override, 0) + 1
            self._failed_tries[task.engine_override] = tries
            if tries < MAX_FAILED_TRIES:
                until = time.monotonic() + RETRY_AFTER_FAILURE_S
                then = f"tried again in {RETRY_AFTER_FAILURE_S:.0f} s"
            else:
                until = math.inf
                then = "not tried again until PixlStash restarts"
            if task.engine_override is not None:
                # A captioner a request named failed: only that request
                # waits, so the active captioner keeps on with the rest.
                with self._claim_lock:
                    for pid in task.params["picture_ids"]:
                        self._held_until[pid] = until
                logger.warning(
                    "Captioning with %s failed (%s), try %d of %d; its request is %s.",
                    task.engine_override,
                    error,
                    tries,
                    MAX_FAILED_TRIES,
                    then,
                )
            else:
                self._paused_until = until
                logger.warning(
                    "Captioning failed (%s), try %d of %d; it is %s.",
                    error,
                    tries,
                    MAX_FAILED_TRIES,
                    then,
                )
        super().on_task_complete(task, error)

    @staticmethod
    def _fetch_missing_descriptions(
        session: Session, limit: int, suppressed_ids: set[int] | None = None
    ):
        # A picture frozen by a locked set has a read-only description (rule 3):
        # never re-queue it for machine (re)description. Parity with the tagger's
        # MissingTagFinder exclusion; the description_task write-side also skips
        # locked pics as defense in depth.
        #
        # Must be the shared set_lock_service predicate, not a local
        # PictureSetMember join. The local join had no stack arm, while
        # DescriptionTask's write guard (`locked_picture_ids`) does: a picture
        # merely *sharing a stack* with a locked-set member was selected here, ran
        # full captioning inference, had its write skipped, kept its NULL
        # description, and was selected again next sweep - an unbounded loop.
        not_locked = ~Picture.id.in_(locked_picture_id_subquery())
        stmt = select(Picture).where(
            or_(
                Picture.description.is_(None),
                Picture.description.like(
                    DESCRIPTION_SENTINEL_LIKE_PATTERN,
                    escape=DESCRIPTION_SENTINEL_ESCAPE_CHAR,
                ),
            ),
            not_locked,
        )
        # A held picture (an unplugged drive) cannot be captioned until it is
        # back, so it must not fill the window ahead of ones that can.
        stmt = without_ids(stmt, session, suppressed_ids, Picture.id)
        return session.exec(
            # Sentinels (a reset) ahead of NULLs (never captioned), then by id,
            # so a request never waits behind the backlog.
            stmt.order_by(Picture.description.is_(None), Picture.id).limit(limit)
        ).all()
