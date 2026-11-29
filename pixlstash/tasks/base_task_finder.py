import threading
import time
from abc import ABC, ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Callable, Collection, Optional

from sqlmodel import select

from pixlstash.db_models import Picture
from pixlstash.pixl_logging import get_logger
from pixlstash.utils.sql_chunking import in_json
from pixlstash.worker_config import UNKNOWN_PICTURE_PIXELS

if TYPE_CHECKING:
    from pixlstash.tasks.base_task import BaseTask
    from pixlstash.tasks.task_type import TaskType

logger = get_logger(__name__)


def _file_paths(session, picture_ids) -> dict:
    """Each existing picture's ``file_path``, by id."""
    return dict(
        session.exec(
            select(Picture.id, Picture.file_path).where(
                in_json(Picture.id, picture_ids)
            )
        ).all()
    )


class TaskFinderRegistry(ABCMeta):
    registry = {}

    def __new__(cls, name, bases, namespace):
        cls = super().__new__(cls, name, bases, namespace)
        if not name.startswith("Base"):
            TaskFinderRegistry.registry[name] = cls
        return cls


class BaseTaskFinder(ABC, metaclass=TaskFinderRegistry):
    """Base finder that discovers one type of missing work and returns one task.

    Provides a thread-safe picture-ID claim system so that when multiple tasks
    of the same type are in-flight (see ``max_inflight_tasks``), each task
    operates on a disjoint set of pictures.  Subclasses that work on batches
    of pictures should call ``_filter_and_claim`` before constructing a task
    and must call ``super().__init__()`` in their own ``__init__``.
    """

    def __init__(self):
        self._claim_lock = threading.Lock()
        self._claimed_picture_ids: set[int] = set()
        # Monotonic timestamp of the last check `_due` let through.
        self._last_check_at: Optional[float] = None

    def _due(self, interval_s: float) -> bool:
        """Whether *interval_s* has passed since the last check it let through.

        The first call is always due. The sentinel is ``None``, NOT 0.0:
        ``time.monotonic()``'s reference point is undefined (on Linux it is
        seconds since BOOT), so 0.0 is an absolute instant, and on a host that
        booted less than the interval ago ``now - 0.0`` reads as "checked
        moments ago" and silently suppresses the first run - which is how it
        surfaced, on a CI runner with under 15 minutes of uptime.
        """
        now = time.monotonic()
        if self._last_check_at is not None and now - self._last_check_at < interval_s:
            return False
        self._last_check_at = now
        return True

    def _filter_and_claim(
        self, pictures, batch_limit: int, pixel_budget: Optional[int] = None
    ) -> list:
        """Return up to *batch_limit* pictures whose IDs are not yet claimed.

        Atomically marks the returned IDs as claimed.  The caller is
        responsible for releasing them (via ``on_task_complete``) once the
        task finishes.

        Args:
            pictures: Candidate picture objects (must expose an ``id`` attr).
            batch_limit: Maximum number of pictures to include in one task.
            pixel_budget: Optional cap on the batch's summed recorded
                ``width * height``. The batch stops before the picture that
                would pass it, but always takes its first picture, so an
                oversized one still runs, alone. A picture with no recorded
                dimensions counts as ``UNKNOWN_PICTURE_PIXELS`` (#2750).

        Pictures whose image file cannot be decoded (issue #585) are excluded
        here too, at the one point every batch finder claims through, so a
        corrupt image is skipped uniformly instead of being re-selected on every
        sweep. This is the last guard, not the filter: the fetch must already
        have left them out ahead of its ``LIMIT`` (see
        :meth:`_suppressed_picture_ids`), or a run of them fills the window and
        hides the work behind it. Suppression is looked up by picture id against
        the registry's own stored path (never ``picture.file_path``, which is
        often deferred and the candidate pictures are detached here); a
        rewritten file lifts it automatically (see
        :class:`UnprocessableImageRegistry`).

        Returns:
            A list of pictures selected from *pictures* that were unclaimed.
        """
        registry = self._unprocessable_registry()
        selected = []
        pixels = 0
        with self._claim_lock:
            for picture in pictures:
                picture_id = getattr(picture, "id", None)
                if picture_id is None or picture_id in self._claimed_picture_ids:
                    continue
                if registry is not None and registry.is_suppressed(picture_id):
                    continue
                if pixel_budget is not None:
                    width = getattr(picture, "width", None)
                    height = getattr(picture, "height", None)
                    size = (
                        width * height if width and height else UNKNOWN_PICTURE_PIXELS
                    )
                    if selected and pixels + size > pixel_budget:
                        break
                    pixels += size
                self._claimed_picture_ids.add(picture_id)
                selected.append(picture)
                if len(selected) >= batch_limit:
                    break
        return selected

    @abstractmethod
    def finder_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def find_task(self):
        raise NotImplementedError

    def max_inflight_tasks(self) -> int:
        return 1

    def depends_on(self) -> "list[TaskType]":
        """Return TaskType values of finders whose in-flight tasks must reach zero before this finder runs.

        When any listed finder has in-flight tasks the WorkPlanner skips this
        finder for that planning cycle, so heavyweight upstream work is never
        interleaved with this finder's tasks.
        """
        return []

    def on_all_tasks_complete(self) -> "BaseTask | None":
        """Called once when the finder is exhausted and all its in-flight tasks finish.

        Override to release GPU resources (e.g. ONNX session CUDA arenas) that
        are no longer needed until the next work sweep. A release that touches
        the device is returned as a task rather than run here: this is called
        on the planner's thread, and the planner queues what it returns.
        """
        return None

    def on_task_complete(self, task, error) -> None:
        """Release any picture IDs that were claimed by *task*."""
        picture_ids = (getattr(task, "params", None) or {}).get("picture_ids") or []
        if not picture_ids:
            return
        with self._claim_lock:
            for picture_id in picture_ids:
                self._claimed_picture_ids.discard(picture_id)

    def _unprocessable_registry(self):
        """The database's :class:`UnprocessableImageRegistry`, or ``None`` without one."""
        database = getattr(self, "_db", None)
        return getattr(database, "unprocessable_images", None)

    def _suppressed_picture_ids(self) -> set[int]:
        """Picture ids the fetch must leave out ahead of its ``LIMIT``.

        A suppressed picture stays selectable by every stage's query (its
        target column is still unset), so a fetch that only drops it in
        :meth:`_filter_and_claim` reads a window that a run of them can fill
        entirely: the finder then reports no work while eligible rows wait
        behind them, for as long as the run lasts. The set goes into the query
        through ``not_in_json``, one bound parameter whatever its size.

        Call this before opening the read, never inside it: a stale entry is
        re-validated with a ``stat``, which on an unmounted volume waits for the
        mount's timeout, and that wait must not hold a read transaction.
        """
        registry = self._unprocessable_registry()
        if registry is None:
            return set()
        return registry.active_suppressed_ids()


class SimpleMissingFinder(BaseTaskFinder, ABC):
    """Base for finders that follow the fetch-claim-create pattern.

    Subclasses implement three small methods and get a correct ``find_task``
    for free.  The fetch multiplier is ``max_inflight_tasks() + 1`` so that
    ``_filter_and_claim`` can always fill one full task even when all in-flight
    slots are already claimed. Suppressed pictures are not part of that
    arithmetic: they are excluded in the query, ahead of the ``LIMIT``.

    Subclasses must implement (in addition to ``finder_name``):

    - ``_batch_size() -> int`` - number of pictures per task.
    - ``_fetch_candidates(session, limit: int, suppressed_ids) -> list`` - DB
      query; called as a bound method so it receives ``session`` as the first
      argument when invoked through ``run_immediate_read_task``. It must leave
      *suppressed_ids* out in the query itself, ahead of its ``LIMIT``.
    - ``_create_task(pictures: list)`` - construct and return the task.
    """

    def __init__(self, database):
        super().__init__()
        self._db = database

    @abstractmethod
    def _batch_size(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def _fetch_candidates(
        self, session, limit: int, suppressed_ids: Collection[int] = frozenset()
    ) -> list:
        raise NotImplementedError

    @abstractmethod
    def _create_task(self, pictures: list):
        raise NotImplementedError

    def _guard(self) -> bool:
        """Return False to skip this planning cycle. Override to gate on external state."""
        return True

    def find_task(self):
        if not self._guard():
            return None
        batch = self._batch_size()
        limit = batch * (max(1, self.max_inflight_tasks()) + 1)
        suppressed_ids = self._suppressed_picture_ids()
        pictures = self._db.run_immediate_read_task(
            self._fetch_candidates, limit, suppressed_ids
        )
        if not pictures:
            return None
        selected = self._filter_and_claim(pictures, batch)
        if not selected:
            return None
        return self._create_task(selected)


class BaseDeferringFinder(BaseTaskFinder):
    """A finder handing out batches of ids, deferring the ones that fail.

    ``_handed_out`` holds a batch from the moment its task is built until its
    result arrives. One task at a time is not enough on its own:
    ``WorkPlanner.on_task_complete`` frees the inflight slot under its lock and
    only then calls the finder's callback, so the planner can run ``find_task``
    in between and re-issue the identical batch.

    ``_deferred`` holds what failed, or what the task reported as
    ``deferred``, for the life of the process. The planner sweeps
    continuously, so without it one row that cannot succeed would make the
    finder return a task on every cycle forever; a restart retries it.

    Subclasses set ``_IDS_PARAM`` (the task param holding the batch),
    ``_TRANSIENT`` (errors that teach nothing about the rows, such as
    ``TaskCancelledError``: the batch stays eligible) and ``_WHAT`` (the work,
    for the log).

    A picture finder mixes this in behind :class:`SimpleMissingFinder`, whose
    claims stand in for ``_handed_out``; its ``_fetch_candidates`` must skip
    ``_deferred`` itself, in the query alongside the suppressed ids and ahead
    of the ``LIMIT`` (a deferred set only grows, so dropping it from the rows
    afterwards needs a window that grows with it), and the claims are released
    after the deferral too. A deferred picture id holds the file it named and
    lapses once it names another or none: picture ids have no AUTOINCREMENT,
    so purging the newest pictures hands their ids to the next import, and a
    restore keeps these finders while ids come to name other pictures.
    """

    _IDS_PARAM: str
    _TRANSIENT: tuple
    _WHAT: str

    def __init__(self):
        super().__init__()
        self._deferred: set = set()
        self._handed_out: set = set()
        # Picture finders only: the file each deferred picture id named.
        self._deferred_files: dict = {}

    def _suppressed_picture_ids(self) -> set[int]:
        """The base's ids, once every deferral whose id changed picture lapses."""
        deferred = dict(self._deferred_files)
        if deferred:
            current = self._db.run_immediate_read_task(_file_paths, list(deferred))
            for picture_id, file_path in deferred.items():
                if picture_id not in current or current[picture_id] != file_path:
                    self._deferred_files.pop(picture_id, None)
                    self._deferred.discard(picture_id)
        return super()._suppressed_picture_ids()

    def _defer(self, ids) -> None:
        """Defer *ids*; a picture finder keeps only pictures still there."""
        if ids and isinstance(self, SimpleMissingFinder):
            files = self._db.run_immediate_read_task(_file_paths, list(ids))
            self._deferred_files.update(files)
            ids = files
        self._deferred.update(ids)

    def _take(self, fetch: Callable[[int], list], size: int, key=lambda item: item):
        """Up to *size* of ``fetch(limit)`` neither deferred nor out, now out.

        *limit* is *size* plus every id skipped, so a page full of skipped rows
        still yields a batch; *key* is an item's id.
        """
        skip = self._deferred | self._handed_out
        batch = [item for item in fetch(size + len(skip)) if key(item) not in skip]
        batch = batch[:size]
        self._handed_out.update(key(item) for item in batch)
        return batch

    def on_task_complete(self, task, error) -> None:
        """Release the batch, and defer what must not be handed out again."""
        ids = (getattr(task, "params", None) or {}).get(self._IDS_PARAM) or []
        try:
            if isinstance(error, self._TRANSIENT):
                logger.info(
                    "%s did not run for %d item(s): %s. They stay eligible.",
                    self._WHAT,
                    len(ids),
                    error,
                )
            elif error is not None:
                logger.warning(
                    "%s failed for %s: %s. Deferring them for the rest of this "
                    "session.",
                    self._WHAT,
                    ids,
                    error,
                )
                self._defer(ids)
            else:
                self._defer((getattr(task, "result", None) or {}).get("deferred", []))
        finally:
            # Released last: the planner may run `find_task` the moment the
            # batch is let go, and one released before its deferral is
            # recorded is handed straight back out. In a `finally`, so a
            # malformed result cannot strand the batch for the session.
            self._handed_out.difference_update(ids)
            super().on_task_complete(task, error)
