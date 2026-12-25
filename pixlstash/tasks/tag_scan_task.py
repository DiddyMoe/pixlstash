"""Background near-neighbour scan of one tag.

Queued by ``POST /tag_suggestions/scan``. The scan compares every scanned
picture's embedding with every other one, so it takes minutes on a large
library; it runs on the shared task runner's CPU queue and its suspects land in
the ``GET /tag_suggestions`` queue.
"""

from pixlstash.pixl_logging import get_logger
from pixlstash.services import tag_scan_service
from pixlstash.tasks.base_task import BaseTask, QueueType, TaskPriority

logger = get_logger(__name__)


class TagScanTask(BaseTask):
    """Run :func:`tag_scan_service.scan_tag` for one tag.

    CPU queue: numpy over stored embeddings, no model. HIGH priority:
    user-triggered, but a batch job that shouldn't preempt interactive tasks.
    """

    def __init__(self, vault, tag: str, project: str | None):
        super().__init__(
            task_type="TagScanTask", params={"tag": tag, "project": project}
        )
        self._vault = vault

    @property
    def priority(self) -> TaskPriority:
        return TaskPriority.HIGH

    @property
    def queue_type(self) -> QueueType:
        return QueueType.CPU

    def _run_task(self) -> dict:
        result = tag_scan_service.scan_tag(
            self._vault, self.params["tag"], project=self.params["project"]
        )
        logger.info(
            "Tag scan of %r completed: %s suspects in %s pictures",
            self.params["tag"],
            result.get("count"),
            result.get("scanned"),
        )
        return result
