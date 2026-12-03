"""Task that computes text_score for pictures."""

import time
from typing import Collection

from sqlalchemy import func
from sqlmodel import Session, select

from pixlstash.database import DBPriority
from pixlstash.db_models.picture import Picture
from pixlstash.db_models.quality import Quality
from pixlstash.tasks.base_task import BaseTask, TaskPriority
from pixlstash.utils.image_processing.image_utils import ImageUtils
from pixlstash.utils.sql_chunking import not_in_json
from pixlstash.pixl_logging import get_logger

logger = get_logger(__name__)


class TextScoreTask(BaseTask):
    """Task that fills in text_score on Picture rows.

    Runs at low priority and is fully independent of QualityTask - it reads
    picture.text_score IS NULL and writes directly to the picture table.
    """

    BATCH_SIZE = 64
    SCAN_LIMIT = 512
    # The thresholds in Quality._calculate_text_score were set on images whose
    # longest side is 512 px.
    MAX_SIDE = 512

    @property
    def priority(self) -> TaskPriority:
        return TaskPriority.LOW

    def __init__(self, database, pictures: list):
        picture_ids = [pic.id for pic in (pictures or []) if getattr(pic, "id", None)]
        super().__init__(
            task_type="TextScoreTask",
            params={
                "picture_ids": picture_ids,
                "batch_size": len(picture_ids),
            },
        )
        self._db = database
        self._pictures = pictures or []

    def _run_task(self):
        start = time.time()
        updates: list[tuple[int, float]] = []

        for pic in self._pictures:
            file_path = ImageUtils.resolve_picture_path(
                self._db.image_root, pic.file_path
            )
            img = ImageUtils.load_image_reduced(str(file_path), self.MAX_SIDE)
            if img is None and self._db.unprocessable_images.hold_unreadable(
                pic.id, str(file_path), reason="text score source could not be read"
            ):
                continue
            if img is None:
                score = -1.0
            else:
                try:
                    score = float(Quality._calculate_text_score(img))
                except Exception as exc:
                    logger.warning(
                        "text_score calculation failed for picture_id=%s: %s",
                        pic.id,
                        exc,
                    )
                    score = -1.0
            updates.append((int(pic.id), score))

        if not updates:
            return {"changed_count": 0, "changed": []}

        changed = self._db.run_task(
            TextScoreTask._persist_text_scores,
            updates,
            priority=DBPriority.LOW,
        )

        logger.debug(
            "TextScoreTask completed in %.2fs with %s updates",
            time.time() - start,
            len(changed or []),
        )
        return {"changed_count": len(changed or []), "changed": changed or []}

    @staticmethod
    def _persist_text_scores(
        session: Session, updates: list[tuple[int, float]]
    ) -> list:
        """Write text_score values directly to Picture rows in a single transaction."""
        changed = []
        pictures = {
            pic.id: pic
            for pic in session.exec(
                select(Picture).where(Picture.id.in_([pid for pid, _ in updates]))
            ).all()
        }
        for picture_id, score in updates:
            pic = pictures.get(picture_id)
            if pic is None:
                continue
            pic.text_score = score
            session.add(pic)
            changed.append((Picture, picture_id, "text_score", score))
        session.commit()
        return changed

    @staticmethod
    def find_pictures_missing_text_score(
        session: Session, limit: int, exclude_ids: Collection[int] = frozenset()
    ) -> list:
        """Return non-deleted pictures whose text_score is NULL.

        *exclude_ids* are left out ahead of the ``LIMIT``.
        """
        return session.exec(
            select(Picture)
            .where(Picture.text_score.is_(None))
            # Not ``IS 0``, which beats the text-score index ("Probe cost").
            .where(Picture.deleted.is_not(True))
            .where(Picture.file_path.is_not(None))
            .where(not_in_json(Picture.id, exclude_ids))
            .limit(limit)
        ).all()

    @staticmethod
    def count_missing_text_score(
        session: Session, suppressed_ids: Collection[int] = frozenset()
    ) -> int:
        """Return the number of pictures still missing text_score.

        *suppressed_ids* are not counted, since the finder will not hand them out.
        """
        result = session.exec(
            select(func.count())
            .select_from(Picture)
            .where(Picture.text_score.is_(None))
            # Not ``IS 0``, which beats the text-score index ("Probe cost").
            .where(Picture.deleted.is_not(True))
            .where(Picture.file_path.is_not(None))
            .where(not_in_json(Picture.id, suppressed_ids))
        ).one()
        if isinstance(result, (tuple, list)):
            return result[0]
        return result or 0
