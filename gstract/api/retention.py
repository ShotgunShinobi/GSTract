"""Retention: delete uploaded files older than the retention period (results stay, the file goes)."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

from sqlalchemy import select

from gstract.api import db
from gstract.settings import settings
from gstract.worker.jobs import preview_dir


def purge_old_uploads(days: int | None = None) -> int:
    days = settings().retention_days if days is None else days
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    n = 0
    with db.session() as s:
        docs = s.scalars(select(db.Document).where(db.Document.purged_at.is_(None))).all()
        for d in docs:
            created = d.created_at if d.created_at.tzinfo else d.created_at.replace(tzinfo=dt.UTC)
            if created >= cutoff:
                continue
            if d.storage_path:
                Path(d.storage_path).unlink(missing_ok=True)
            shutil.rmtree(preview_dir(d.id), ignore_errors=True)
            d.storage_path, d.purged_at = None, dt.datetime.now(dt.UTC)
            n += 1
        s.commit()
    return n
