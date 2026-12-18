import json
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone

from app.observability.models import *


def make_to_file_sink(file_path: str | Path) -> Sink:
    path = Path(file_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = path.with_name(f"{timestamp}_{path.stem}_{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)

    def to_file(s: Span) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(s)) + "\n")

    return to_file
