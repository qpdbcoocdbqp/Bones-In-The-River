from __future__ import annotations

from factcheck.module.models import Annotation


def sentence_ids(annotation: Annotation) -> set[str]:
    return {r.sentence.id for block in annotation.blocks for r in block.results}
