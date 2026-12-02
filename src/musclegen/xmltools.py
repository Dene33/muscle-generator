import re
from pathlib import Path
from xml.etree.ElementTree import Element

import numpy as np
from defusedxml import ElementTree


def parse(path: Path) -> Element:
    text = Path(path).read_text(errors="replace")
    text = re.sub(r"(</?\w+)::", r"\1_", text)
    return ElementTree.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", text))


def nums(text: str | None) -> np.ndarray | None:
    if not text or not text.split():
        return None
    return np.array([float(x) for x in text.split()])


def first_num(element: Element, tag: str) -> float | None:
    values = nums(element.findtext(tag))
    return None if values is None else float(values[0])
