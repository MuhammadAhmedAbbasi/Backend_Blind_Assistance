"""Local source of supported medicine names; never derive names from an LLM."""

import json
from enum import Enum
from pathlib import Path

NO_MATCH = "无匹配项"
NOTHING_DETECTED = "未检测到任何东西"
MEDICINE_PATH = Path(__file__).resolve().parents[1] / "drug_knowledge.json"


def load_medicines():
    with MEDICINE_PATH.open(encoding="utf-8") as source:
        return json.load(source)["main"]


SUPPORTED_MEDICINES = tuple(
    entry["药品名称"] for entry in load_medicines()
    if entry["药品名称"] not in {NO_MATCH, NOTHING_DETECTED}
)
MedicineName = Enum(
    "MedicineName",
    {f"NAME_{index}": name for index, name in enumerate((*SUPPORTED_MEDICINES, NO_MATCH))},
    type=str,
)
