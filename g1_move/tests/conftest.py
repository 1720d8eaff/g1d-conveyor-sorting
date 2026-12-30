"""把 known_failures.txt 登记的用例标成预期失败，每条都写明原因。"""
from pathlib import Path

import pytest


def load_known_failures():
    reasons, reason = {}, ""
    for line in (Path(__file__).parent / "known_failures.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            reason = line[1:].strip()
        elif line:
            reasons[line] = reason
    return reasons


def pytest_collection_modifyitems(items):
    known = load_known_failures()
    for item in items:
        name = item.nodeid.split("tests/")[-1]
        if name in known:
            item.add_marker(pytest.mark.xfail(reason=known[name], strict=False))
