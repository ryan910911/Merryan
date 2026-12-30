"""Telegram 連線出錯時：重試、不讓整輪監控掛掉、沒送出的商品下一輪再送"""
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import monitor  # noqa: E402


class Resp:
    ok = True
    status_code = 200
    text = ""


@pytest.fixture
def tg(monkeypatch):
    """假的 Telegram：outcomes 依序是每次呼叫的結果（True＝成功、例外＝丟出）；用完後看 default"""
    class Fake:
        calls: list[str] = []
        outcomes: list = []
        default = True

        def post(self, url, **kw):
            self.calls.append(url.rsplit("/", 1)[1])
            out = self.outcomes.pop(0) if self.outcomes else self.default
            if isinstance(out, Exception):
                raise out
            return Resp()

    fake = Fake()
    fake.calls, fake.outcomes = [], []
    monkeypatch.setattr(monitor, "TG_TOKEN", "t")
    monkeypatch.setattr(monitor, "TG_CHAT", "c")
    monkeypatch.setattr(monitor.requests, "post", fake.post)
    monkeypatch.setattr(monitor.time, "sleep", lambda s: None)
    monkeypatch.setattr(monitor, "TG_DOWN", [False], raising=False)
    monkeypatch.setattr(monitor, "PAYPAY_KNOWN", set())
    monkeypatch.setattr(monitor, "cover_photo", lambda r: b"img")
    return fake


RESET = requests.exceptions.ConnectionError("Connection reset by peer")
TIMEOUT = requests.exceptions.ReadTimeout("Read timed out")


def run(seen, ids, key="k"):
    results = [{"id": i, "title": "card", "price": "¥100", "url": f"u/{i}"} for i in ids]
    item = {"name": "k", "keyword": "card"}
    return monitor.handle_results(None, key, "k", item, results, seen, None, None, {}, [], 0.2, "")


@pytest.mark.parametrize("err", [RESET, TIMEOUT])
def test_one_dropped_connection_is_retried(tg, err):
    tg.outcomes = [err]
    seen = {"k": ["old"]}
    assert run(seen, ["m1"]) == 1
    assert tg.calls == ["sendPhoto", "sendPhoto"]
    assert "m1" in seen["k"]


def test_telegram_down_keeps_items_for_next_run(tg):
    tg.default = RESET
    seen = {"k": ["old"]}
    assert run(seen, ["m1", "m2", "old"]) == 0
    assert seen["k"] == ["old"]
    assert len(tg.calls) == 3  # 斷定連不上後不再逐件重試，免得拖過 20 分鐘上限

    tg.default = True
    monitor.TG_DOWN[0] = False
    assert run(seen, ["m1", "m2", "old"]) == 2
    assert set(seen["k"]) == {"m1", "m2", "old"}


def test_undelivered_yahoo_item_is_not_marked_known(tg):
    tg.default = RESET
    key = "k " + monitor.PAYPAY_SUFFIX
    seen = {key: ["old"]}
    run(seen, ["z1"], key)
    assert seen[key] == ["old"]
    assert "z1" not in monitor.PAYPAY_KNOWN


def test_album_failure_does_not_crash(tg):
    tg.default = RESET
    monitor.notify_album([b"a", b"b"], "x")
    monitor.TG_DOWN[0] = False
    monitor.notify_album([b"a"], "x")
    monitor.notify("x")
