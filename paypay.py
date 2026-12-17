"""Yahoo!フリマ（舊名 PayPayフリマ；海外版叫 JDirectItems Fleamarket）搜尋與商品資料

網站本身有公開 JSON API，不用開瀏覽器，價格一律是日圓（從美國的 GitHub runner 連也一樣）。
- 搜尋：/api/v1/search?query=…&sort=openTime&order=DESC（order 要大寫才會偏向新上架；
  但結果仍混了相關度，不是嚴格照時間排，所以 monitor 會另外用 open_time 擋掉舊刊登）
- 商品：/api/item/v2/items/{id}
沒有拍賣，都是定價（可議價）。
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import requests

BASE = "https://paypayfleamarket.yahoo.co.jp"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": UA, "Referer": BASE + "/", "Accept-Language": "ja"}
ID_RE = re.compile(r"(?:paypayfleamarket\.yahoo\.co\.jp|jdirectitems\.com)[^\s]*?/item/([a-z]\d{6,})|^([a-ln-z]\d{6,})$")  # 單獨編號：m 開頭是 Mercari
# 商品狀態 key → 跟 Mercari 一樣的 1~6 編號（grade_estimator 用）
CONDITION_IDS = {"new": 1, "used10": 2, "used20": 3, "used40": 4, "used60": 5, "used80": 6}
JST = timezone(timedelta(hours=9))


def is_paypay(url_or_id: str) -> bool:
    return bool(ID_RE.search((url_or_id or "").strip()))


def item_id(url_or_id: str) -> str:
    m = ID_RE.search((url_or_id or "").strip())
    if not m:
        raise ValueError(f"看不出 Yahoo!フリマ 商品編號：{url_or_id}")
    return m.group(1) or m.group(2)


def item_url(iid: str) -> str:
    return f"{BASE}/item/{iid}"


def search(keyword: str, max_price: int | None = None, conditions: list[int] | None = None, results: int = 100) -> list[dict]:
    params = {"query": keyword, "results": results, "sort": "openTime", "order": "DESC", "itemStatus": "open"}
    if max_price:
        params["maxPrice"] = int(max_price)
    r = requests.get(f"{BASE}/api/v1/search", params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    out = []
    for it in r.json().get("items") or []:
        if it.get("itemStatus") != "OPEN":
            continue
        cid = CONDITION_IDS.get(it.get("condition"))
        if conditions and cid and cid not in conditions:
            continue
        price = it.get("price")
        out.append({
            "id": it["id"],
            "title": re.sub(r"\s+", " ", it.get("title") or "").strip(),
            "price": f"¥{price:,}" if isinstance(price, int) else "",
            "url": item_url(it["id"]),
            "auction": False,
            "open_time": it.get("openTime"),
            "source": "paypay",
            "thumb": it.get("thumbnailImageUrl"),
        })
    return out


def is_recent(open_time: str | None, days: float) -> bool:
    """openTime 在 days 天內才算新上架（搜尋結果不是嚴格照時間排，舊刊登偶爾會冒出來）"""
    if not open_time:
        return True
    try:
        t = datetime.fromisoformat(open_time)
    except ValueError:
        return True
    return datetime.now(JST) - t <= timedelta(days=days)


def fetch_listing(url_or_id: str) -> dict:
    iid = item_id(url_or_id)
    r = requests.get(f"{BASE}/api/item/v2/items/{iid}", headers=HEADERS, timeout=30)
    r.raise_for_status()
    d = r.json()
    cond = d.get("condition") or {}
    photos = [((m.get("content") or {}).get("url")) for m in d.get("media") or [] if m.get("type") == "IMAGE"]
    photos = [u for u in photos if u] or [i.get("url") for i in d.get("images") or [] if i.get("url")]
    return {
        "id": iid,
        "url": item_url(iid),
        "title": d.get("title") or "",
        "price": d.get("price"),
        "condition": CONDITION_IDS.get(cond.get("key")) or cond.get("text"),
        "description": d.get("description") or "",
        "photos": photos,
        "auction": None,
        "status": d.get("status"),
        "source": "paypay",
    }
