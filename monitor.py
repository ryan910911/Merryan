
"""Mercari ＋ Yahoo!フリマ（JDirectItems Fleamarket）新上架監控 -> Telegram 通知

流程：每個品項用「最新上架」排序搜尋 -> 與 seen.json 比對 -> 新商品推送。
第一次看到某品項時只記錄、不通知，避免一次洗版。
品項有設定 card（對應 cards.yaml）時，會打開商品頁估鑑定分數機率與期望值，
把判斷附在通知裡（見 ev_check.py）。
"""
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlencode

import requests
import yaml
from playwright.sync_api import sync_playwright

from listing import parse_price, set_fallback_rates, strip_price, watch_conversion_rate

ROOT = Path(__file__).parent
BASE = "https://jp.mercari.com"
SEEN_PATH = ROOT / "seen.json"
MAX_SEEN_PER_ITEM = 500
MAX_NOTIFY_PER_ITEM = 10
MAX_EV_PER_RUN = 15  # 每輪最多深入評估幾件（每件要開商品頁、下載照片）
TIME_BUDGET = 11 * 60  # 每輪最多跑幾秒；沒輪到的品項下一輪從這裡接著跑
CURSOR_KEY = "__cursor__"  # seen.json 裡記錄下一輪從第幾個品項開始

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TG_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "")


TG_TRIES = 3
TG_DOWN = [False]  # 這一輪已確定連不上 Telegram：不再逐件重試，免得拖過 job 時間上限


def tg_post(method: str, **kwargs) -> requests.Response | None:
    """呼叫 Telegram；連線中斷或逾時會重試。連不上回傳 None，不丟例外（否則整輪掛掉、seen.json 也沒存到）"""
    if TG_DOWN[0]:
        return None
    for i in range(TG_TRIES):
        try:
            return requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/{method}", **kwargs)
        except requests.RequestException as e:
            # 只印類型：例外訊息可能含有帶 token 的網址
            print(f"Telegram 連線失敗（{method} 第 {i + 1}/{TG_TRIES} 次）: {type(e).__name__}")
            if i + 1 < TG_TRIES:
                time.sleep(2 * (i + 1))
    TG_DOWN[0] = True
    print("::warning::連不上 Telegram，這一輪不再發送；沒送出的商品下一輪再送")
    return None


# 以下 notify 系列回傳 False 代表連不上 Telegram、沒送出
def notify(text: str) -> bool:
    if not (TG_TOKEN and TG_CHAT):
        print("[DRY-RUN]", text)
        return True
    r = tg_post(
        "sendMessage",
        json={"chat_id": TG_CHAT, "text": text, "disable_web_page_preview": False},
        timeout=20,
    )
    if r is None:
        return False
    if not r.ok:
        print("Telegram 發送失敗:", r.status_code, r.text)
    return True


def _caption(caption: str) -> tuple[str, bool]:
    """Telegram 圖片說明上限 1024 字：太長就截斷，回傳 (說明, 是否要另外補送全文)"""
    return (caption, False) if len(caption) <= 1000 else (caption[:990] + "…", True)


def notify_photo(img: bytes, caption: str, filename: str = "ev.png") -> bool:
    """送圖片＋說明；說明超過 Telegram 上限（1024 字）時另外補送全文"""
    if not (TG_TOKEN and TG_CHAT):
        print("[DRY-RUN photo]", caption)
        return True
    short, more = _caption(caption)
    mime = "image/png" if filename.endswith(".png") else "image/jpeg"
    r = tg_post(
        "sendPhoto",
        data={"chat_id": TG_CHAT, "caption": short},
        files={"photo": (filename, img, mime)},
        timeout=30,
    )
    if r is None:
        return False
    if not r.ok:
        print("Telegram 圖片發送失敗:", r.status_code, r.text)
        return notify(caption)
    if more:
        notify(caption)
    return True


def notify_alert(msg: str, cover: bytes | None, report: bytes | None) -> bool:
    """新上架通知：商品主圖（＋EV 報告圖）跟文字一起送，不用點進去看"""
    if cover and report:
        if not (TG_TOKEN and TG_CHAT):
            print("[DRY-RUN cover+report]", msg)
            return True
        short, more = _caption(msg)
        media = [{"type": "photo", "media": "attach://cover", "caption": short},
                 {"type": "photo", "media": "attach://report"}]
        r = tg_post("sendMediaGroup",
                    data={"chat_id": TG_CHAT, "media": json.dumps(media)},
                    files={"cover": ("cover.jpg", cover, "image/jpeg"),
                           "report": ("ev.png", report, "image/png")}, timeout=60)
        if r is None:
            return False
        if r.ok:
            if more:
                notify(msg)
            return True
        print("Telegram 主圖＋報告發送失敗:", r.status_code, r.text)
        return notify_photo(report, msg)
    if report:
        return notify_photo(report, msg)
    if cover:
        return notify_photo(cover, msg, "cover.jpg")
    return notify(msg)


def cover_photo(r: dict) -> bytes | None:
    """下載商品第一張照片（Mercari 原圖 _1.jpg；Yahoo!フリマ 用搜尋結果的縮圖）"""
    from listing import download_photos

    url = r.get("thumb") or (f"https://static.mercdn.net/item/detail/orig/photos/{r['id']}_1.jpg"
                             if str(r.get("id", "")).startswith("m") else None)
    if not url:
        return None
    got = download_photos([url], limit=1)
    return got[0] if got else None


def notify_album(images: list[bytes], caption: str = "") -> None:
    """一次送多張標註照片（Telegram 相簿最多 10 張）"""
    if not images:
        return
    if not (TG_TOKEN and TG_CHAT):
        print(f"[DRY-RUN album] {len(images)} 張", caption)
        return
    images = images[:10]
    if len(images) == 1:
        r = tg_post("sendPhoto",
                    data={"chat_id": TG_CHAT, "caption": caption},
                    files={"photo": ("p0.jpg", images[0], "image/jpeg")}, timeout=30)
    else:
        media = [{"type": "photo", "media": f"attach://p{i}"} for i in range(len(images))]
        media[0]["caption"] = caption
        r = tg_post("sendMediaGroup",
                    data={"chat_id": TG_CHAT, "media": json.dumps(media)},
                    files={f"p{i}": (f"p{i}.jpg", b, "image/jpeg") for i, b in enumerate(images)}, timeout=60)
    if r is not None and not r.ok:
        print("Telegram 相簿發送失敗:", r.status_code, r.text)


def build_url(item: dict, defaults: dict) -> str:
    conditions = item.get("conditions", defaults["conditions"])
    params = {
        "keyword": item["keyword"],
        "status": "on_sale",
        "sort": "created_time",
        "order": "desc",
        "item_condition_id": ",".join(map(str, conditions)),
    }
    max_price = item.get("max_price", defaults.get("max_price"))
    if max_price:
        params["price_max"] = max_price
    return f"{BASE}/search?{urlencode(params)}"


def scrape(page, url: str) -> list[dict]:
    # 搜尋頁會呼叫 entities:search，回傳的每件商品有 auction 欄位（頁面上藍色「オークション」標籤）；
    # 網頁卡片本身看不出來，所以從 API 回應記下哪些是拍賣
    auction_ids: set[str] = set()

    def on_response(resp):
        if "entities:search" not in resp.url:
            return
        try:
            for it in resp.json().get("items") or []:
                if it.get("auction"):
                    auction_ids.add(it.get("id"))
        except Exception:
            pass

    page.on("response", on_response)
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        try:
            page.wait_for_selector('a[href*="/item/m"]', timeout=12000)
        except Exception:
            return []  # 沒結果，或被擋
        page.wait_for_timeout(500)  # 讓 API 回應的處理跑完
    finally:
        try:
            page.remove_listener("response", on_response)
        except Exception:
            pass

    found: dict[str, dict] = {}
    for a in page.query_selector_all('a[href*="/item/m"]'):
        href = a.get_attribute("href") or ""
        m = re.search(r"/item/(m\d+)", href)
        if not m or m.group(1) in found:
            continue
        text = (a.get_attribute("aria-label") or a.inner_text() or "")
        text = re.sub(r"\s+", " ", text).strip()
        yen = parse_price(text)  # 海外連線會顯示 US$，換回日圓
        price_txt = f"¥{yen:,}" if yen else ""
        found[m.group(1)] = {
            "id": m.group(1),
            "title": strip_price(text) or text,
            "price": price_txt,
            "url": f"{BASE}/item/{m.group(1)}",
            "auction": m.group(1) in auction_ids,
        }
    return list(found.values())[:40]


# 保留給特定買家的刊登（「○○様専用」「ウ*様 ピカチュウ…」「取り置き」），別人買不到
RESERVED_RE = re.compile(r"専用|取り?置き?|(?:^|\s)\S{0,12}(?<![仕模])様(?=\s|$)")
SKIP_AUCTIONS = [True]  # main() 依 config 設定
LIVE_CACHE: dict = {}  # 同一輪同一張卡只查一次近期成交


def ev_message(ctx, ev_cfg: dict, item: dict, card_key: str, r: dict, fallback: str) -> tuple[str, bool, bytes | None, list]:
    """打開商品頁做 EV 評估，回傳 (文字, 是否值得, 報告圖, 有瑕疵的標註照片)；失敗就退回原本的簡單通知"""
    from ev_check import card_profile, evaluate_listing, format_message, fx_summary, is_worth
    from ev_report import annotated_photos, render_report
    from listing import download_photos, fetch_listing

    page = ctx.new_page()
    try:
        if r.get("source") == "paypay":
            import paypay

            listing = paypay.fetch_listing(r["id"])
            if listing.get("status") not in (None, "OPEN"):  # 搜尋後到評估前就賣掉了
                return None, False, None, []
        else:
            listing = fetch_listing(page, r["id"])
        listing["price"] = listing.get("price") or int(re.sub(r"\D", "", r["price"]) or 0) or None
        photos = download_photos(listing["photos"])
        # 卡種有 sold_keyword 就用它查成交（品項是「ADV-P」這類廣泛搜尋時，直接用品項關鍵字會撈不到這張卡）
        keyword = card_profile(ev_cfg, card_key).get("sold_keyword") or item["keyword"]
        cache_key = (keyword, card_key)
        if cache_key not in LIVE_CACHE:
            try:
                from market import live_prices

                LIVE_CACHE[cache_key] = live_prices(page, keyword, card_profile(ev_cfg, card_key)["match"])
            except Exception as e:
                print(f"[{item['name']}] 查近期成交失敗: {e}")
                LIVE_CACHE[cache_key] = None
        if listing.get("auction") and SKIP_AUCTIONS[0]:  # 搜尋 API 沒標到、商品頁才看出是拍賣
            return None, False, None, []
        est, ev = evaluate_listing(ev_cfg, card_key, listing, photos, live=LIVE_CACHE[cache_key])
        name = card_profile(ev_cfg, card_key).get("name", item["name"])
        jpy = ev_cfg["fx"]["JPY"]
        worth = is_worth(listing, ev, jpy)  # 拍賣看出價上限是否高於目前出價
        try:
            png = render_report(name, listing, est, ev, photos, jpy_rate=jpy)
            album = annotated_photos(photos, est)
        except Exception as e:
            print(f"[{item['name']}] 報告圖產生失敗: {e}")
            png, album = None, []
        return format_message(name, listing, est, ev, jpy_rate=jpy, fx_note=fx_summary(ev_cfg)), worth, png, album
    except Exception as e:
        print(f"[{item['name']}] EV 評估失敗: {e}")
        return fallback + "\n（EV 評估失敗）", True, None, []
    finally:
        page.close()


PAYPAY_SUFFIX = "@Yahoo!フリマ"
PAYPAY_TAG = "【Yahoo!フリマ／JDirectItems】"
PAYPAY_RECENT_DAYS = 3  # Yahoo!フリマ 搜尋不是嚴格照時間排，只通知幾天內上架的
EV_COUNT = [0]
PAYPAY_KNOWN: set[str] = set()  # main() 開頭從 seen.json 所有 Yahoo!フリマ 品項載入


def keyword_in_title(keyword: str, title: str) -> bool:
    norm = lambda t: unicodedata.normalize("NFKC", t).lower()
    t = norm(title)
    return all(w in t for w in norm(keyword).split())


def handle_results(ctx, key: str, name: str, item: dict, results: list[dict], seen: dict, ev_cfg, pick_card,
                   defaults: dict, exclude: list[str], jpy_twd: float, tag: str) -> int:
    """比對 seen、過濾、做 EV 評估並通知；回傳通知件數。key 是 seen.json 的鍵，name 是顯示用品項名"""
    skip_auctions = SKIP_AUCTIONS[0]
    first_time = key not in seen
    known = set(seen.get(key, []))
    is_pp = key.endswith(PAYPAY_SUFFIX)
    if is_pp:
        # Yahoo!フリマ 搜尋會用語意（向量）擴大結果，同一件常被好幾個品項搜到：跨品項只通知一次
        known |= PAYPAY_KNOWN
        PAYPAY_KNOWN.update(r["id"] for r in results)
    fresh = [r for r in results if r["id"] not in known]
    shown = 0
    unsent: set[str] = set()  # 連不上 Telegram 沒送出的商品：不記進 seen，下一輪再送
    if not first_time:
        for r in fresh:
            if any(w in r["title"].lower() for w in exclude):
                continue
            if RESERVED_RE.search(r["title"]):
                continue
            if r.get("auction") and skip_auctions:  # 2026-11-15 ryan：拍賣起標價都很好看，先全部排除
                continue
            if r.get("source") == "paypay":
                import paypay

                if not paypay.is_recent(r.get("open_time"), PAYPAY_RECENT_DAYS):
                    continue
            if shown >= MAX_NOTIFY_PER_ITEM:
                break
            yen = parse_price(r["price"])
            twd = f"（約台幣 {yen * jpy_twd:,.0f} 元）" if yen and jpy_twd else ""
            msg = f"🆕 {tag}{name}\n{r['title']}\n{r['price']}{twd}\n{r['url']}"
            png, album = None, []
            card_key = pick_card(ev_cfg, item.get("card", defaults.get("card")), r["title"]) if ev_cfg else None
            if item.get("only_matched") and not card_key:  # 廣泛搜尋：對不到 cards.yaml 的卡就不通知
                continue
            if is_pp and not card_key and not keyword_in_title(item["keyword"], r["title"]):
                continue  # Yahoo!フリマ 語意搜尋帶進來、標題沒有關鍵字又對不到卡的雜訊
            if TG_DOWN[0]:
                unsent.add(r["id"])
                continue
            if card_key and EV_COUNT[0] < MAX_EV_PER_RUN:
                EV_COUNT[0] += 1
                msg, worth, png, album = ev_message(ctx, ev_cfg, item, card_key, r, msg)
                if msg is None:
                    print(f"[{name}] {r['id']} 是拍賣或已售出，略過")
                    continue
                if tag:
                    msg = f"{tag}\n{msg}"
                if not worth and item.get("ev_notify", defaults.get("ev_notify")) == "worth_only":
                    print(f"[{name}] {r['id']} EV 不划算，略過通知")
                    continue
            if not notify_alert(msg, cover_photo(r), png):
                unsent.add(r["id"])
                continue
            notify_album(album, f"偵測到瑕疵的照片（紅圈＝白點／白邊，線框＝刮痕或疑似摺痕）\n{r['url']}")
            shown += 1

    if is_pp:
        PAYPAY_KNOWN.difference_update(unsent)
    ids = [r["id"] for r in results if r["id"] not in unsent]
    merged = ids + [i for i in seen.get(key, []) if i not in set(ids)]
    seen[key] = merged[:MAX_SEEN_PER_ITEM]
    return shown


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    defaults = cfg["defaults"]
    exclude = [w.lower() for w in defaults.get("exclude_words", [])]
    paused = [w for w in (defaults.get("paused_pokemon") or []) if w]
    exclude += [w.lower() for w in paused]  # 暫停的寶可夢：廣泛搜尋抓到也不通知
    SKIP_AUCTIONS[0] = defaults.get("skip_auctions", True)
    # 要搜哪些平台：mercari、paypay（Yahoo!フリマ = JDirectItems Fleamarket）
    sources = defaults.get("sources") or ["mercari"]
    seen: dict[str, list[str]] = (
        json.loads(SEEN_PATH.read_text(encoding="utf-8")) if SEEN_PATH.exists() else {}
    )

    for k, ids in seen.items():
        if k.endswith(PAYPAY_SUFFIX):
            PAYPAY_KNOWN.update(ids)
    total_results = 0
    paypay_total = 0
    paypay_errors = 0
    new_count = 0
    ev_cfg = None
    pick_card = None
    if defaults.get("card") or any(item.get("card") for item in cfg["items"]):
        from ev_check import load_ev_config, pick_card

        ev_cfg = load_ev_config()
        set_fallback_rates(ev_cfg.get("fx") or {})  # 還沒抓到 Mercari 匯率前的備用值
    jpy_twd = float(((ev_cfg or {}).get("fx") or {}).get("JPY") or 0)  # 1 日圓 = 多少台幣

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            locale="ja-JP",
            timezone_id="Asia/Tokyo",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        watch_conversion_rate(ctx)
        # 搜尋頁不需要圖片、字型，擋掉加快速度
        ctx.route(
            re.compile(r".*\.(png|jpe?g|webp|gif|svg|woff2?|ttf)(\?.*)?$"),
            lambda route: route.abort(),
        )
        page = ctx.new_page()

        items = [
            item for item in cfg["items"]
            if not item.get("paused") and not any(w in f"{item['name']} {item['keyword']}" for w in paused)
        ]
        start = (seen.get(CURSOR_KEY) or [0])[0] % max(len(items), 1)
        order = items[start:] + items[:start]
        began = time.monotonic()
        done = 0
        for item in order:
            if time.monotonic() - began > TIME_BUDGET:
                print(f"超過時間預算，剩下 {len(order) - done} 個品項下一輪再跑")
                break
            done += 1
            key = item["name"]
            if "mercari" in sources:
                try:
                    results = scrape(page, build_url(item, defaults))
                except Exception as e:  # 單一品項失敗不影響其他
                    print(f"[{key}] 抓取失敗: {e}")
                    results = None
                if results is not None:
                    total_results += len(results)
                    print(f"[{key}] 抓到 {len(results)} 件")
                    new_count += handle_results(ctx, key, key, item, results, seen, ev_cfg, pick_card, defaults, exclude, jpy_twd, "")

            if "paypay" in sources:  # 同一個品項也搜 Yahoo!フリマ（JDirectItems Fleamarket），seen 分開記
                pkey = f"{key} {PAYPAY_SUFFIX}"
                try:
                    import paypay

                    conditions = item.get("conditions", defaults["conditions"])
                    pres = paypay.search(item["keyword"], item.get("max_price", defaults.get("max_price")), conditions)
                    paypay_total += len(pres)
                    print(f"[{key}] Yahoo!フリマ 抓到 {len(pres)} 件")
                    new_count += handle_results(ctx, pkey, key, item, pres, seen, ev_cfg, pick_card, defaults, exclude, jpy_twd, PAYPAY_TAG)
                except Exception as e:
                    paypay_errors += 1
                    print(f"[{key}] Yahoo!フリマ 抓取失敗: {e}")

            time.sleep(random.uniform(1, 2))

        seen[CURSOR_KEY] = [(start + done) % max(len(items), 1)]
        browser.close()

    # 全部品項都 0 筆，八成是被 Mercari 擋掉或頁面改版
    if "mercari" in sources and total_results == 0:
        notify("⚠️ Mercari 監控：這次所有品項都抓到 0 件，可能被擋或網頁改版，請檢查。")
    # Yahoo!フリマ：每個品項都失敗（被擋或 API 改版）才提醒；單純 0 件是正常的（很多卡號在那邊沒人賣）
    if "paypay" in sources and done and paypay_errors >= done:
        notify("⚠️ Yahoo!フリマ（JDirectItems）監控：這次所有品項都抓取失敗，可能被擋或 API 改版，請檢查。")

    SEEN_PATH.write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成：新通知 {new_count} 件")


if __name__ == "__main__":
    main()
