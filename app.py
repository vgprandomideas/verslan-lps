import os, json, time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ============================================================
# CONFIG
# ============================================================
GAMMA = "https://gamma-api.polymarket.com"
CLOB  = "https://clob.polymarket.com"

DATA_DIR = "lps_vm_isolated"

START_CASH = 100_000.0
MIN_IM_PCT = 2.0

# Liquidation: if equity <= 5% of posted (i.e. 95% used)
LIQ_USED = 0.95
LIQ_REMAIN = 1.0 - LIQ_USED  # 0.05

# Your requirement:
PAGES = 10
PAGE_SIZE = 25
DISCOVERY_COUNT = PAGES * PAGE_SIZE  # 250

# Filter requirement:
MIN_YES_PROB = 0.10  # 10%

# Data usage controls:
DISCOVERY_TTL_SEC = 900  # 15 minutes cache
DEFAULT_REFRESH_MS = 7000  # light on data; you can change in sidebar

# Price fetching limits
MAX_WORKERS = 6
MID_TIMEOUT = 6
RETRY_ON_FAIL = 1

# Duration options (month = 30 days deterministic)
DURATION_OPTIONS: Dict[str, int] = {
    "15 minutes": 15 * 60,
    "30 minutes": 30 * 60,
    "60 minutes": 60 * 60,
    "90 minutes": 90 * 60,
    "120 minutes": 120 * 60,
    "6 hours": 6 * 3600,
    "12 hours": 12 * 3600,
    "24 hours": 24 * 3600,
    "2 days": 2 * 86400,
    "5 days": 5 * 86400,
    "10 days": 10 * 86400,
    "1 month": 30 * 86400,
    "2 months": 60 * 86400,
    "3 months": 90 * 86400,
    "4 months": 120 * 86400,
    "5 months": 150 * 86400,
    "6 months": 180 * 86400,
}
DEFAULT_DURATION = "60 minutes"
MAX_OPEN_SWAPS = 30

# ============================================================
# HELPERS
# ============================================================
def ensure(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def rjson(p: str, default: Any) -> Any:
    if not os.path.exists(p):
        return default
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def wjson(p: str, data: Any) -> None:
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)

def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default

def plist(x: Any) -> List[Any]:
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                v = json.loads(s)
                return v if isinstance(v, list) else []
            except Exception:
                return []
        return [p.strip() for p in s.split(",") if p.strip()]
    return []

def fmt_ts(ts: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    except Exception:
        return ""

def normalize_prob(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if 0 <= v <= 1:
        return v
    if 1 < v <= 100:
        return v / 100.0
    if 100 < v <= 10000:
        return v / 10000.0
    return None

# ============================================================
# HTTP SESSION
# ============================================================
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Verslan-LPS/1.0"})

# ============================================================
# POLYMARKET API (Gamma + CLOB)
# ============================================================
def fetch_markets(limit: int, offset: int) -> List[Dict[str, Any]]:
    r = SESSION.get(
        f"{GAMMA}/markets",
        params={"active": "true", "closed": "false", "limit": limit, "offset": offset},
        timeout=12,
    )
    r.raise_for_status()
    j = r.json()
    return j if isinstance(j, list) else []

def fetch_pages_fixed(pages: int, page_size: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    offset = 0
    for _ in range(pages):
        page = fetch_markets(page_size, offset)
        if not page:
            break
        out.extend(page)
        offset += page_size
        if len(page) < page_size:
            break
    return out

def fetch_events(ids: List[int]) -> Dict[int, Dict[str, Any]]:
    if not ids:
        return {}
    r = SESSION.get(f"{GAMMA}/events", params=[("id", int(i)) for i in ids], timeout=12)
    r.raise_for_status()
    j = r.json()
    out: Dict[int, Dict[str, Any]] = {}
    if isinstance(j, list):
        for e in j:
            try:
                out[int(e["id"])] = e
            except Exception:
                pass
    return out

def get_event_id(m: Dict[str, Any]) -> Optional[int]:
    ev = m.get("events") or []
    if not isinstance(ev, list) or not ev:
        return None
    try:
        return int(ev[0].get("id"))
    except Exception:
        return None

def yes_token(m: Dict[str, Any]) -> Optional[str]:
    outs = [str(x) for x in plist(m.get("outcomes"))]
    tids = [str(x) for x in plist(m.get("clobTokenIds"))]
    if outs and tids and len(outs) == len(tids):
        for o, t in zip(outs, tids):
            if o.strip().upper() == "YES":
                return t
    return tids[0] if tids else None

def gamma_yes(m: Dict[str, Any]) -> Optional[float]:
    outs = [str(x) for x in plist(m.get("outcomes"))]
    ps = plist(m.get("outcomePrices"))
    if outs and ps and len(outs) == len(ps):
        for o, p in zip(outs, ps):
            if o.strip().upper() == "YES":
                try:
                    return float(p)
                except Exception:
                    return None
    if ps:
        try:
            return float(ps[0])
        except Exception:
            return None
    return None

def midpoint_once(token: str) -> Optional[float]:
    r = SESSION.get(f"{CLOB}/midpoint", params={"token_id": token}, timeout=MID_TIMEOUT)
    r.raise_for_status()
    j = r.json()
    mid = j.get("mid")
    if mid is None:
        return None
    return float(mid)

def midpoint(token: Optional[str]) -> Optional[float]:
    if not token:
        return None
    for _ in range(RETRY_ON_FAIL + 1):
        try:
            return midpoint_once(token)
        except Exception:
            pass
    return None

def is_event_resolved(em: Dict[str, Any]) -> bool:
    if not em:
        return False
    if em.get("resolved") is True or em.get("isResolved") is True:
        return True
    status = str(em.get("status") or "").lower()
    return status in {"resolved", "settled", "closed"}

def resolved_price(em: Dict[str, Any]) -> Optional[float]:
    for k in ["outcome", "resolvedOutcome", "winningOutcome", "result"]:
        v = em.get(k)
        if v is None:
            continue
        s = str(v).strip().upper()
        if s == "YES":
            return 1.0
        if s == "NO":
            return 0.0
    return None

# ============================================================
# MODELS
# ============================================================
@dataclass
class Account:
    cash: float = START_CASH

@dataclass
class Swap:
    id: str
    event_id: int
    event: str
    market: str
    token: Optional[str]

    side: str
    notional: float

    posted_margin: float      # IM+VM total
    margin_balance: float     # equity inside pos

    entry_p: float
    last_p: float

    duration: str
    expiry: float

    status: str = "OPEN"      # OPEN / CLOSED / SETTLED / LIQUIDATED
    reason: str = ""
    close_p: Optional[float] = None

    last_price_ts: float = 0.0
    price_status: str = "LIVE"
    stale_count: int = 0

    ticks: List[float] = field(default_factory=list)  # last 10 changed prices (0..1)

    def pnl(self) -> float:
        return self.margin_balance - self.posted_margin

# ============================================================
# STORAGE
# ============================================================
def paths() -> Dict[str, str]:
    ensure(DATA_DIR)
    return {
        "acct": os.path.join(DATA_DIR, "acct.json"),
        "swaps": os.path.join(DATA_DIR, "swaps.json"),
    }

P = paths()

def load_account() -> Account:
    d = rjson(P["acct"], None)
    if isinstance(d, dict):
        return Account(cash=safe_float(d.get("cash"), START_CASH))
    return Account()

def save_account(a: Account) -> None:
    wjson(P["acct"], asdict(a))

def load_swaps() -> List[Swap]:
    raw = rjson(P["swaps"], [])
    out: List[Swap] = []
    if not isinstance(raw, list):
        return out
    allowed = set(Swap.__dataclass_fields__.keys())
    for s in raw:
        if not isinstance(s, dict):
            continue
        s.setdefault("last_price_ts", 0.0)
        s.setdefault("price_status", "LIVE")
        s.setdefault("stale_count", 0)
        s.setdefault("ticks", [])
        s2 = {k: v for k, v in s.items() if k in allowed}
        try:
            out.append(Swap(**s2))
        except Exception:
            pass
    return out

def save_swaps(swaps: List[Swap]) -> None:
    wjson(P["swaps"], [asdict(s) for s in swaps])

# ============================================================
# ENGINE
# ============================================================
def liq_threshold(s: Swap) -> float:
    return LIQ_REMAIN * s.posted_margin  # 5% of posted

def equity_ratio(s: Swap) -> float:
    if s.posted_margin <= 0:
        return 0.0
    return s.margin_balance / s.posted_margin

def should_liquidate(s: Swap) -> bool:
    return s.margin_balance <= liq_threshold(s)

def apply_mtm(s: Swap, p_now: float) -> None:
    if s.status != "OPEN":
        return

    if abs(p_now - s.last_p) > 1e-12:
        s.ticks.append(p_now)
        if len(s.ticks) > 10:
            s.ticks = s.ticks[-10:]

    if s.side == "YES":
        delta = s.notional * (p_now - s.last_p)
    else:
        delta = s.notional * (s.last_p - p_now)

    s.margin_balance += delta
    s.last_p = p_now
    if s.margin_balance < 0:
        s.margin_balance = 0.0

def close_swap(s: Swap, reason: str, p_close: float, status: str) -> None:
    s.status = status
    s.reason = reason
    s.close_p = p_close

# ============================================================
# STREAMLIT
# ============================================================
st.set_page_config(layout="wide", page_title="Verslan Linear Probability Swaps")

with st.sidebar:
    st.subheader("Data & Refresh (light)")
    refresh_ms = st.slider("Refresh (ms)", 5000, 20000, DEFAULT_REFRESH_MS, step=1000)
    manual = st.button("Refresh now")

# Autorefresh
_ = st_autorefresh(interval=refresh_ms, key="lps_auto_refresh")

acct = load_account()
swaps = load_swaps()

st.title("Verslan Linear Probability Swaps")
st.caption(f"Discovery: {PAGES} pages × {PAGE_SIZE} markets (= {DISCOVERY_COUNT}) | Filter: YES ≥ 10% | Ranked by Vol24h")

# ============================================================
# DISCOVERY: 10 pages × 25 markets, filter YES>=10%, rank by vol/liquidity
# Cached for 15 minutes so it doesn't eat data.
# ============================================================
@st.cache_data(ttl=DISCOVERY_TTL_SEC)
def discover_top_markets_fixed() -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
    mkts = fetch_pages_fixed(pages=PAGES, page_size=PAGE_SIZE)

    rows = []
    event_ids = set()

    for m in mkts:
        p_yes = normalize_prob(gamma_yes(m))  # cheap (inside market object)
        if p_yes is None or p_yes < MIN_YES_PROB:
            continue

        eid = get_event_id(m)
        if eid:
            event_ids.add(eid)

        rows.append({
            "MarketID": m.get("id"),
            "EventID": eid,
            "Question": str(m.get("question") or ""),
            "YES": p_yes,  # 0..1
            "YES%": round(p_yes * 100.0, 2),
            "Vol24h": safe_float(m.get("volume24hr"), 0.0),
            "Liquidity": safe_float(m.get("liquidityNum"), 0.0),
            "YES_Token": yes_token(m),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df, {}

    df = df.sort_values(["Vol24h", "Liquidity"], ascending=[False, False]).reset_index(drop=True)
    meta = fetch_events(sorted(event_ids)) if event_ids else {}
    return df, meta

try:
    df_markets, ev_meta = discover_top_markets_fixed()
except Exception as e:
    st.error(f"Discovery failed: {e}")
    st.stop()

if df_markets.empty:
    st.warning("No markets found with YES probability ≥ 10% in the scanned 250 markets. Increase scan or wait.")
    st.stop()

# ============================================================
# MARKET SELECTION (Top markets list)
# ============================================================
left, right = st.columns([1.15, 1.0])

with left:
    st.subheader("Top Markets (Vol24h, YES ≥ 10%)")
    show_n = st.slider("Show rows", 20, min(200, len(df_markets)), min(100, len(df_markets)), step=10)
    st.dataframe(df_markets.head(show_n)[["Question", "YES%", "Vol24h", "Liquidity", "EventID"]], use_container_width=True, height=420)

    st.subheader("Select market to trade")
    sel_idx = st.selectbox(
        "Market",
        df_markets.index.tolist()[:min(len(df_markets), 200)],
        format_func=lambda i: f"{df_markets.loc[i,'YES%']:.2f}% YES | {df_markets.loc[i,'Question'][:90]}"
    )
    sel = df_markets.loc[sel_idx]
    token_sel = sel["YES_Token"]

    # Live price for selected market: CLOB midpoint, fallback to Gamma YES
    p_live = normalize_prob(midpoint(token_sel))
    src = "CLOB_MIDPOINT"
    if p_live is None:
        p_live = float(sel["YES"])
        src = "GAMMA_YES_PRICE (cached discovery)"

    st.metric("Current YES Probability", f"{p_live*100:.2f}%")
    title = ""
    if pd.notna(sel["EventID"]):
        title = (ev_meta.get(int(sel["EventID"]), {}) or {}).get("title") or ""
    st.caption(f"Event: {title[:120] if title else '(unknown)'} | Source: `{src}` | YES token: `{token_sel}`")

# ============================================================
# PRICE FETCH ONLY FOR OPEN SWAPS (light)
# ============================================================
ts_now = time.time()
open_swaps = [s for s in swaps if s.status == "OPEN"]

tokens_needed = set()
if token_sel:
    tokens_needed.add(token_sel)
for s in open_swaps:
    if s.token:
        tokens_needed.add(s.token)
tokens_needed = sorted(tokens_needed)

price_map: Dict[str, Optional[float]] = {}

def fetch_one(tok: str) -> Tuple[str, Optional[float]]:
    return tok, normalize_prob(midpoint(tok))

if tokens_needed:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(fetch_one, t) for t in tokens_needed]
        for f in as_completed(futs):
            tok, px = f.result()
            price_map[tok] = px

# ============================================================
# MTM + EXPIRY + RESOLUTION + LIQUIDATION
# ============================================================
changed = False

open_eids = sorted({s.event_id for s in swaps if s.status == "OPEN"})
open_meta = fetch_events(open_eids) if open_eids else {}

for s in swaps:
    if s.status != "OPEN":
        continue

    em = open_meta.get(s.event_id, {})
    if em and is_event_resolved(em):
        pf = resolved_price(em)
        if pf is not None:
            apply_mtm(s, pf)
            close_swap(s, "EVENT_RESOLVED", pf, status="SETTLED")
            changed = True
            continue

    if ts_now >= s.expiry:
        px = price_map.get(s.token) if s.token else None
        p_close = px if px is not None else s.last_p
        close_swap(s, f"TIME_EXPIRED ({s.duration})", p_close, status="CLOSED")
        changed = True
        continue

    px = price_map.get(s.token) if s.token else None
    if px is None:
        s.price_status = "STALE"
        s.stale_count += 1
        continue

    s.price_status = "LIVE"
    s.last_price_ts = ts_now
    apply_mtm(s, px)

    if should_liquidate(s):
        close_swap(s, f"LIQUIDATED (<= {LIQ_REMAIN*100:.0f}% remaining)", s.last_p, status="LIQUIDATED")
        changed = True

# realize cash once for newly closed/settled/liquidated
for s in swaps:
    if s.status in {"CLOSED", "SETTLED", "LIQUIDATED"} and s.reason and not s.reason.endswith("[REALIZED]"):
        acct.cash += s.margin_balance
        s.reason = s.reason + " [REALIZED]"
        changed = True

if changed:
    save_account(acct)
    save_swaps(swaps)

# ============================================================
# ACCOUNT SUMMARY
# ============================================================
posted_open = sum(s.posted_margin for s in swaps if s.status == "OPEN")
balance_open = sum(s.margin_balance for s in swaps if s.status == "OPEN")
unreal_open  = sum(s.pnl() for s in swaps if s.status == "OPEN")

a, b, c, d = st.columns(4)
a.metric("Cash (Free)", f"${acct.cash:,.2f}")
b.metric("IM+VM Locked (OPEN)", f"${posted_open:,.2f}")
c.metric("Equity in OPEN swaps", f"${balance_open:,.2f}", f"Unreal: {unreal_open:+,.2f}")
d.metric("Total Equity", f"${(acct.cash + balance_open):,.2f}")

st.divider()

# ============================================================
# TRADE + VM + TERMINAL
# ============================================================
with right:
    st.subheader("Trade")

    # Determine event fields for swap record
    event_id = int(sel["EventID"]) if pd.notna(sel["EventID"]) else 0
    event_title = ""
    if event_id and event_id in ev_meta:
        event_title = str((ev_meta.get(event_id, {}) or {}).get("title") or "")

    side = st.radio("Side", ["YES", "NO"], horizontal=True)
    notional = st.number_input("Notional", min_value=100.0, value=10_000.0, step=100.0)
    im_pct = st.number_input("Initial Margin % (min 2%)", min_value=MIN_IM_PCT, max_value=100.0, value=MIN_IM_PCT, step=1.0)

    dur = st.selectbox("Duration", list(DURATION_OPTIONS.keys()),
                       index=list(DURATION_OPTIONS.keys()).index(DEFAULT_DURATION))
    expiry = time.time() + int(DURATION_OPTIONS[dur])

    required = notional * (im_pct / 100.0)
    st.info(f"Required IM: **${required:,.2f}** | Entry P: **{p_live*100:.2f}%** | Expiry: {fmt_ts(expiry)}")

    if st.button("EXECUTE SWAP", type="primary"):
        open_count = sum(1 for s in swaps if s.status == "OPEN")
        if open_count >= MAX_OPEN_SWAPS:
            st.error(f"Demo limit reached: {MAX_OPEN_SWAPS} open swaps. Close some first.")
        elif acct.cash < required:
            st.error("Insufficient cash to post IM.")
        else:
            acct.cash -= required
            sid = f"S{int(time.time()*1000)}"
            s = Swap(
                id=sid,
                event_id=event_id,
                event=event_title or "Event",
                market=str(sel["Question"]),
                token=str(token_sel) if token_sel else None,
                side=side,
                notional=float(notional),
                posted_margin=float(required),
                margin_balance=float(required),
                entry_p=float(p_live),
                last_p=float(p_live),
                duration=str(dur),
                expiry=float(expiry),
                ticks=[float(p_live)],
            )
            swaps.append(s)
            save_account(acct)
            save_swaps(swaps)
            st.success(f"Opened {sid}")
            st.rerun()

    st.divider()
    st.subheader("Add VM (top-up anytime)")
    open_sw = [s for s in swaps if s.status == "OPEN"]
    if not open_sw:
        st.caption("No OPEN swaps.")
    else:
        pick = st.selectbox(
            "Select OPEN swap",
            options=open_sw,
            format_func=lambda s: f"{s.id} | {s.market[:55]} | {s.side} | Equity ${s.margin_balance:,.2f} | Liq@ ${liq_threshold(s):,.2f}"
        )
        add_amt = st.number_input("VM amount", min_value=0.0, value=500.0, step=100.0)
        if st.button("ADD VM NOW"):
            if add_amt <= 0:
                st.warning("Enter positive amount.")
            elif acct.cash < add_amt:
                st.error("Insufficient cash.")
            else:
                acct.cash -= add_amt
                pick.posted_margin += add_amt
                pick.margin_balance += add_amt
                save_account(acct)
                save_swaps(swaps)
                st.success("VM added.")
                st.rerun()

    st.divider()
    st.subheader("Trade Terminal (Live P&L)")
    open_sw = [s for s in swaps if s.status == "OPEN"]
    if not open_sw:
        st.caption("Open a swap to see live MTM here.")
    else:
        t = st.selectbox(
            "Select Position",
            options=open_sw,
            format_func=lambda s: f"{s.id} | {s.market[:60]} | {s.side} | P={s.last_p*100:.2f}% | {s.price_status}"
        )

        p_now = t.last_p
        dp = (p_now - t.entry_p) if t.side == "YES" else (t.entry_p - p_now)
        dp_pts = dp * 100.0

        mtm_pnl = t.pnl()
        equity = t.margin_balance
        liq_thr = liq_threshold(t)
        loss_until_liq = max(equity - liq_thr, 0.0)

        x1, x2 = st.columns(2)
        x1.metric("ΔP (pts)", f"{dp_pts:+.4f}")
        x2.metric("MTM P&L", f"${mtm_pnl:,.2f}")

        y1, y2 = st.columns(2)
        y1.metric("Posted (IM+VM)", f"${t.posted_margin:,.2f}")
        y2.metric("Equity", f"${equity:,.2f}")

        z1, z2 = st.columns(2)
        z1.metric("Liq threshold (5%)", f"${liq_thr:,.2f}")
        z2.metric("Loss until liq", f"${loss_until_liq:,.2f}")

        st.caption(f"Price status: `{t.price_status}` | Stale count: {t.stale_count} | Last price time: {fmt_ts(t.last_price_ts) if t.last_price_ts else ''}")

        st.markdown("**Last probability ticks (%)**")
        if len(t.ticks) <= 1:
            st.caption("No probability change observed yet.")
        else:
            for i, v in enumerate(t.ticks[-10:], start=1):
                st.write(f"{i:02d}: {v*100:.2f}%")

        if st.button("Close Position (Realize)"):
            close_swap(t, "MANUAL_CLOSE", t.last_p, status="CLOSED")
            acct.cash += t.margin_balance
            t.reason = t.reason + " [REALIZED]"
            save_account(acct)
            save_swaps(swaps)
            st.success("Closed and released equity to cash.")
            st.rerun()

# ============================================================
# SWAPS TABLE
# ============================================================
st.divider()
st.subheader("All Swaps")

rows = []
for s in swaps:
    dp = (s.last_p - s.entry_p) if s.side == "YES" else (s.entry_p - s.last_p)
    dp_pts = dp * 100.0

    rows.append({
        "ID": s.id,
        "Market": s.market,
        "Side": s.side,
        "Notional": round(s.notional, 2),
        "EntryP(%)": round(s.entry_p * 100, 3),
        "LastP(%)": round(s.last_p * 100, 3),
        "ΔP (pts)": round(dp_pts, 4),
        "Posted(IM+VM)": round(s.posted_margin, 2),
        "Equity": round(s.margin_balance, 2),
        "Equity%": f"{equity_ratio(s)*100:.1f}%" if s.posted_margin > 0 else "",
        "UnrealPnL": round(s.pnl(), 2) if s.status == "OPEN" else "",
        "Liq@ (5%)": round(liq_threshold(s), 2),
        "PriceStatus": s.price_status,
        "Expiry": fmt_ts(s.expiry),
        "Status": s.status,
        "Reason": s.reason,
    })

st.dataframe(pd.DataFrame(rows), use_container_width=True, height=560)

st.caption(
    "Data usage is controlled: discovery scans only 250 markets and is cached for 15 minutes. "
    "Live refresh fetches only midpoints for selected market + open swaps."
)
