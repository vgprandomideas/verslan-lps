import os, json, time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ============================================================
# CONFIG (Cloud-friendly defaults)
# ============================================================
GAMMA = "https://gamma-api.polymarket.com"
CLOB  = "https://clob.polymarket.com"

DATA_DIR = "lps_vm_isolated"

START_CASH = 100_000.0
MIN_IM_PCT = 2.0

# Liquidation: if 95% of posted margin is used => remaining <= 5%
LIQ_USED = 0.95
LIQ_REMAIN = 1.0 - LIQ_USED  # 0.05

# Streamlit Cloud: keep refresh modest (3–8 sec). Make it user-configurable in sidebar.
DEFAULT_REFRESH_MS = 5000

# Hard limits for speed + avoid rate limiting
DEFAULT_PAGES = 2                  # 2 pages = up to 400 markets scanned
DEFAULT_MARKETS_PER_EVENT = 20     # only keep top N markets under each event (by liquidity/vol)
DEFAULT_TOP_EVENTS = 10            # only show top 10 events by agg volume/liquidity
DEFAULT_MAX_OPEN_SWAPS = 30

# Price fetching limits
MAX_WORKERS = 6
MID_TIMEOUT = 5
RETRY_ON_FAIL = 1

# Duration options (month=30 days deterministic)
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
    """Normalize any incoming representation into a probability in [0,1]."""
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    # already probability
    if 0 <= v <= 1:
        return v
    # percent form
    if 1 < v <= 100:
        return v / 100.0
    # bps form
    if 100 < v <= 10000:
        return v / 10000.0
    return None

# ============================================================
# HTTP SESSION
# ============================================================
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Verslan-LPS-Demo/1.0"})

# ============================================================
# POLYMARKET API
# ============================================================
def fetch_markets(limit: int = 200, offset: int = 0) -> List[Dict[str, Any]]:
    r = SESSION.get(
        f"{GAMMA}/markets",
        params={"active": "true", "closed": "false", "limit": limit, "offset": offset},
        timeout=12,
    )
    r.raise_for_status()
    j = r.json()
    return j if isinstance(j, list) else []

def fetch_pages(pages: int = 2, size: int = 200) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    off = 0
    for _ in range(pages):
        page = fetch_markets(size, off)
        if not page:
            break
        out.extend(page)
        off += size
        if len(page) < size:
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

    posted_margin: float      # IM+VM total posted
    margin_balance: float     # equity inside position (posted + MTM)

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

    ticks: List[float] = field(default_factory=list)  # last 10 changed ticks (0..1)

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
    return LIQ_REMAIN * s.posted_margin  # 5% remaining

def equity_ratio(s: Swap) -> float:
    # equity / posted (1.0 = full margin intact)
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
# STREAMLIT UI
# ============================================================
st.set_page_config(layout="wide", page_title="Verslan LPS (Revised)")

with st.sidebar:
    st.subheader("Performance / Limits")

    refresh_ms = st.slider("Refresh (ms)", 3000, 15000, DEFAULT_REFRESH_MS, step=1000)
    pages = st.slider("Market pages to scan (200 each)", 1, 6, DEFAULT_PAGES)
    top_events_n = st.slider("Top events to show", 5, 15, DEFAULT_TOP_EVENTS)
    markets_per_event = st.slider("Markets kept per event", 5, 40, DEFAULT_MARKETS_PER_EVENT)

    st.caption("Lower = faster + fewer API calls (better for Streamlit Cloud).")

    manual = st.button("Refresh Now")

# Autorefresh (only if user wants it)
_ = st_autorefresh(interval=refresh_ms, key="lps_refresh_revised")

acct = load_account()
swaps = load_swaps()

st.title("Verslan LPS — Revised (Limited Live Markets + Better Refresh)")

# ============================================================
# SNAPSHOT: only top events + limited markets per event
# cache_data avoids refetching markets on every rerun; TTL controls frequency
# ============================================================
@st.cache_data(ttl=120)
def snapshot_top_events(pages: int, top_events_n: int, markets_per_event: int) -> Tuple[List[Tuple[int, Dict[str, Any]]], Dict[int, Dict[str, Any]]]:
    mkts = fetch_pages(pages=pages, size=200)

    # Aggregate by event
    agg: Dict[int, Dict[str, Any]] = {}
    for m in mkts:
        eid = get_event_id(m)
        if not eid:
            continue

        agg.setdefault(eid, {"v": 0.0, "l": 0.0, "m": []})
        agg[eid]["v"] += safe_float(m.get("volume24hr"), 0.0)
        agg[eid]["l"] += safe_float(m.get("liquidityNum"), 0.0)
        agg[eid]["m"].append(m)

    # take top events
    top = sorted(agg.items(), key=lambda x: (x[1]["v"], x[1]["l"]), reverse=True)[:top_events_n]

    # within each event, keep only top N markets (liquidity/volume)
    for eid, blob in top:
        blob["m"] = sorted(blob["m"], key=lambda m: (safe_float(m.get("liquidityNum"), 0.0), safe_float(m.get("volume24hr"), 0.0)), reverse=True)[:markets_per_event]

    eids = [eid for eid, _ in top]
    meta = fetch_events(eids)
    return top, meta

try:
    top, meta = snapshot_top_events(pages, top_events_n, markets_per_event)
except Exception as e:
    st.error(f"Polymarket snapshot fetch failed: {e}")
    st.stop()

agg_map = dict(top)

events = []
for eid, _ in top:
    title = (meta.get(eid, {}) or {}).get("title") or f"Event {eid}"
    events.append((eid, title))

# ============================================================
# LAYOUT
# ============================================================
colL, colM, colR = st.columns([1.2, 1.0, 1.2])

with colL:
    st.subheader("Probability Index (P)")

    eid, etitle = st.selectbox("Underlying Event", events, format_func=lambda x: f"{x[1]} (ID {x[0]})")
    markets = agg_map[eid]["m"]

    # choose reference market (most liquid)
    ref = max(markets, key=lambda m: safe_float(m.get("liquidityNum"), 0.0))
    ref_q = str(ref.get("question") or "Market")
    token_sel = yes_token(ref)

    # fetch probability for selected reference market
    p_mid = normalize_prob(midpoint(token_sel))
    src = "CLOB_MIDPOINT"
    if p_mid is None:
        p_mid = normalize_prob(gamma_yes(ref))
        src = "GAMMA_YES_PRICE"
    if p_mid is None:
        p_mid = 0.5
        src = "FALLBACK_0.5 (selected only)"

    st.metric("Current Probability (YES)", f"{p_mid*100:.2f}%")
    st.caption(f"Reference Market: **{ref_q}** | Source: `{src}`")
    st.caption(f"YES token: `{token_sel}`")

with colM:
    st.subheader("Top liquid events (limited)")
    df_events = pd.DataFrame([{
        "EventID": int(eid_),
        "Title": (meta.get(eid_, {}) or {}).get("title") or f"Event {eid_}",
        "AggVol24h": round(blob["v"], 2),
        "AggLiq": round(blob["l"], 2)
    } for eid_, blob in top])
    st.dataframe(df_events[["EventID","Title"]], use_container_width=True, height=340)

# ============================================================
# PRICE FETCH: only tokens that matter (open swaps + selected market)
# ============================================================
ts_now = time.time()
open_swaps = [s for s in swaps if s.status == "OPEN"]

# cap open swaps for demo sanity
if len(open_swaps) > DEFAULT_MAX_OPEN_SWAPS:
    st.warning(f"Open swaps exceed {DEFAULT_MAX_OPEN_SWAPS}. Consider closing some to reduce load.")

tokens_needed = set()
if token_sel:
    tokens_needed.add(token_sel)
for s in open_swaps:
    if s.token:
        tokens_needed.add(s.token)
tokens_needed = sorted(tokens_needed)

price_map: Dict[str, Optional[float]] = {}

def fetch_one(tok: str) -> Tuple[str, Optional[float]]:
    px = normalize_prob(midpoint(tok))
    return tok, px

if tokens_needed:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(fetch_one, t) for t in tokens_needed]
        for fut in as_completed(futures):
            tok, px = fut.result()
            price_map[tok] = px

# ============================================================
# MTM + EXPIRY + RESOLUTION + LIQUIDATION
# ============================================================
changed = False

# pull event meta for open swaps (settlement)
open_eids = sorted({s.event_id for s in swaps if s.status == "OPEN"})
open_meta = fetch_events(open_eids) if open_eids else {}

for s in swaps:
    if s.status != "OPEN":
        continue

    # resolved?
    em = open_meta.get(s.event_id, {})
    if em and is_event_resolved(em):
        pf = resolved_price(em)
        if pf is not None:
            apply_mtm(s, pf)
            close_swap(s, "EVENT_RESOLVED", pf, status="SETTLED")
            changed = True
            continue

    # time expiry?
    if ts_now >= s.expiry:
        px = price_map.get(s.token) if s.token else None
        p_close = px if px is not None else s.last_p
        close_swap(s, f"TIME_EXPIRED ({s.duration})", p_close, status="CLOSED")
        changed = True
        continue

    # live MTM price
    px = price_map.get(s.token) if s.token else None
    if px is None:
        s.price_status = "STALE"
        s.stale_count += 1
        continue  # no fake MTM
    s.price_status = "LIVE"
    s.last_price_ts = ts_now

    apply_mtm(s, px)

    # liquidation check
    if should_liquidate(s):
        close_swap(s, f"LIQUIDATED (<= {LIQ_REMAIN*100:.0f}% remaining)", s.last_p, status="LIQUIDATED")
        changed = True

# realize cash once when leaving OPEN
for s in swaps:
    if s.status in {"CLOSED","SETTLED","LIQUIDATED"} and s.reason and not s.reason.endswith("[REALIZED]"):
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

c1, c2, c3, c4 = st.columns(4)
c1.metric("Cash (Free)", f"${acct.cash:,.2f}")
c2.metric("IM+VM Locked (OPEN)", f"${posted_open:,.2f}")
c3.metric("Equity in OPEN swaps", f"${balance_open:,.2f}", f"Unreal: {unreal_open:+,.2f}")
c4.metric("Total Equity", f"${(acct.cash + balance_open):,.2f}")

st.divider()

# ============================================================
# TRADE + VM
# ============================================================
trade_col, vm_col = st.columns([1, 1])

with trade_col:
    st.subheader("Open New Swap")

    if len([s for s in swaps if s.status == "OPEN"]) >= DEFAULT_MAX_OPEN_SWAPS:
        st.warning(f"Demo limit: {DEFAULT_MAX_OPEN_SWAPS} open swaps. Close some first.")
    else:
        side = st.radio("Trade Side", ["YES", "NO"], horizontal=True)
        notional = st.number_input("Notional", min_value=100.0, value=10_000.0, step=100.0)
        im_pct = st.number_input("Initial Margin % (min 2%)", min_value=MIN_IM_PCT, max_value=100.0, value=MIN_IM_PCT, step=1.0)

        dur = st.selectbox("Duration", list(DURATION_OPTIONS.keys()),
                           index=list(DURATION_OPTIONS.keys()).index(DEFAULT_DURATION))
        expiry = time.time() + int(DURATION_OPTIONS[dur])

        posted = notional * (im_pct / 100.0)
        st.info(f"Required IM: **${posted:,.2f}** | Entry P: **{p_mid*100:.2f}%** | Expiry: {fmt_ts(expiry)}")

        if st.button("EXECUTE SWAP", type="primary"):
            if acct.cash < posted:
                st.error("Insufficient cash to post IM.")
            else:
                acct.cash -= posted
                sid = f"S{int(time.time()*1000)}"
                s = Swap(
                    id=sid,
                    event_id=int(eid),
                    event=str(etitle),
                    market=str(ref_q),
                    token=token_sel,
                    side=side,
                    notional=float(notional),
                    posted_margin=float(posted),
                    margin_balance=float(posted),
                    entry_p=float(p_mid),
                    last_p=float(p_mid),
                    duration=str(dur),
                    expiry=float(expiry),
                )
                s.ticks = [s.entry_p]
                swaps.append(s)
                save_account(acct)
                save_swaps(swaps)
                st.success(f"Opened {sid}")
                st.rerun()

with vm_col:
    st.subheader("Add VM (top-up anytime)")
    open_sw = [s for s in swaps if s.status == "OPEN"]
    if not open_sw:
        st.caption("No OPEN swaps.")
    else:
        pick = st.selectbox(
            "Select OPEN swap",
            options=open_sw,
            format_func=lambda s: f"{s.id} | {s.event[:45]} | {s.side} | Equity ${s.margin_balance:,.2f} | Liq@ ${liq_threshold(s):,.2f}"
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

# ============================================================
# TRADE TERMINAL (Live P&L Visible)
# ============================================================
with colR:
    st.subheader("LPS Trade Terminal (LIVE)")

    open_sw = [s for s in swaps if s.status == "OPEN"]
    if not open_sw:
        st.caption("No OPEN positions. Execute a swap to see Live P&L here.")
    else:
        term_swap = st.selectbox(
            "Select Position",
            options=open_sw,
            format_func=lambda s: f"{s.id} | {s.event[:55]} | {s.side} | P={s.last_p*100:.2f}% | {s.price_status}"
        )

        p_now = term_swap.last_p
        dp = (p_now - term_swap.entry_p) if term_swap.side == "YES" else (term_swap.entry_p - p_now)
        dp_pts = dp * 100.0

        mtm_pnl = term_swap.pnl()
        im_vm = term_swap.posted_margin
        equity = term_swap.margin_balance

        liq_thr = liq_threshold(term_swap)
        loss_until_liq = max(equity - liq_thr, 0.0)

        st.markdown(f"### POSITION OPEN: **{term_swap.side}**")
        st.write(f"**{term_swap.event[:80]}**")
        st.caption(f"Entry P: {term_swap.entry_p*100:.2f}% | Notional: ${term_swap.notional:,.2f} | Expiry: {fmt_ts(term_swap.expiry)}")

        a, b = st.columns(2)
        a.metric("Probability Difference (ΔP)", f"{dp_pts:+.4f} pts")
        b.metric("Mark-to-Market P&L", f"${mtm_pnl:,.2f}")

        c, d = st.columns(2)
        c.metric("IM+VM Locked", f"${im_vm:,.2f}")
        d.metric("Current Equity (IM+VM + P&L)", f"${equity:,.2f}")

        e, f = st.columns(2)
        e.metric("Liquidation Threshold (5% remaining)", f"${liq_thr:,.2f}")
        f.metric("Loss until Liquidation", f"${loss_until_liq:,.2f}")

        st.caption(f"Price status: `{term_swap.price_status}` | Stale count: {term_swap.stale_count}")

        st.write("---")
        st.markdown("**Recent Probability (%) ticks (latest at bottom)**")
        ticks = term_swap.ticks[-10:] if term_swap.ticks else []
        if len(ticks) <= 1:
            st.caption("Not enough ticks yet (price hasn’t changed).")
        else:
            for i, v in enumerate(ticks, start=1):
                st.write(f"{i:03d}: {v*100:.2f}%")

        if st.button("Close Position (Settle P&L)"):
            close_swap(term_swap, "MANUAL_CLOSE", term_swap.last_p, status="CLOSED")
            acct.cash += term_swap.margin_balance
            term_swap.reason = term_swap.reason + " [REALIZED]"
            save_account(acct)
            save_swaps(swaps)
            st.success("Position closed and equity released to cash.")
            st.rerun()

# ============================================================
# SWAPS TABLE (Improved: ΔP pts + Equity% + Liq@ + Status)
# ============================================================
st.subheader("All Swaps")

rows = []
for s in swaps:
    # ΔP points from entry (for the side)
    dp = (s.last_p - s.entry_p) if s.side == "YES" else (s.entry_p - s.last_p)
    dp_pts = dp * 100.0

    rows.append({
        "ID": s.id,
        "Event": s.event,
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
        "LastPriceTime": fmt_ts(s.last_price_ts) if s.last_price_ts else "",
        "StaleCount": s.stale_count,
        "Expiry": fmt_ts(s.expiry),
        "Status": s.status,
        "Reason": s.reason,
    })

st.dataframe(pd.DataFrame(rows), use_container_width=True, height=560)

st.caption(
    "Revised for Streamlit Cloud: limited event/market scan + cached snapshots + "
    "only fetches prices for selected reference market and OPEN swaps. "
    "If a swap’s price is STALE, MTM is skipped (no fake marks)."
)
