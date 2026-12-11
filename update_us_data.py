import os
import json
import math
import time
import warnings
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf
from us_config import US_ETF_CONFIG

warnings.filterwarnings("ignore")

HISTORY_DIR = "data/us_history"
DOCS_DIR = "docs"
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

BJT = timezone(timedelta(hours=8))
CORR_THRESHOLD = 0.75  # 近5年周度相关 >= 0.75 或 SPY大跌周相关 >= 0.75 触发撞车置灰


def clean_ohlcv(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    cols = ["date", "open", "high", "low", "close", "volume"]
    df = df[cols].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "close"]).query("close > 0")
    df["volume"] = df["volume"].fillna(0.0)
    return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def update_single_us_etf(ticker):
    csv_path = os.path.join(HISTORY_DIR, f"{ticker}.csv")
    old_df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    if os.path.exists(csv_path):
        try:
            old_df = clean_ohlcv(pd.read_csv(csv_path))
        except Exception:
            old_df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    for attempt in range(3):
        try:
            hist = yf.Ticker(ticker).history(period="max", auto_adjust=True)
            if hist is not None and not hist.empty:
                df = hist.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
                df.columns = ["date", "open", "high", "low", "close", "volume"]
                df = clean_ohlcv(df)
                if len(df) >= 260:
                    out = df.copy()
                    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
                    out.to_csv(csv_path, index=False)
                    return df
        except Exception:
            time.sleep(1.0 + attempt)

    return old_df


def solve_target_price_for_bias(sum_249, bias_val):
    factor = 1.0 + float(bias_val)
    denom = 250.0 - factor
    if denom <= 0 or sum_249 <= 0:
        return 0.0
    return round(float(factor * sum_249 / denom), 2)


def build_item_snapshot(ticker, name, level, sector, mode, bottom_th, top_th, top_rule, note, df):
    df = df.copy()
    c = df["close"]
    v = df["volume"].replace(0, np.nan)

    df["ma20"] = c.rolling(20).mean()
    df["std20"] = c.rolling(20).std()
    df["bb_upper"] = df["ma20"] + 2.0 * df["std20"]
    df["ma50"] = c.rolling(50).mean()
    df["ma60"] = c.rolling(60).mean()
    df["ma250"] = c.rolling(250).mean()
    df["bias250"] = (c - df["ma250"]) / df["ma250"]
    df["vol5"] = v.rolling(5).mean()
    df["vol60"] = v.rolling(60).mean()
    df["vol_ratio"] = df["vol5"] / df["vol60"]

    valid_bias = df["bias250"].dropna().values
    if len(valid_bias) < 120:
        return None

    bias_cdf = [round(float(x), 6) for x in np.percentile(valid_bias, np.linspace(0, 100, 101))]
    b20_cutoff = float(np.percentile(valid_bias, 20.0))
    df["in_low20"] = df["bias250"] <= b20_cutoff

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    close_now = float(latest["close"])
    prev_close = float(prev["close"])
    day_chg_pct = round((close_now / prev_close - 1.0) * 100.0, 2) if prev_close > 0 else 0.0

    cur_bias = float(latest["bias250"])
    cur_pct = round(float((valid_bias <= cur_bias).mean() * 100.0), 1)
    years = round((df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25, 1)

    b_bot_val = float(np.percentile(valid_bias, bottom_th))
    b_top_val = float(np.percentile(valid_bias, top_th))
    b_80_val = float(np.percentile(valid_bias, 80.0))

    closes = c.values
    vols = df["volume"].fillna(0.0).values
    sum_250 = float(np.sum(closes[-250:]))
    sum_60 = float(np.sum(closes[-60:]))
    sum_50 = float(np.sum(closes[-50:]))
    sum_249_append = float(np.sum(closes[-249:]))

    vol_sum_5 = float(np.sum(vols[-5:]))
    vol_sum_60 = float(np.sum(vols[-60:]))

    ret = c.pct_change().dropna()
    atr_60 = float(ret.tail(60).abs().mean() * 1.35 * 100.0)
    atr_14 = float(ret.tail(14).abs().mean() * 1.35 * 100.0)
    grid_step = float(np.clip(round(max(atr_60 * 1.3, atr_14 * 1.2) * 2) / 2.0, 2.5, 8.0))
    grid_tranches = int(np.clip(math.ceil(20.0 / grid_step), 3, 8))

    return {
        "ticker": ticker,
        "name": name,
        "level": level,
        "sector": sector,
        "mode": mode,
        "bottom_th": int(bottom_th),
        "top_th": int(top_th),
        "top_rule": top_rule,
        "note": note,
        "years": years,
        "trade_date": latest["date"].strftime("%Y-%m-%d"),
        "close": round(close_now, 2),
        "prev_close": round(prev_close, 2),
        "day_chg_pct": day_chg_pct,
        "volume": int(latest["volume"]),
        "bias_pct": round(cur_bias * 100.0, 1),
        "pct": cur_pct,
        "ma20": round(float(latest["ma20"]), 2),
        "ma50": round(float(latest["ma50"]), 2),
        "ma60": round(float(latest["ma60"]), 2),
        "ma250": round(float(latest["ma250"]), 2),
        "bb_upper": round(float(latest["bb_upper"]), 2),
        "vol_ratio": round(float(latest["vol_ratio"]), 2) if pd.notna(latest["vol_ratio"]) else 1.0,
        "prev_ma60": round(float(prev["ma60"]), 2) if pd.notna(prev["ma60"]) else round(float(latest["ma60"]), 2),
        "ma20_5d_ago": round(float(df["ma20"].iloc[-6]), 2) if len(df) >= 6 and pd.notna(df["ma20"].iloc[-6]) else round(float(latest["ma20"]), 2),
        "ma20_4d_ago": round(float(df["ma20"].iloc[-5]), 2) if len(df) >= 5 and pd.notna(df["ma20"].iloc[-5]) else round(float(latest["ma20"]), 2),
        "had_low20_60d": bool(df["in_low20"].tail(60).any()),
        "had_low20_59d": bool(df["in_low20"].tail(59).any()),
        "had_low20_90d": bool(df["in_low20"].tail(90).any()),
        "had_low20_89d": bool(df["in_low20"].tail(89).any()),
        "bot_bias_val": round(b_bot_val, 6),
        "top_bias_val": round(b_top_val, 6),
        "b80_bias_val": round(b_80_val, 6),
        "bot_price": solve_target_price_for_bias(sum_249_append, b_bot_val),
        "top_price": solve_target_price_for_bias(sum_249_append, b_top_val),
        "grid_step": grid_step,
        "grid_tranches": grid_tranches,
        "live_ctx": {
            "last_20_closes": [round(float(x), 4) for x in closes[-20:]],
            "sum_250": round(sum_250, 4),
            "sum_60": round(sum_60, 4),
            "sum_50": round(sum_50, 4),
            "close_t250": round(float(closes[-250]), 4),
            "close_t60": round(float(closes[-60]), 4),
            "close_t50": round(float(closes[-50]), 4),
            "vol_sum_5": round(vol_sum_5, 1),
            "vol_sum_60": round(vol_sum_60, 1),
            "vol_t5": round(float(vols[-5]), 1),
            "vol_t60": round(float(vols[-60]), 1),
            "bias_cdf": bias_cdf,
        },
    }


def compute_hidden_crash_correlations(close_map, spy_series, name_map):
    corr_peers = {t: [] for t in close_map}
    if len(close_map) < 2:
        return corr_peers, {}

    panel = pd.DataFrame(close_map).sort_index()
    w_ret = panel.resample("W-FRI").last().pct_change(fill_method=None)

    cutoff_5y = w_ret.index.max() - pd.DateOffset(years=5)
    w_ret_5y = w_ret.loc[w_ret.index >= cutoff_5y]
    corr_5y = w_ret_5y.corr(min_periods=104)

    corr_down = pd.DataFrame(index=corr_5y.index, columns=corr_5y.columns, dtype=float)
    spy_corr_map = {}
    if spy_series is not None and len(spy_series) >= 260:
        spy_w = spy_series.resample("W-FRI").last().pct_change().reindex(w_ret.index)
        down_mask = spy_w <= -0.01
        if int(down_mask.sum()) >= 40:
            corr_down = w_ret.loc[down_mask].corr(min_periods=40)
        spy_5y = spy_w.reindex(w_ret_5y.index)
        for t in corr_5y.columns:
            sc = w_ret_5y[t].corr(spy_5y)
            spy_corr_map[t] = round(float(sc), 2) if pd.notna(sc) else None

    for c1 in corr_5y.columns:
        peers = []
        for c2 in corr_5y.columns:
            if c1 == c2:
                continue
            r5 = corr_5y.loc[c1, c2]
            rd = corr_down.loc[c1, c2] if (c1 in corr_down.index and c2 in corr_down.columns) else np.nan
            r5_ok = pd.notna(r5) and float(r5) >= CORR_THRESHOLD
            rd_ok = pd.notna(rd) and float(rd) >= CORR_THRESHOLD
            if r5_ok or rd_ok:
                r5_v = round(float(r5), 2) if pd.notna(r5) else 0.0
                rd_v = round(float(rd), 2) if pd.notna(rd) else 0.0
                peers.append({
                    "code": c2,
                    "name": name_map.get(c2, c2),
                    "corr_5y": r5_v,
                    "corr_down": rd_v,
                    "max_corr": max(r5_v, rd_v),
                    "is_hidden": bool((not r5_ok) and rd_ok),
                })
        peers.sort(key=lambda x: x["max_corr"], reverse=True)
        corr_peers[c1] = peers

    return corr_peers, spy_corr_map


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>美股36行业 ETF · 极简买卖看板</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 18px 16px 52px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text);
    }
    .container { max-width: 1380px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 16px;
    }
    h1 { margin: 0; font-size: 21px; font-weight: 700; }
    .meta { font-size: 13px; color: var(--muted); margin-top: 4px; }
    .header-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .nav-link {
      text-decoration: none; font-size: 13px; font-weight: 600;
      padding: 8px 13px; border-radius: 8px; border: 1px solid var(--border);
      background: #fff; color: #334155;
    }
    .nav-link:hover { background: #f1f5f9; }
    .nav-link.active { background: #0f172a; color: #fff; border-color: #0f172a; }

    .btn-live {
      padding: 8px 15px; border-radius: 8px; border: none;
      background: #2563eb; color: #fff; font-size: 13px; font-weight: 700;
      cursor: pointer;
    }
    .btn-live:hover { background: #1d4ed8; }
    .btn-live:disabled { background: #94a3b8; cursor: wait; }
    .live-pill {
      display: inline-block; font-size: 11px; font-weight: 700;
      padding: 2px 8px; border-radius: 999px; margin-left: 6px;
    }
    .pill-live { background: #dcfce7; color: #166534; }
    .pill-close { background: #e2e8f0; color: #475569; }

    .summary-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px; margin-bottom: 14px;
    }
    .stat-card {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 11px 14px; cursor: pointer; transition: transform .12s;
    }
    .stat-card:hover { transform: translateY(-1px); }
    .stat-card.active { outline: 2px solid #2563eb; }
    .stat-label { font-size: 12px; color: var(--muted); margin-bottom: 3px; }
    .stat-val { font-size: 23px; font-weight: 800; }
    .c-green { color: #15803d; }
    .c-yellow { color: #a16207; }
    .c-darkred { color: #b91c1c; }
    .c-blue { color: #2563eb; }

    .controls {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      margin-bottom: 12px;
    }
    .controls input, .controls select {
      padding: 8px 11px; border: 1px solid var(--border); border-radius: 8px;
      background: #fff; font-size: 13px; color: var(--text);
    }
    .controls input { min-width: 190px; }
    .btn-clear {
      padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px;
      background: #fff; color: #475569; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .btn-clear:hover { background: #f1f5f9; }
    .toggle-pro {
      margin-left: auto; display: inline-flex; align-items: center; gap: 6px;
      font-size: 12.5px; color: #475569; cursor: pointer; user-select: none;
      padding: 6px 10px; background: #fff; border: 1px solid var(--border); border-radius: 8px;
    }

    .table-wrap {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      overflow-x: auto; box-shadow: 0 1px 3px rgba(15,23,42,0.04);
    }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    thead th {
      position: sticky; top: 0; background: #f1f5f9; color: #334155;
      font-weight: 600; text-align: left; padding: 11px 12px;
      border-bottom: 1px solid var(--border); white-space: nowrap;
      cursor: pointer; user-select: none; z-index: 2;
    }
    thead th:hover { background: #e2e8f0; }
    tbody td { padding: 12px 12px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
    tbody tr:last-child td { border-bottom: none; }

    /* 清爽底色：只突出真正要动手的绿/红，观望保持白底 */
    tr.row-buy   { background-color: #dcfce7; }
    tr.row-buy:hover { background-color: #bbf7d0; }
    tr.row-watch { background-color: #fefce8; }
    tr.row-watch:hover { background-color: #fef9c3; }
    tr.row-warn  { background-color: #fff1f2; }
    tr.row-warn:hover { background-color: #ffe4e6; }
    tr.row-sell  { background-color: #fecaca; }
    tr.row-sell:hover { background-color: #fca5a5; }
    tr.row-normal:hover { background-color: #f8fafc; }

    /* 强相关 / 隐形撞车 自动置灰 */
    tr.row-corr-dim {
      background-color: #f1f5f9 !important;
      color: #94a3b8 !important;
    }
    tr.row-corr-dim * { color: #94a3b8 !important; }
    tr.row-corr-dim .status-pill { opacity: 0.4; }
    tr.row-corr-dim .corr-tag { color: #c2410c !important; }
    tr.row-corr-dim .corr-tag-hidden { color: #991b1b !important; }
    tr.row-selected { box-shadow: inset 4px 0 0 #2563eb; }

    .chk-cell { text-align: center; width: 56px; }
    .us-chk { width: 18px; height: 18px; cursor: pointer; accent-color: #2563eb; }

    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 700; }
    .copyable { cursor: pointer; padding: 2px 6px; border-radius: 5px; background: rgba(15,23,42,0.06); }
    .copyable:hover { background: rgba(37,99,235,0.14); }

    /* 红涨绿跌 */
    .chg-up { color: #dc2626; font-weight: 700; font-size: 12.5px; }
    .chg-down { color: #15803d; font-weight: 700; font-size: 12.5px; }
    .chg-flat { color: #64748b; font-size: 12.5px; }

    .name-main { font-weight: 700; font-size: 14.5px; color: #0f172a; }
    .sub-txt { font-size: 12px; color: #64748b; margin-top: 3px; }
    .pro-line {
      display: none; font-size: 11.5px; color: #475569; margin-top: 4px;
      padding-top: 4px; border-top: 1px dashed #cbd5e1;
    }
    body.show-pro .pro-line { display: block; }

    .pct-big { font-size: 16px; font-weight: 800; }
    .status-pill {
      display: inline-block; font-size: 12px; font-weight: 700;
      padding: 3px 9px; border-radius: 999px; white-space: nowrap;
    }
    .sp-buy    { background: #15803d; color: #fff; }
    .sp-watch  { background: #ca8a04; color: #fff; }
    .sp-warn   { background: #e11d48; color: #fff; }
    .sp-sell   { background: #991b1b; color: #fff; }
    .sp-normal { background: #e2e8f0; color: #475569; }

    .action-main { font-weight: 700; font-size: 14px; color: #0f172a; }
    .action-buy  { font-weight: 800; font-size: 14px; color: #15803d; }
    .action-warn { font-weight: 700; font-size: 14px; color: #b45309; }
    .action-sell { font-weight: 800; font-size: 14px; color: #991b1b; }

    .corr-tag {
      display: inline-block; margin-top: 4px; font-size: 11.5px; font-weight: 700;
      padding: 2px 7px; border-radius: 5px; background: #fff7ed; border: 1px solid #fb923c; color: #c2410c;
    }
    .corr-tag-hidden {
      display: inline-block; margin-top: 4px; font-size: 11.5px; font-weight: 700;
      padding: 2px 7px; border-radius: 5px; background: #fef2f2; border: 1px solid #f87171; color: #991b1b;
    }

    .toast {
      position: fixed; bottom: 20px; right: 20px; background: #0f172a; color: #fff;
      padding: 8px 14px; border-radius: 8px; font-size: 13px; opacity: 0;
      transition: opacity .2s; pointer-events: none; z-index: 99;
    }
    .toast.show { opacity: 0.94; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>美股36行业 ETF · 极简买卖看板</h1>
        <div class="meta" id="metaInfo"></div>
      </div>
      <div class="header-actions">
        <a class="nav-link" href="./index.html">A股40行业</a>
        <a class="nav-link" href="./margin_grid.html">网格实操</a>
        <a class="nav-link active" href="./us_index.html">美股36行业</a>
        <button class="btn-live" id="refreshLiveBtn" onclick="refreshIntradayQuotes()">
          ⚡ 刷新盘中实时价
        </button>
      </div>
    </header>

    <div class="summary-grid" id="summaryCards"></div>

    <div class="controls">
      <input type="text" id="searchInput" placeholder="搜索代码或行业名..." />
      <select id="sectorSelect"><option value="ALL">全部大类</option></select>
      <button class="btn-clear" onclick="clearSelected()">清空已选</button>
      <label class="toggle-pro">
        <input type="checkbox" id="proToggle" onchange="document.body.classList.toggle('show-pro', this.checked)" />
        显示专业参数（均线/量比/策略说明）
      </label>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="chk-cell" data-key="_selected">已选</th>
            <th data-key="ticker">代码 / 行业 ⇅</th>
            <th data-key="live_close">最新价 ⇅</th>
            <th data-key="live_pct">历史分位 ⇅</th>
            <th data-key="action_rank">今日指令 ⇅</th>
            <th data-key="buy_rank">什么时候买（自动算价）⇅</th>
            <th data-key="sell_rank">什么时候卖（自动算价）⇅</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>
  </div>
  <div class="toast" id="toast">已复制</div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const US_SEL_KEY = "selected_us_sectors_v1";

    let currentFilter = "ALL";
    let sortKey = "action_rank";
    let sortAsc = true;
    let liveModeText = "盘后最新收盘价";
    let liveQuotesMap = {};
    let selectedSet = new Set(loadSelected());

    const sectorSel = document.getElementById("sectorSelect");
    [...new Set(PAYLOAD.items.map(x => x.sector))].forEach(s => {
      const opt = document.createElement("option");
      opt.value = s; opt.textContent = s;
      sectorSel.appendChild(opt);
    });

    function loadSelected() {
      try {
        const arr = JSON.parse(localStorage.getItem(US_SEL_KEY) || "[]");
        const valid = new Set(PAYLOAD.items.map(x => x.ticker));
        return Array.isArray(arr) ? arr.filter(t => valid.has(t)) : [];
      } catch {
        return [];
      }
    }

    function saveSelected() {
      try { localStorage.setItem(US_SEL_KEY, JSON.stringify([...selectedSet])); } catch {}
    }

    function showToast(msg) {
      const t = document.getElementById("toast");
      t.textContent = msg;
      t.classList.add("show");
      setTimeout(() => t.classList.remove("show"), 1800);
    }

    function calcPctFromCdf(biasVal, cdf) {
      if (!cdf || cdf.length < 101) return 50.0;
      if (biasVal <= cdf[0]) return 0.0;
      if (biasVal >= cdf[100]) return 100.0;
      let lo = 0, hi = 100;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (cdf[mid] < biasVal) lo = mid + 1;
        else hi = mid;
      }
      const pHi = lo;
      const pLo = Math.max(0, pHi - 1);
      const vLo = cdf[pLo], vHi = cdf[pHi];
      if (vHi === vLo) return pHi;
      return Math.round((pLo + (biasVal - vLo) / (vHi - vLo)) * 10) / 10;
    }

    function solveTargetPrice(sum249, biasVal) {
      const f = 1.0 + biasVal;
      const denom = 250.0 - f;
      if (denom <= 0 || sum249 <= 0) return 0;
      return (f * sum249) / denom;
    }

    function projectUsIntradayVol(rawVol, tsStr) {
      if (!rawVol || rawVol <= 0) return 0;
      if (!tsStr || tsStr.length < 16) return rawVol;
      const parts = tsStr.slice(11, 16).split(":");
      if (parts.length < 2) return rawVol;
      const hh = parseInt(parts[0], 10);
      const mm = parseInt(parts[1], 10);
      if (isNaN(hh) || isNaN(mm)) return rawVol;
      const mins = hh * 60 + mm;
      if (mins > 570 && mins < 960) {
        return rawVol * (390.0 / Math.max(15, mins - 570));
      }
      return rawVol;
    }

    function evaluateItem(raw) {
      const q = liveQuotesMap[raw.ticker];
      const ctx = raw.live_ctx;

      let px = raw.close;
      let chgPct = raw.day_chg_pct;
      let ma20 = raw.ma20;
      let ma50 = raw.ma50;
      let ma60 = raw.ma60;
      let ma250 = raw.ma250;
      let bbUpper = raw.bb_upper;
      let volRatio = raw.vol_ratio;
      let ma20Ref5 = raw.ma20_5d_ago;
      let hadLow60 = raw.had_low20_60d;
      let hadLow90 = raw.had_low20_90d;
      let pct = raw.pct;
      let biasDec = raw.bias_pct / 100.0;
      let sum249 = ctx.sum_250 - ctx.close_t250;
      let isLive = false;
      let liveTs = "";

      if (q && q.price > 0) {
        isLive = true;
        px = q.price;
        chgPct = q.chgPct;
        liveTs = q.ts;

        const isNewDay = (q.dateStr && q.dateStr > raw.trade_date);
        const estVol = projectUsIntradayVol(q.vol, q.ts);

        let arr20;
        if (isNewDay) {
          sum249 = ctx.sum_250 - ctx.close_t250;
          ma250 = (sum249 + px) / 250.0;
          ma60 = (ctx.sum_60 - ctx.close_t60 + px) / 60.0;
          ma50 = (ctx.sum_50 - ctx.close_t50 + px) / 50.0;
          arr20 = ctx.last_20_closes.slice(1).concat([px]);
          ma20Ref5 = raw.ma20_4d_ago;
          if (estVol > 0) {
            const v5 = (ctx.vol_sum_5 - ctx.vol_t5 + estVol) / 5.0;
            const v60 = (ctx.vol_sum_60 - ctx.vol_t60 + estVol) / 60.0;
            if (v60 > 0) volRatio = v5 / v60;
          }
        } else {
          sum249 = ctx.sum_250 - raw.close;
          ma250 = (sum249 + px) / 250.0;
          ma60 = (ctx.sum_60 - raw.close + px) / 60.0;
          ma50 = (ctx.sum_50 - raw.close + px) / 50.0;
          arr20 = ctx.last_20_closes.slice(0, 19).concat([px]);
          if (estVol > 0 && raw.volume > 0) {
            const v5 = (ctx.vol_sum_5 - raw.volume + estVol) / 5.0;
            const v60 = (ctx.vol_sum_60 - raw.volume + estVol) / 60.0;
            if (v60 > 0) volRatio = v5 / v60;
          }
        }

        ma20 = arr20.reduce((a, b) => a + b, 0) / 20.0;
        const var20 = arr20.reduce((a, b) => a + Math.pow(b - ma20, 2), 0) / 19.0;
        bbUpper = ma20 + 2.0 * Math.sqrt(Math.max(0, var20));
        biasDec = (px - ma250) / ma250;
        pct = calcPctFromCdf(biasDec, ctx.bias_cdf);

        if (isNewDay) {
          hadLow60 = raw.had_low20_59d || (pct <= 20.0);
          hadLow90 = raw.had_low20_89d || (pct <= 20.0);
        }
      }

      const botPrice = solveTargetPrice(sum249, raw.bot_bias_val);
      const topPrice = solveTargetPrice(sum249, raw.top_bias_val);

      const aboveMa20 = px > ma20;
      const ma20Up = ma20 > ma20Ref5;
      const aboveMa60 = px > ma60;
      const aboveMa250 = px > ma250;
      const aboveBbUp = px > bbUpper;
      const vol110 = volRatio >= 1.10;
      const vol115 = volRatio >= 1.15;
      const vol120 = volRatio >= 1.20;

      const leftHit = pct <= raw.bottom_th;
      const r1Hit = hadLow60 && aboveMa20 && ma20Up && vol115;
      const r2Hit = hadLow90 && aboveMa60 && vol110;
      const r3Hit = aboveMa250 && aboveBbUp && vol120;

      const distText = (target) => {
        if (!target || target <= 0) return "";
        const d = (target / px - 1.0) * 100.0;
        return d < 0 ? `还需再跌 ${Math.abs(d).toFixed(1)}%` : `还需上涨 ${d.toFixed(1)}%`;
      };

      // ==================== 一、大白话「什么时候买」 ====================
      let buyTriggered = false;
      let buyWatching = false;
      let buyMain = "";
      let buySub = "";
      let buyCls = "action-main";

      if (raw.mode === "LEFT") {
        buyTriggered = leftHit;
        buyWatching = (!leftHit && pct <= Math.min(25, raw.bottom_th + 5));
        if (leftHit) {
          buyMain = `已跌到位，可分批买`;
          buySub = `已低于目标价 $${botPrice.toFixed(2)}（买点分位 ≤${raw.bottom_th}%）`;
          buyCls = "action-buy";
        } else {
          buyMain = `跌到 $${botPrice.toFixed(2)} 再买`;
          buySub = `${distText(botPrice)}（目标 ≤${raw.bottom_th}% 分位）`;
        }
      } else if (raw.mode === "R1") {
        buyTriggered = r1Hit;
        buyWatching = (!r1Hit && hadLow60);
        if (r1Hit) {
          buyMain = `已止跌放量，可买入`;
          buySub = `已站稳 $${ma20.toFixed(2)} 且成交量达标`;
          buyCls = "action-buy";
        } else if (hadLow60 && aboveMa20) {
          buyMain = `价格已到，等走稳放量买`;
          buySub = `已过 $${ma20.toFixed(2)}，等成交量放大再下手`;
          buyCls = "action-warn";
        } else if (hadLow60) {
          buyMain = `先别抄底，等涨破 $${ma20.toFixed(2)} 买`;
          buySub = `已在低位区，等放量涨回该价位才安全`;
        } else {
          buyMain = `暂不买，等先跌进低位`;
          buySub = `当前位置偏高，不追`;
        }
      } else if (raw.mode === "R2") {
        buyTriggered = r2Hit;
        buyWatching = (!r2Hit && hadLow90);
        if (r2Hit) {
          buyMain = `已突破放量，可买入`;
          buySub = `已放量站上 $${ma60.toFixed(2)}，底部确认`;
          buyCls = "action-buy";
        } else if (hadLow90 && aboveMa60) {
          buyMain = `价格已过，只差放量就买`;
          buySub = `已站上 $${ma60.toFixed(2)}，目前成交量还不够`;
          buyCls = "action-warn";
        } else if (hadLow90) {
          buyMain = `严禁抄底，等涨破 $${ma60.toFixed(2)} 买`;
          buySub = `${distText(ma60)}，且需成交量放大才买`;
        } else {
          buyMain = `暂不买，等跌进低位再看`;
          buySub = `当前未在低位区`;
        }
      } else if (raw.mode === "R3") {
        buyTriggered = r3Hit;
        buyWatching = (!r3Hit && aboveMa250 && px >= bbUpper * 0.97);
        if (r3Hit) {
          buyMain = `强势放量突破，可追涨`;
          buySub = `站稳年线且放量冲破 $${bbUpper.toFixed(2)}`;
          buyCls = "action-buy";
        } else {
          buyMain = `不抄底，等放量突破 $${bbUpper.toFixed(2)} 追`;
          buySub = `${distText(bbUpper)}（只做上涨趋势，跌了不接）`;
        }
      } else if (raw.mode === "LEFT_OR_R2") {
        buyTriggered = leftHit || r2Hit;
        buyWatching = (!buyTriggered && (pct <= 15 || hadLow90));
        if (leftHit) {
          buyMain = `已跌到位，可分批买`;
          buySub = `低于目标价 $${botPrice.toFixed(2)}`;
          buyCls = "action-buy";
        } else if (r2Hit) {
          buyMain = `已放量转强，可买入`;
          buySub = `站上 $${ma60.toFixed(2)} 且放量`;
          buyCls = "action-buy";
        } else {
          buyMain = `跌到 $${botPrice.toFixed(2)} 买，或涨破 $${ma60.toFixed(2)} 买`;
          buySub = `两边满足任意一个再动手`;
        }
      } else if (raw.mode === "R3_OR_BOUNCE") {
        buyTriggered = r3Hit || leftHit;
        buyWatching = (!buyTriggered && ((aboveMa250 && px >= bbUpper * 0.97) || pct <= 15));
        if (r3Hit) {
          buyMain = `强势放量突破，可追涨`;
          buySub = `已放量突破 $${bbUpper.toFixed(2)}`;
          buyCls = "action-buy";
        } else if (leftHit) {
          buyMain = `跌到位（仅做短反弹）`;
          buySub = `赚 10%~15% 就快跑，别长拿`;
          buyCls = "action-warn";
        } else {
          buyMain = `涨破 $${bbUpper.toFixed(2)} 追，或跌到 $${botPrice.toFixed(2)} 做短反弹`;
          buySub = `中间价位直接观望`;
        }
      }

      // ==================== 二、大白话「什么时候卖」（未到高位极简隐藏均线） ====================
      let sellMain = "";
      let sellSub = "";
      let sellCls = "action-main";
      let sellTriggered = false;

      const belowMa20 = px < ma20;
      const belowMa50 = px < ma50;
      const inTop = pct >= raw.top_th;
      const inWarn80 = pct >= 80.0;

      if (inTop) {
        if (raw.top_rule === "LEFT_SELL") {
          sellTriggered = true;
          sellMain = `立刻全部止盈`;
          sellSub = `已达 ${raw.top_th}% 历史大顶，别贪心`;
          sellCls = "action-sell";
        } else if (raw.top_rule === "LEFT_REDUCE") {
          sellTriggered = true;
          sellMain = belowMa20 ? `已跌破保护价，清仓卖出` : `开始分批减仓`;
          sellSub = belowMa20 ? `跌破 $${ma20.toFixed(2)}，落袋为安` : `剩余仓位跌破 $${ma20.toFixed(2)} 全卖`;
          sellCls = "action-sell";
        } else if (raw.top_rule === "MA50") {
          sellTriggered = belowMa50;
          sellMain = belowMa50 ? `跌破 $${ma50.toFixed(2)}，执行止盈` : `高位先拿着，跌破 $${ma50.toFixed(2)} 再卖`;
          sellSub = belowMa50 ? `趋势已破，卖出锁定利润` : `还在上涨趋势里，别急着卖飞`;
          sellCls = belowMa50 ? "action-sell" : "action-warn";
        } else {
          sellTriggered = belowMa20;
          sellMain = belowMa20 ? `跌破 $${ma20.toFixed(2)}，执行止盈` : `高位先拿着，跌破 $${ma20.toFixed(2)} 再卖`;
          sellSub = belowMa20 ? `高位转弱，卖出锁定利润` : `目前趋势未破，盯紧这个保护价`;
          sellCls = belowMa20 ? "action-sell" : "action-warn";
        }
      } else if (inWarn80) {
        sellMain = `进入高位，准备止盈`;
        sellSub = `涨到 $${topPrice.toFixed(2)} 以上开始盯卖出，现在别追高`;
        sellCls = "action-warn";
      } else {
        if (raw.top_rule === "LEFT_SELL") {
          sellMain = `涨到 $${topPrice.toFixed(2)} 直接卖`;
          sellSub = `到高位不恋战`;
        } else if (raw.top_rule === "SWING_6M") {
          sellMain = `买入后拿 3-6 个月就卖`;
          sellSub = `能源行情短，或涨到 $${topPrice.toFixed(2)} 卖`;
        } else {
          sellMain = `涨到 $${topPrice.toFixed(2)} 以上再考虑卖`;
          sellSub = `离高位还远，安心等`;
        }
      }

      // ==================== 三、综合「今日指令」与排序权重 ====================
      let rowLevel = "normal";
      let pillCls = "sp-normal";
      let statusText = "观望";
      let actionRank = 4;

      if (sellTriggered) {
        rowLevel = "sell"; pillCls = "sp-sell"; statusText = "🔴 立刻卖出"; actionRank = 0;
      } else if (inTop) {
        rowLevel = "sell"; pillCls = "sp-sell"; statusText = "🔴 高位盯卖"; actionRank = 1;
      } else if (buyTriggered) {
        rowLevel = "buy"; pillCls = "sp-buy"; statusText = "🟢 可以买入"; actionRank = 2;
      } else if (inWarn80) {
        rowLevel = "warn"; pillCls = "sp-warn"; statusText = "🟠 高位预警"; actionRank = 3;
      } else if (buyWatching) {
        rowLevel = "watch"; pillCls = "sp-watch"; statusText = "🟡 快到了"; actionRank = 3.5;
      }

      const proDetail =
        `策略:${raw.mode} | MA20=$${ma20.toFixed(2)} · MA50=$${ma50.toFixed(2)} · MA60=$${ma60.toFixed(2)} · MA250=$${ma250.toFixed(2)} · 布林上=$${bbUpper.toFixed(2)} · 量比=${volRatio.toFixed(2)} | ${raw.note}`;

      return {
        ...raw,
        is_live: isLive,
        live_ts: liveTs,
        live_close: px,
        live_chg_pct: chgPct,
        live_pct: pct,
        buy_main: buyMain,
        buy_sub: buySub,
        buy_cls: buyCls,
        sell_main: sellMain,
        sell_sub: sellSub,
        sell_cls: sellCls,
        row_level: rowLevel,
        pill_cls: pillCls,
        status_text: statusText,
        action_rank: actionRank,
        buy_rank: buyTriggered ? 0 : (buyWatching ? 1 : 2),
        sell_rank: sellTriggered ? 0 : (inTop ? 1 : (inWarn80 ? 2 : 3)),
        pro_detail: proDetail,
      };
    }

    function getConflicts(item) {
      return (item.high_corr || []).filter(p => selectedSet.has(p.code));
    }

    function toggleSelect(ticker, el) {
      const item = PAYLOAD.items.find(x => x.ticker === ticker);
      if (!item) return;

      if (el.checked) {
        const conflicts = getConflicts(item);
        if (conflicts.length > 0) {
          const lines = conflicts.map(c => {
            const reason = c.is_hidden
              ? `平时看似无关(${c.corr_5y.toFixed(2)})，但大盘暴跌时会一起崩(${c.corr_down.toFixed(2)})`
              : `走势高度同步（相关性 ${c.corr_5y.toFixed(2)}）`;
            return `• 和已选的「${c.code} ${c.name}」撞车：${reason}`;
          }).join("\n");
          const ok = window.confirm(
            `⚠️ 撞车提醒\n\n` +
            `「${item.ticker} ${item.name}」和你的已选标的会同涨同跌：\n${lines}\n\n` +
            `一起买等于重仓同一个风险，确定还要选吗？`
          );
          if (!ok) {
            el.checked = false;
            return;
          }
        }
        selectedSet.add(ticker);
        showToast(`已勾选 ${item.name}，同涨同跌的标的已自动变灰`);
      } else {
        selectedSet.delete(ticker);
      }
      saveSelected();
      renderAll();
    }

    function clearSelected() {
      if (selectedSet.size === 0) return;
      selectedSet.clear();
      saveSelected();
      renderAll();
      showToast("已清空勾选");
    }

    function refreshIntradayQuotes() {
      const btn = document.getElementById("refreshLiveBtn");
      btn.disabled = true;
      btn.textContent = "⏳ 正在拉取最新价...";

      const tickers = PAYLOAD.items.map(x => x.ticker);
      const qCodes = tickers.map(t => `us${t}`).join(",");
      const script = document.createElement("script");
      script.charset = "gbk";
      script.src = `https://qt.gtimg.cn/q=${qCodes}&_t=${Date.now()}`;

      let finished = false;
      const done = (okCount, errMsg) => {
        if (finished) return;
        finished = true;
        btn.disabled = false;
        btn.textContent = "⚡ 刷新盘中实时价";
        if (script.parentNode) script.parentNode.removeChild(script);
        if (okCount > 0) {
          const nowStr = new Date().toLocaleTimeString("zh-CN", { hour12: false });
          liveModeText = `盘中实时价（已更新 ${okCount} 只 @ ${nowStr}）`;
          renderAll();
          showToast(`已刷新 ${okCount} 只 ETF 的最新价与买卖指令`);
        } else {
          showToast(errMsg || "暂时连不上实时行情，保留最新收盘价");
        }
      };

      const timer = setTimeout(() => done(0, "连接超时，保留最新收盘价"), 8000);

      script.onload = () => {
        clearTimeout(timer);
        let ok = 0;
        tickers.forEach(t => {
          const rawStr = window[`v_us${t}`];
          if (typeof rawStr === "string" && rawStr.includes("~")) {
            const p = rawStr.split("~");
            const px = parseFloat(p[3]);
            const prevC = parseFloat(p[4]);
            const vol = parseFloat(p[6]) || 0;
            const ts = (p[30] || "").trim();
            const chgPct = (p[32] !== undefined && p[32] !== "")
              ? parseFloat(p[32])
              : (prevC > 0 ? ((px / prevC - 1.0) * 100.0) : 0.0);
            if (!isNaN(px) && px > 0) {
              liveQuotesMap[t] = {
                price: px,
                prevClose: prevC,
                chgPct: Math.round(chgPct * 100) / 100,
                vol: vol,
                ts: ts,
                dateStr: ts.length >= 10 ? ts.slice(0, 10) : "",
              };
              ok++;
            }
          }
        });
        done(ok);
      };

      script.onerror = () => {
        clearTimeout(timer);
        done(0, "实时行情加载失败");
      };

      document.head.appendChild(script);
    }

    function renderAll() {
      const evaluated = PAYLOAD.items.map(evaluateItem);
      const isLiveActive = Object.keys(liveQuotesMap).length > 0;

      document.getElementById("metaInfo").innerHTML =
        `最新收盘：${PAYLOAD.latest_trade_date} ｜ 数据状态：<span class="live-pill ${isLiveActive ? 'pill-live' : 'pill-close'}">${liveModeText}</span>`;

      const cnt = { ALL: evaluated.length, buy: 0, watch: 0, sell: 0, SELECTED: selectedSet.size };
      evaluated.forEach(x => {
        if (x.row_level === "buy") cnt.buy++;
        else if (x.row_level === "watch") cnt.watch++;
        else if (x.row_level === "sell" || x.row_level === "warn") cnt.sell++;
      });

      const cards = [
        { k: "ALL", label: "全部行业", val: cnt.ALL, cls: "" },
        { k: "buy", label: "🟢 今天可以买", val: cnt.buy, cls: "c-green" },
        { k: "watch", label: "🟡 快到买点了", val: cnt.watch, cls: "c-yellow" },
        { k: "sell", label: "🔴 高位/该卖了", val: cnt.sell, cls: "c-darkred" },
        { k: "SELECTED", label: "已勾选（防撞车）", val: cnt.SELECTED, cls: "c-blue" },
      ];

      const box = document.getElementById("summaryCards");
      box.innerHTML = cards.map(c => `
        <div class="stat-card ${currentFilter === c.k ? 'active' : ''}" data-filter="${c.k}">
          <div class="stat-label">${c.label}</div>
          <div class="stat-val ${c.cls}">${c.val}</div>
        </div>
      `).join("");
      box.querySelectorAll(".stat-card").forEach(el => {
        el.onclick = () => { currentFilter = el.dataset.filter; renderAll(); };
      });

      const q = document.getElementById("searchInput").value.trim().toLowerCase();
      const sec = sectorSel.value;

      let rows = evaluated.filter(x => {
        if (currentFilter === "SELECTED") { if (!selectedSet.has(x.ticker)) return false; }
        else if (currentFilter === "sell") { if (x.row_level !== "sell" && x.row_level !== "warn") return false; }
        else if (currentFilter !== "ALL" && x.row_level !== currentFilter) return false;

        if (sec !== "ALL" && x.sector !== sec) return false;
        if (q) {
          const hay = `${x.ticker} ${x.name} ${x.sector} ${x.buy_main} ${x.sell_main}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      rows.sort((a, b) => {
        if (sortKey === "_selected") {
          const sa = selectedSet.has(a.ticker) ? 1 : 0;
          const sb = selectedSet.has(b.ticker) ? 1 : 0;
          if (sa !== sb) return sortAsc ? sb - sa : sa - sb;
          return a.live_pct - b.live_pct;
        }
        const va = a[sortKey], vb = b[sortKey];
        if (va === vb) return a.live_pct - b.live_pct;
        if (typeof va === "number" && typeof vb === "number") return sortAsc ? va - vb : vb - va;
        return sortAsc ? String(va).localeCompare(String(vb), "zh") : String(vb).localeCompare(String(va), "zh");
      });

      const tbody = document.getElementById("tableBody");
      tbody.innerHTML = rows.map(x => {
        const isSel = selectedSet.has(x.ticker);
        const conflicts = getConflicts(x);
        const isDim = !isSel && conflicts.length > 0;

        let trCls = [`row-${x.row_level}`];
        if (isDim) trCls.push("row-corr-dim");
        if (isSel) trCls.push("row-selected");

        const chgCls = x.live_chg_pct > 0 ? "chg-up" : (x.live_chg_pct < 0 ? "chg-down" : "chg-flat");
        const chgStr = `${x.live_chg_pct > 0 ? '+' : ''}${x.live_chg_pct.toFixed(2)}%`;

        let corrHtml = "";
        if (conflicts.length > 0) {
          const c = conflicts[0];
          const more = conflicts.length > 1 ? ` 等${conflicts.length}只` : "";
          if (isSel) {
            corrHtml = `<div><span class="corr-tag-hidden">⚠️ 和已选的「${c.name}」撞车${more}</span></div>`;
          } else if (c.is_hidden) {
            corrHtml = `<div><span class="corr-tag-hidden">撞车置灰：暴跌时会和「${c.name}」一起跌${more}</span></div>`;
          } else {
            corrHtml = `<div><span class="corr-tag">撞车置灰：和「${c.name}」走势同步(${c.corr_5y.toFixed(2)})${more}</span></div>`;
          }
        }

        return `
          <tr class="${trCls.join(' ')}">
            <td class="chk-cell">
              <input type="checkbox" class="us-chk" ${isSel ? "checked" : ""}
                     onchange="toggleSelect('${x.ticker}', this)" />
            </td>
            <td>
              <div>
                <span class="mono copyable" onclick="navigator.clipboard.writeText('${x.ticker}'); showToast('已复制 ${x.ticker}')">${x.ticker}</span>
                <span class="name-main" style="margin-left:6px">${x.name}</span>
              </div>
              <div class="sub-txt">${x.sector}</div>
              ${corrHtml}
              <div class="pro-line">${x.pro_detail}</div>
            </td>
            <td>
              <div class="mono">$${x.live_close.toFixed(2)}</div>
              <div class="${chgCls}">${chgStr} ${x.is_live ? '⚡实时' : ''}</div>
            </td>
            <td>
              <div class="pct-big">${x.live_pct.toFixed(1)}%</div>
            </td>
            <td>
              <span class="status-pill ${x.pill_cls}">${x.status_text}</span>
            </td>
            <td>
              <div class="${x.buy_cls}">${x.buy_main}</div>
              <div class="sub-txt">${x.buy_sub}</div>
            </td>
            <td>
              <div class="${x.sell_cls}">${x.sell_main}</div>
              <div class="sub-txt">${x.sell_sub}</div>
            </td>
          </tr>
        `;
      }).join("");
    }

    document.querySelectorAll("thead th").forEach(th => {
      th.onclick = () => {
        const k = th.dataset.key;
        if (sortKey === k) sortAsc = !sortAsc;
        else { sortKey = k; sortAsc = true; }
        renderAll();
      };
    });
    document.getElementById("searchInput").oninput = renderAll;
    sectorSel.onchange = renderAll;

    renderAll();
  </script>
</body>
</html>
"""


def main():
    items = []
    latest_dates = []
    close_map = {}
    name_map = {row[0]: row[1] for row in US_ETF_CONFIG}

    spy_df = update_single_us_etf("SPY")
    spy_series = spy_df.set_index("date")["close"] if not spy_df.empty else None

    for row in US_ETF_CONFIG:
        ticker, name, level, sector, mode, bot_th, top_th, top_rule, note = row
        df = update_single_us_etf(ticker)
        if len(df) < 260:
            print(f"[WARN] {ticker} {name} 数据不足 ({len(df)} 条)，跳过")
            continue

        snap = build_item_snapshot(ticker, name, level, sector, mode, bot_th, top_th, top_rule, note, df)
        if snap is None:
            continue

        close_map[ticker] = df.set_index("date")["close"]
        latest_dates.append(snap["trade_date"])
        items.append(snap)
        print(f"[OK] {ticker:5s} {name:10s} | {snap['trade_date']} | ${snap['close']:6.2f} | pct={snap['pct']:5.1f}%")

    corr_peers, spy_corr_map = compute_hidden_crash_correlations(close_map, spy_series, name_map)
    for it in items:
        it["high_corr"] = corr_peers.get(it["ticker"], [])
        it["spy_corr"] = spy_corr_map.get(it["ticker"])

    items.sort(key=lambda x: x["pct"])
    payload = {
        "generated_at": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "latest_trade_date": max(latest_dates) if latest_dates else "-",
        "items": items,
    }

    with open(os.path.join(DOCS_DIR, "us_data.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    with open(os.path.join(DOCS_DIR, "us_index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n极简版美股36行业看板生成完成：共 {len(items)} 只 -> {DOCS_DIR}/us_index.html")


if __name__ == "__main__":
    main()
