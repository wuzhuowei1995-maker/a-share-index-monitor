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
CORR_THRESHOLD = 0.75  # 近5年周度相关 >= 0.75 或 SPY大跌周相关 >= 0.75 均触发置灰与警告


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
    """拉取/更新美股全历史前复权 OHLCV（自动对齐分红除权），失败时回退本地缓存"""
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
    """精确反解：当价格为多少美元时，bias250 恰好等于 bias_val"""
    factor = 1.0 + float(bias_val)
    denom = 250.0 - factor
    if denom <= 0 or sum_249 <= 0:
        return 0.0
    return round(float(factor * sum_249 / denom), 2)


def build_item_snapshot(ticker, name, level, sector, mode, bottom_th, top_th, top_rule, note, df):
    """计算收盘静态指标 + 打包供前端盘中实时动态重算的极简滑动窗口参数"""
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

    # 101 点分位查找表（0%~100%），供前端盘中实时换算分位（精度 ±0.1%）
    bias_cdf = [round(float(x), 6) for x in np.percentile(valid_bias, np.linspace(0, 100, 101))]

    # 历史低位区标记（<= 20% 分位），用于 R1(近60日) / R2(近90日) 实时判断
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
    """
    双保险相关性引擎（近5年周度 + SPY大跌周 <= -1%）：
    满足 corr_5y >= 0.75 OR corr_down >= 0.75 即录入置灰与弹窗警告名单
    """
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
  <title>美股36细分行业 ETF · 动态底顶与隐形撞车监控</title>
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
    .container { max-width: 1520px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 16px;
    }
    h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
    .meta { font-size: 13px; color: var(--muted); margin-top: 3px; }
    .header-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .nav-link {
      text-decoration: none; font-size: 13px; font-weight: 600;
      padding: 8px 13px; border-radius: 8px; border: 1px solid var(--border);
      background: #fff; color: #334155;
    }
    .nav-link:hover { background: #f1f5f9; }
    .nav-link.active { background: #0f172a; color: #fff; border-color: #0f172a; }

    .btn-live {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 8px 15px; border-radius: 8px; border: none;
      background: #2563eb; color: #fff; font-size: 13px; font-weight: 700;
      cursor: pointer; transition: background .15s;
    }
    .btn-live:hover { background: #1d4ed8; }
    .btn-live:disabled { background: #94a3b8; cursor: wait; }
    .live-pill {
      display: inline-block; font-size: 11px; font-weight: 700;
      padding: 2px 7px; border-radius: 999px; margin-left: 6px;
    }
    .pill-live { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .pill-close { background: #e2e8f0; color: #475569; }

    .summary-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px; margin-bottom: 14px;
    }
    .stat-card {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 11px 14px; cursor: pointer; transition: transform .12s, box-shadow .12s;
    }
    .stat-card:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(15,23,42,0.06); }
    .stat-card.active { outline: 2px solid #2563eb; }
    .stat-label { font-size: 12px; color: var(--muted); margin-bottom: 3px; }
    .stat-val { font-size: 23px; font-weight: 700; }
    .c-green { color: #15803d; }
    .c-yellow { color: #a16207; }
    .c-lightred { color: #e11d48; }
    .c-darkred { color: #991b1b; }
    .c-blue { color: #2563eb; }
    .c-purple { color: #7c3aed; }

    .controls {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      margin-bottom: 12px;
    }
    .controls input, .controls select {
      padding: 8px 11px; border: 1px solid var(--border); border-radius: 8px;
      background: #fff; font-size: 13px; color: var(--text);
    }
    .controls input { min-width: 210px; }
    .btn-clear {
      padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px;
      background: #fff; color: #475569; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .btn-clear:hover { background: #f1f5f9; color: #0f172a; }
    .legend {
      margin-left: auto; display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; color: var(--muted);
    }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: middle; }

    .table-wrap {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      overflow-x: auto; box-shadow: 0 1px 3px rgba(15,23,42,0.04);
    }
    table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
    thead th {
      position: sticky; top: 0; background: #f1f5f9; color: #334155;
      font-weight: 600; text-align: left; padding: 11px 10px;
      border-bottom: 1px solid var(--border); white-space: nowrap;
      cursor: pointer; user-select: none; z-index: 2;
    }
    thead th:hover { background: #e2e8f0; }
    tbody td { padding: 10px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
    tbody tr:last-child td { border-bottom: none; }

    /* 四档信号着色 */
    tr.row-buy      { background-color: #dcfce7; }
    tr.row-buy:hover { background-color: #bbf7d0; }
    tr.row-watch    { background-color: #fef9c3; }
    tr.row-watch:hover { background-color: #fef08a; }
    tr.row-warn     { background-color: #ffe4e6; }
    tr.row-warn:hover { background-color: #fecdd3; }
    tr.row-sell     { background-color: #fca5a5; }
    tr.row-sell:hover { background-color: #f87171; }
    tr.row-normal:hover { background-color: #f8fafc; }

    /* 强相关 & 隐形撞车 自动置灰 */
    tr.row-corr-dim {
      background-color: #f1f5f9 !important;
      color: #94a3b8 !important;
    }
    tr.row-corr-dim .idx-name,
    tr.row-corr-dim .pct-val,
    tr.row-corr-dim .mono,
    tr.row-corr-dim .cond-main,
    tr.row-corr-dim .tp-normal,
    tr.row-corr-dim .tp-warn,
    tr.row-corr-dim .tp-alert,
    tr.row-corr-dim .chg-up,
    tr.row-corr-dim .chg-down {
      color: #94a3b8 !important;
    }
    tr.row-corr-dim .badge, tr.row-corr-dim .mode-chip { opacity: 0.42; }
    tr.row-selected { box-shadow: inset 4px 0 0 #2563eb; }

    .chk-cell { text-align: center; width: 58px; }
    .us-chk { width: 18px; height: 18px; cursor: pointer; accent-color: #2563eb; vertical-align: middle; }

    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 700; }
    .copyable { cursor: pointer; padding: 2px 6px; border-radius: 5px; background: rgba(15,23,42,0.06); }
    .copyable:hover { background: rgba(37,99,235,0.14); }

    /* 红涨绿跌 */
    .chg-up { color: #dc2626; font-weight: 700; font-size: 12px; }
    .chg-down { color: #15803d; font-weight: 700; font-size: 12px; }
    .chg-flat { color: #64748b; font-weight: 600; font-size: 12px; }

    .idx-name { font-weight: 700; color: #0f172a; }
    .sub-meta { font-size: 12px; color: #475569; margin-top: 2px; line-height: 1.45; }
    .pct-val { font-size: 15px; font-weight: 800; }

    .badge {
      display: inline-block; font-size: 11px; font-weight: 700;
      padding: 2px 7px; border-radius: 999px; margin-left: 5px; white-space: nowrap;
    }
    .b-buy    { background: #15803d; color: #fff; }
    .b-watch  { background: #ca8a04; color: #fff; }
    .b-warn   { background: #f43f5e; color: #fff; }
    .b-sell   { background: #991b1b; color: #fff; }
    .b-normal { background: #e2e8f0; color: #475569; }

    .mode-chip {
      display: inline-block; font-size: 11px; font-weight: 700;
      padding: 1px 6px; border-radius: 4px; margin-right: 4px; white-space: nowrap;
    }
    .mc-left   { background: #dbeafe; color: #1e40af; }
    .mc-right  { background: #f3e8ff; color: #6b21a8; }
    .mc-hybrid { background: #ffedd5; color: #9a3412; }

    .corr-warn-tag {
      display: inline-block; margin-top: 4px; font-size: 11px; font-weight: 700;
      padding: 2px 7px; border-radius: 5px; background: #fff7ed;
      border: 1px solid #fb923c; color: #c2410c; white-space: nowrap;
    }
    .corr-hidden-tag {
      display: inline-block; margin-top: 4px; font-size: 11px; font-weight: 700;
      padding: 2px 7px; border-radius: 5px; background: #fef2f2;
      border: 1px solid #f87171; color: #991b1b; white-space: nowrap;
    }
    .corr-overlap-tag {
      display: inline-block; margin-top: 4px; font-size: 11px; font-weight: 700;
      padding: 2px 7px; border-radius: 5px; background: #fee2e2;
      border: 1px solid #dc2626; color: #7f1d1d; white-space: nowrap;
    }

    .cond-main { font-weight: 700; color: #0f172a; }
    .ok-tick { color: #15803d; font-weight: 700; }
    .no-tick { color: #64748b; }
    .tp-normal { font-weight: 600; color: #0f172a; }
    .tp-warn   { font-weight: 700; color: #b45309; }
    .tp-alert  { font-weight: 800; color: #991b1b; }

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
        <h1>美股36细分行业 ETF · 动态底顶与隐形撞车看板</h1>
        <div class="meta" id="metaInfo"></div>
      </div>
      <div class="header-actions">
        <a class="nav-link" href="./index.html">A股40行业</a>
        <a class="nav-link" href="./margin_grid.html">网格实操</a>
        <a class="nav-link active" href="./us_index.html">美股36行业</a>
        <button class="btn-live" id="refreshLiveBtn" onclick="refreshIntradayQuotes()">
          ⚡ 刷新盘中实时数据
        </button>
      </div>
    </header>

    <div class="summary-grid" id="summaryCards"></div>

    <div class="controls">
      <input type="text" id="searchInput" placeholder="搜索代码 / 行业名 / 大类 / 战法..." />
      <select id="sectorSelect"><option value="ALL">全部大类</option></select>
      <select id="modeSelect">
        <option value="ALL">全部战法（左侧 + 特殊右侧）</option>
        <option value="LEFT">仅左侧分位标的（27只）</option>
        <option value="SPECIAL">仅特殊右侧/双轨标的（9只）</option>
      </select>
      <button class="btn-clear" onclick="clearSelected()">清空已勾选持仓</button>
      <div class="legend">
        <span><i class="dot" style="background:#22c55e"></i>触发买点(左/右)</span>
        <span><i class="dot" style="background:#eab308"></i>低位/右侧观察</span>
        <span><i class="dot" style="background:#fb7185"></i>超80%预警</span>
        <span><i class="dot" style="background:#991b1b"></i>触顶/止盈</span>
        <span><i class="dot" style="background:#cbd5e1;border:1px solid #94a3b8"></i>5Y或大跌周≥0.75置灰</span>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="chk-cell" data-key="_selected">已选</th>
            <th data-key="ticker">代码 ⇅</th>
            <th data-key="name">名称与大类 ⇅</th>
            <th data-key="live_close">最新价 / 涨跌 ⇅</th>
            <th data-key="live_pct">当日分位 ⇅</th>
            <th data-key="buy_priority">底部买入阈值（动态价/指标）⇅</th>
            <th data-key="sell_priority">顶部卖出阈值（动态价/均线）⇅</th>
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
    let sortKey = "live_pct";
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
      const frac = (biasVal - vLo) / (vHi - vLo);
      return Math.round((pLo + frac) * 10) / 10;
    }

    function solveTargetPrice(sum249, biasVal) {
      const f = 1.0 + biasVal;
      const denom = 250.0 - f;
      if (denom <= 0 || sum249 <= 0) return 0;
      return (f * sum249) / denom;
    }

    // 美股盘中成交量按已开盘分钟数线性折算全日预测成交量（美东 09:30~16:00 = 390分钟）
    function projectUsIntradayVol(rawVol, tsStr) {
      if (!rawVol || rawVol <= 0) return 0;
      if (!tsStr || tsStr.length < 16) return rawVol;
      const parts = tsStr.slice(11, 16).split(":");
      if (parts.length < 2) return rawVol;
      const hh = parseInt(parts[0], 10);
      const mm = parseInt(parts[1], 10);
      if (isNaN(hh) || isNaN(mm)) return rawVol;
      const mins = hh * 60 + mm;
      const openM = 9 * 60 + 30;
      const closeM = 16 * 60;
      if (mins > openM && mins < closeM) {
        const elapsed = Math.max(15, mins - openM);
        return rawVol * (390.0 / elapsed);
      }
      return rawVol;
    }

    // 核心动态计算引擎：盘后收盘与盘中实时共用同一套无误差重算逻辑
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
      let prevClose = raw.prev_close;
      let prevMa60 = raw.prev_ma60;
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
          prevClose = raw.close;
          prevMa60 = raw.ma60;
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
      const crossedMa60Today = (px > ma60) && (prevClose <= prevMa60);
      const aboveMa250 = px > ma250;
      const aboveBbUp = px > bbUpper;
      const vol110 = volRatio >= 1.10;
      const vol115 = volRatio >= 1.15;
      const vol120 = volRatio >= 1.20;

      const r1Hit = hadLow60 && aboveMa20 && ma20Up && vol115;
      const r2Hit = hadLow90 && aboveMa60 && vol110;
      const r3Hit = aboveMa250 && aboveBbUp && vol120;
      const leftHit = pct <= raw.bottom_th;

      let buyTriggered = false;
      let buyWatching = false;
      let buyMain = "";
      let buySub = "";
      let modeBadge = "";

      const distStr = (target) => {
        if (!target || target <= 0) return "";
        const d = (target / px - 1.0) * 100.0;
        return `${d >= 0 ? '+' : ''}${d.toFixed(1)}%`;
      };
      const chk = (ok, txt) => `<span class="${ok ? 'ok-tick' : 'no-tick'}">${ok ? '✓' : '✗'}${txt}</span>`;

      if (raw.mode === "LEFT") {
        modeBadge = `<span class="mode-chip mc-left">左侧B${raw.bottom_th}</span>`;
        buyTriggered = leftHit;
        buyWatching = (!leftHit && pct <= Math.min(25, raw.bottom_th + 5));
        buyMain = leftHit
          ? `★ 触发左侧买点（≤${raw.bottom_th}%）`
          : `目标 ≤${raw.bottom_th}%（≈$${botPrice.toFixed(2)}）`;
        buySub = leftHit
          ? `已低于触发价 $${botPrice.toFixed(2)} · 建议分批建仓`
          : `距触发价 ${distStr(botPrice)} · 参考步长 ${raw.grid_step.toFixed(1)}%`;
      } else if (raw.mode === "R1") {
        modeBadge = `<span class="mode-chip mc-right">低位右侧R1</span>`;
        buyTriggered = r1Hit;
        buyWatching = (!r1Hit && hadLow60);
        buyMain = r1Hit ? `★ 触发 R1 企稳放量买点` : `等低位站上MA20($${ma20.toFixed(2)})+量比≥1.15`;
        buySub = `${chk(hadLow60, '60日低位')} · ${chk(aboveMa20, `>MA20($${ma20.toFixed(2)})`)} · ${chk(ma20Up, 'MA20向上')} · ${chk(vol115, `量比${volRatio.toFixed(2)}`)}`;
      } else if (raw.mode === "R2") {
        modeBadge = `<span class="mode-chip mc-right">低位右侧R2</span>`;
        buyTriggered = r2Hit;
        buyWatching = (!r2Hit && hadLow90);
        buyMain = r2Hit
          ? (crossedMa60Today ? `★ 今日放量突破MA60` : `★ 满足 R2 低位站上MA60`)
          : `禁盲接 · 等低位站上MA60($${ma60.toFixed(2)})+量比≥1.10`;
        buySub = `${chk(hadLow90, '90日低位')} · ${chk(aboveMa60, `>MA60($${ma60.toFixed(2)})`)} · ${chk(vol110, `量比${volRatio.toFixed(2)}`)}`;
      } else if (raw.mode === "R3") {
        modeBadge = `<span class="mode-chip mc-right">纯右侧R3</span>`;
        buyTriggered = r3Hit;
        buyWatching = (!r3Hit && aboveMa250 && px >= bbUpper * 0.97);
        buyMain = r3Hit ? `★ 触发 R3 趋势放量突破` : `年线上($${ma250.toFixed(2)})破布林上轨($${bbUpper.toFixed(2)})`;
        buySub = `${chk(aboveMa250, `>MA250($${ma250.toFixed(2)})`)} · ${chk(aboveBbUp, `>BB上($${bbUpper.toFixed(2)})`)} · ${chk(vol120, `量比${volRatio.toFixed(2)}`)}`;
      } else if (raw.mode === "LEFT_OR_R2") {
        modeBadge = `<span class="mode-chip mc-hybrid">双轨 B${raw.bottom_th}/R2</span>`;
        buyTriggered = leftHit || r2Hit;
        buyWatching = (!buyTriggered && (pct <= 15 || hadLow90));
        buyMain = leftHit
          ? `★ 触发左侧B${raw.bottom_th}买点`
          : (r2Hit ? `★ 触发 R2 放量站上MA60` : `左≤${raw.bottom_th}%($${botPrice.toFixed(2)}) 或 右R2($${ma60.toFixed(2)})`);
        buySub = `${chk(leftHit, `左B${raw.bottom_th}`)} ｜ ${chk(hadLow90, '90日低位')} ${chk(aboveMa60, `>MA60`)} ${chk(vol110, `量${volRatio.toFixed(2)}`)}`;
      } else if (raw.mode === "R3_OR_BOUNCE") {
        modeBadge = `<span class="mode-chip mc-hybrid">R3为主/B10反抽</span>`;
        buyTriggered = r3Hit || leftHit;
        buyWatching = (!buyTriggered && ((aboveMa250 && px >= bbUpper * 0.97) || pct <= 15));
        buyMain = r3Hit
          ? `★ 触发 R3 右侧主升突破`
          : (leftHit ? `⚡ 触B${raw.bottom_th}(仅博1-3M快反抽)` : `R3破BB上($${bbUpper.toFixed(2)}) 或 B${raw.bottom_th}($${botPrice.toFixed(2)})快反抽`);
        buySub = `${chk(aboveMa250, `>MA250($${ma250.toFixed(2)})`)} · ${chk(aboveBbUp, `>BB上`)} · ${chk(vol120, `量${volRatio.toFixed(2)}`)}`;
      }

      let sellCls = "tp-normal";
      let sellMain = "";
      let sellSub = "";
      let sellTriggered = false;

      const belowMa20 = px < ma20;
      const belowMa50 = px < ma50;
      const inTop = pct >= raw.top_th;
      const inWarn80 = pct >= 80.0;

      if (raw.top_rule === "LEFT_SELL") {
        if (inTop) {
          sellTriggered = true; sellCls = "tp-alert";
          sellMain = `★ 触${raw.top_th}%真左侧顶 · 直接止盈`;
          sellSub = `当前 ${pct.toFixed(1)}% ≥ ${raw.top_th}%（T90后回撤率86%）`;
        } else if (inWarn80) {
          sellCls = "tp-warn";
          sellMain = `超80%警惕 · 接近${raw.top_th}%左侧顶`;
          sellSub = `目标止盈价 ≈ $${topPrice.toFixed(2)}（距现价 ${distStr(topPrice)}）`;
        } else {
          sellMain = `≥${raw.top_th}% 左侧直接止盈（≈$${topPrice.toFixed(2)}）`;
          sellSub = `唯一左侧顶标的 · 距顶 ${distStr(topPrice)}`;
        }
      } else if (raw.top_rule === "MA50") {
        if (inTop) {
          sellTriggered = belowMa50;
          sellCls = belowMa50 ? "tp-alert" : "tp-warn";
          sellMain = belowMa50 ? `★ 触顶且破MA50 · 执行止盈` : `动量持有 · 守MA50($${ma50.toFixed(2)})`;
          sellSub = `当前 ${pct.toFixed(1)}% ≥ ${raw.top_th}% · 距MA50 ${distStr(ma50)}`;
        } else if (inWarn80) {
          sellCls = "tp-warn";
          sellMain = `超80%动量区 · 严禁左侧清仓`;
          sellSub = `达${raw.top_th}%($${topPrice.toFixed(2)})后守 MA50=$${ma50.toFixed(2)}`;
        } else {
          sellMain = `≥${raw.top_th}% 破MA50止盈（MA50=$${ma50.toFixed(2)}）`;
          sellSub = `T${raw.top_th}≈$${topPrice.toFixed(2)}（强趋势防洗盘）`;
        }
      } else if (raw.top_rule === "LEFT_REDUCE") {
        if (inTop) {
          sellTriggered = true; sellCls = "tp-alert";
          sellMain = belowMa20 ? `★ 触顶破MA20 · 清仓止盈` : `★ 触${raw.top_th}% · 左侧分批减仓`;
          sellSub = `余仓守 MA20=$${ma20.toFixed(2)}（当前 ${pct.toFixed(1)}%）`;
        } else if (inWarn80) {
          sellCls = "tp-warn";
          sellMain = `超80%预警 · 准备${raw.top_th}%减仓`;
          sellSub = `T${raw.top_th}≈$${topPrice.toFixed(2)} · 动态 MA20=$${ma20.toFixed(2)}`;
        } else {
          sellMain = `≥${raw.top_th}% 分批减仓 / 破MA20清`;
          sellSub = `T${raw.top_th}≈$${topPrice.toFixed(2)} · 动态 MA20=$${ma20.toFixed(2)}`;
        }
      } else if (raw.top_rule === "SWING_6M") {
        if (inTop) {
          sellTriggered = belowMa20;
          sellCls = belowMa20 ? "tp-alert" : "tp-warn";
          sellMain = belowMa20 ? `★ 触顶破MA20 · 波段兑现` : `高位波段 · 紧守MA20($${ma20.toFixed(2)})`;
          sellSub = `能源短周期不跨年 · 持仓满3-6M同步兑现`;
        } else if (inWarn80) {
          sellCls = "tp-warn";
          sellMain = `超80%波段止盈区 · 守MA20($${ma20.toFixed(2)})`;
          sellSub = `勿恋战12M · T${raw.top_th}≈$${topPrice.toFixed(2)}`;
        } else {
          sellMain = `3-6M波段止盈 / ≥${raw.top_th}%破MA20`;
          sellSub = `动态 MA20=$${ma20.toFixed(2)} · T${raw.top_th}≈$${topPrice.toFixed(2)}`;
        }
      } else {
        const strongTag = raw.top_rule === "MA20_STRONG" ? "强警报" : "动量";
        if (inTop) {
          sellTriggered = belowMa20;
          sellCls = belowMa20 ? "tp-alert" : "tp-warn";
          sellMain = belowMa20 ? `★ 触顶破MA20 · 执行止盈` : `${strongTag}持有 · 守MA20($${ma20.toFixed(2)})`;
          sellSub = `当前 ${pct.toFixed(1)}% ≥ ${raw.top_th}% · 距MA20 ${distStr(ma20)}`;
        } else if (inWarn80) {
          sellCls = "tp-warn";
          sellMain = `超80%${strongTag} · 勿追高`;
          sellSub = `达${raw.top_th}%($${topPrice.toFixed(2)})后守 MA20=$${ma20.toFixed(2)}`;
        } else {
          sellMain = `≥${raw.top_th}% 破MA20止盈（MA20=$${ma20.toFixed(2)}）`;
          sellSub = `T${raw.top_th}≈$${topPrice.toFixed(2)}（距现价 ${distStr(topPrice)}）`;
        }
      }

      let rowLevel = "normal";
      let badgeLabel = "中性观望";
      if (sellTriggered) { rowLevel = "sell"; badgeLabel = "执行止盈"; }
      else if (inTop) { rowLevel = "sell"; badgeLabel = "触顶警报"; }
      else if (inWarn80) { rowLevel = "warn"; badgeLabel = "超80%预警"; }
      else if (buyTriggered) { rowLevel = "buy"; badgeLabel = raw.mode === "LEFT" ? "触发底买" : "触发右买"; }
      else if (buyWatching) { rowLevel = "watch"; badgeLabel = raw.mode === "LEFT" ? "接近低位" : "右侧观察"; }

      return {
        ...raw,
        is_live: isLive,
        live_ts: liveTs,
        live_close: px,
        live_chg_pct: chgPct,
        live_pct: pct,
        live_bias_pct: biasDec * 100.0,
        live_ma250: ma250,
        live_vol_ratio: volRatio,
        mode_badge: modeBadge,
        buy_main: buyMain,
        buy_sub: buySub,
        sell_cls: sellCls,
        sell_main: sellMain,
        sell_sub: sellSub,
        row_level: rowLevel,
        badge_label: badgeLabel,
        buy_priority: buyTriggered ? 0 : (buyWatching ? 1 : 2),
        sell_priority: sellTriggered ? 0 : (inTop ? 1 : (inWarn80 ? 2 : 3)),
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
            const tag = c.is_hidden ? "【隐形撞车！大跌周飙升】" : "【常态强相关】";
            return `• ${c.code} ${c.name}：5年相关 ${c.corr_5y.toFixed(2)} ｜ SPY大跌周 ${c.corr_down.toFixed(2)} ${tag}`;
          }).join("\n");
          const ok = window.confirm(
            `⚠️ 高相关性 / 隐形撞车风险警告\n\n` +
            `「${item.ticker} ${item.name}」与你已选标的触犯 ≥ 0.75 红线：\n${lines}\n\n` +
            `暴跌时易同步杀跌抽干资金。\n确定仍要强行勾选吗？`
          );
          if (!ok) {
            el.checked = false;
            return;
          }
        }
        selectedSet.add(ticker);
        showToast(`已勾选 ${ticker} ${item.name}，高相关/隐形撞车标的已自动置灰`);
      } else {
        selectedSet.delete(ticker);
      }
      saveSelected();
      renderAll();
    }

    function clearSelected() {
      if (selectedSet.size === 0) return;
      if (!window.confirm(`确定清空已勾选的 ${selectedSet.size} 只美股标的吗？`)) return;
      selectedSet.clear();
      saveSelected();
      renderAll();
      showToast("已清空全部勾选");
    }

    // 手动一键拉取美股盘中实时行情（动态 script 标签直连腾讯美股接口，免 CORS、免 Key）
    function refreshIntradayQuotes() {
      const btn = document.getElementById("refreshLiveBtn");
      btn.disabled = true;
      btn.textContent = "⏳ 正在刷新实时盘口...";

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
        btn.textContent = "⚡ 刷新盘中实时数据";
        if (script.parentNode) script.parentNode.removeChild(script);
        if (okCount > 0) {
          const nowStr = new Date().toLocaleTimeString("zh-CN", { hour12: false });
          liveModeText = `盘中实时行情（${okCount}/${tickers.length}只 @ ${nowStr}）`;
          renderAll();
          showToast(`实时刷新成功：${okCount} 只 ETF 分位与动态阈值已重算`);
        } else {
          showToast(errMsg || "实时接口暂无响应，保留最新收盘数据");
        }
      };

      const timer = setTimeout(() => done(0, "实时接口超时，保留最新收盘数据"), 8000);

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
        done(0, "实时行情加载失败，请稍后重试");
      };

      document.head.appendChild(script);
    }

    function renderAll() {
      const evaluated = PAYLOAD.items.map(evaluateItem);
      const isLiveActive = Object.keys(liveQuotesMap).length > 0;

      document.getElementById("metaInfo").innerHTML =
        `基准收盘日：${PAYLOAD.latest_trade_date} ｜ 盘后构建：${PAYLOAD.generated_at}（北京）｜ ` +
        `数据源：<span class="live-pill ${isLiveActive ? 'pill-live' : 'pill-close'}">${liveModeText}</span>`;

      const cnt = { ALL: evaluated.length, SELECTED: selectedSet.size, buy: 0, watch: 0, warn: 0, sell: 0, SPECIAL: 0 };
      evaluated.forEach(x => {
        if (cnt[x.row_level] !== undefined) cnt[x.row_level]++;
        if (x.mode !== "LEFT") cnt.SPECIAL++;
      });

      const cards = [
        { k: "ALL", label: "全部监控行业", val: cnt.ALL, cls: "" },
        { k: "SELECTED", label: "已勾选(撞车查重)", val: cnt.SELECTED, cls: "c-blue" },
        { k: "buy", label: "触发买点(左/右)", val: cnt.buy, cls: "c-green" },
        { k: "watch", label: "低位/右侧观察", val: cnt.watch, cls: "c-yellow" },
        { k: "warn", label: "超80%预警", val: cnt.warn, cls: "c-lightred" },
        { k: "sell", label: "触顶 / 执行止盈", val: cnt.sell, cls: "c-darkred" },
        { k: "SPECIAL", label: "特殊右侧/双轨", val: cnt.SPECIAL, cls: "c-purple" },
      ];

      const box = document.getElementById("summaryCards");
      box.innerHTML = cards.map(c => `
        <div class="stat-card ${currentFilter === c.k ? 'active' : ''}" data-filter="${c.k}">
          <div class="stat-label">${c.label}</div>
          <div class="stat-val ${c.cls}">${c.val}</div>
        </div>
      `).join("");
      box.querySelectorAll(".stat-card").forEach(el => {
        el.onclick = () => {
          currentFilter = el.dataset.filter;
          renderAll();
        };
      });

      const q = document.getElementById("searchInput").value.trim().toLowerCase();
      const sec = sectorSel.value;
      const mFilter = document.getElementById("modeSelect").value;

      let rows = evaluated.filter(x => {
        if (currentFilter === "SELECTED") { if (!selectedSet.has(x.ticker)) return false; }
        else if (currentFilter === "SPECIAL") { if (x.mode === "LEFT") return false; }
        else if (currentFilter !== "ALL" && x.row_level !== currentFilter) return false;

        if (sec !== "ALL" && x.sector !== sec) return false;
        if (mFilter === "LEFT" && x.mode !== "LEFT") return false;
        if (mFilter === "SPECIAL" && x.mode === "LEFT") return false;

        if (q) {
          const hay = `${x.ticker} ${x.name} ${x.sector} ${x.mode} ${x.note} ${x.buy_main} ${x.sell_main}`.toLowerCase();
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
        const biasStr = `${x.live_bias_pct >= 0 ? '+' : ''}${x.live_bias_pct.toFixed(1)}%`;

        let corrHtml = "";
        if (conflicts.length > 0) {
          const topC = conflicts[0];
          const more = conflicts.length > 1 ? ` 等${conflicts.length}只` : "";
          if (isSel) {
            corrHtml = `<div><span class="corr-overlap-tag">⚠️ 与已选「${topC.code}」重叠(5Y:${topC.corr_5y.toFixed(2)} / 跌周:${topC.corr_down.toFixed(2)})${more}</span></div>`;
          } else if (topC.is_hidden) {
            corrHtml = `<div><span class="corr-hidden-tag">隐形撞车置灰：${topC.code} ${topC.name}(大跌周${topC.corr_down.toFixed(2)}, 平时${topC.corr_5y.toFixed(2)})${more}</span></div>`;
          } else {
            corrHtml = `<div><span class="corr-warn-tag">强相关置灰：${topC.code} ${topC.name}(5Y:${topC.corr_5y.toFixed(2)} / 跌周:${topC.corr_down.toFixed(2)})${more}</span></div>`;
          }
        }

        return `
          <tr class="${trCls.join(' ')}">
            <td class="chk-cell">
              <input type="checkbox" class="us-chk" ${isSel ? "checked" : ""}
                     onchange="toggleSelect('${x.ticker}', this)"
                     title="${isDim ? '与已选标的强相关或大跌周隐形撞车，点击将弹出风险警告' : '勾选后自动置灰高相关及隐形撞车标的'}" />
            </td>
            <td>
              <span class="mono copyable" onclick="navigator.clipboard.writeText('${x.ticker}'); showToast('已复制 ${x.ticker}')">${x.ticker}</span>
              <div class="sub-meta">${x.level} · ${x.years}年</div>
            </td>
            <td>
              <div class="idx-name">${x.name}</div>
              <div class="sub-meta">${x.sector}${x.spy_corr !== null ? ` · SPY相关 ${x.spy_corr.toFixed(2)}` : ''}${x.note ? ` · ${x.note}` : ''}</div>
              ${corrHtml}
            </td>
            <td>
              <div class="mono">$${x.live_close.toFixed(2)} <span class="${chgCls}">${chgStr}</span></div>
              <div class="sub-meta">${x.is_live ? `⚡实时 ${x.live_ts.slice(11,16)}` : `收盘 ${x.trade_date}`} · 偏离 ${biasStr}</div>
            </td>
            <td>
              <span class="pct-val">${x.live_pct.toFixed(1)}%</span>
              <span class="badge b-${x.row_level}">${x.badge_label}</span>
              <div class="sub-meta">MA250=$${x.live_ma250.toFixed(2)} · 量比 ${x.live_vol_ratio.toFixed(2)}</div>
            </td>
            <td>
              <div class="cond-main">${x.mode_badge}${x.buy_main}</div>
              <div class="sub-meta">${x.buy_sub}</div>
            </td>
            <td>
              <div class="${x.sell_cls}">${x.sell_main}</div>
              <div class="sub-meta">${x.sell_sub}</div>
            </td>
          </tr>
        `;
      }).join("");
    }

    document.querySelectorAll("thead th").forEach(th => {
      th.onclick = () => {
        const k = th.dataset.key;
        if (sortKey === k) sortAsc = !sortAsc;
        else { sortKey = k; sortAsc = (k === "live_pct" || k === "buy_priority" || k === "sell_priority" || k === "_selected"); }
        renderAll();
      };
    });
    document.getElementById("searchInput").oninput = renderAll;
    sectorSel.onchange = renderAll;
    document.getElementById("modeSelect").onchange = renderAll;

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

    print("正在拉取 SPY 基准日线（用于计算 SPY 大跌周隐形撞车相关性）...")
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
        print(f"[OK] {ticker:5s} {name:10s} | {snap['trade_date']} | ${snap['close']:6.2f} | pct={snap['pct']:5.1f}% | {mode}")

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

    print(f"\n美股36行业动态看板生成完成：共 {len(items)} 只 -> {DOCS_DIR}/us_index.html")


if __name__ == "__main__":
    main()
