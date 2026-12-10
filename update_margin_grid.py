import os
import json
import time
import random
from datetime import datetime, timedelta, timezone
import requests
import numpy as np
import pandas as pd
import akshare as ak
from margin_config import MARGIN_GRID_CONFIG

HISTORY_DIR = "data/history"
DOCS_DIR = "docs"
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

EM_BASE_URL = (os.environ.get("EM_BASE_URL") or "https://push2his.eastmoney.com").rstrip("/")
BJT = timezone(timedelta(hours=8))

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
})


def clean_series(df, max_gap_days=30):
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "close"])
    df = df[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna().query("close > 0").drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if len(df) >= 2:
        gaps = df["date"].diff().dt.days
        big_gaps = gaps[gaps > max_gap_days]
        if not big_gaps.empty:
            df = df.iloc[big_gaps.index[-1]:].reset_index(drop=True)
    return df


def fetch_tencent_close(mkt_code, start_year, end_year):
    rows = []
    for y in range(start_year, end_year + 1, 2):
        beg, end = f"{y}-01-01", f"{min(y + 1, end_year)}-12-31"
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={mkt_code},day,{beg},{end},640,qfq"
        try:
            r = SESSION.get(url, timeout=10)
            node = r.json().get("data", {}).get(mkt_code, {})
            for item in (node.get("qfqday") or node.get("day") or []):
                if len(item) >= 3:
                    rows.append((item[0], item[2]))
        except Exception:
            continue
        time.sleep(0.12)
    return clean_series(pd.DataFrame(rows, columns=["date", "close"]))


def fetch_csindex(code, start_date, end_date):
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    try:
        r = SESSION.get(
            url,
            params={"indexCode": code, "startDate": start_date, "endDate": end_date},
            headers={"Referer": "https://www.csindex.com.cn/"},
            timeout=12,
        )
        data = r.json().get("data") or []
        if data:
            rows = [(x["tradeDate"], x["close"]) for x in data if x.get("close") is not None]
            return clean_series(pd.DataFrame(rows, columns=["date", "close"]))
    except Exception:
        pass
    return pd.DataFrame(columns=["date", "close"])


def fetch_cni(code, start_date, end_date):
    try:
        df = ak.index_hist_cni(symbol=code, start_date=start_date, end_date=end_date)
        if df is not None and not df.empty:
            return clean_series(df.rename(columns={"日期": "date", "收盘价": "close"}))
    except Exception:
        pass
    return pd.DataFrame(columns=["date", "close"])


def fetch_eastmoney(code, market_id, start_date, fqt="0", retries=2):
    url = f"{EM_BASE_URL}/api/qt/stock/kline/get"
    params = {
        "secid": f"{market_id}.{code}",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56",
        "klt": "101", "fqt": fqt, "beg": start_date, "end": "20500101", "lmt": "10000",
    }
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=10)
            klines = (r.json().get("data") or {}).get("klines") or []
            if klines:
                rows = [(line.split(",")[0], line.split(",")[2]) for line in klines]
                return clean_series(pd.DataFrame(rows, columns=["date", "close"]))
        except Exception:
            time.sleep(1.0 + attempt)
    return pd.DataFrame(columns=["date", "close"])


def update_index_history(code, kind):
    csv_path = os.path.join(HISTORY_DIR, f"{code}.csv")
    old_df = clean_series(pd.read_csv(csv_path)) if os.path.exists(csv_path) else pd.DataFrame(columns=["date", "close"])

    now_bjt = datetime.now(BJT)
    end_str = now_bjt.strftime("%Y%m%d")
    has_long = len(old_df) >= 1000
    inc_start = (now_bjt - timedelta(days=90)).strftime("%Y%m%d")
    full_start = "20080101"

    new_frames = []
    if kind == "CNI":
        start_d = inc_start if has_long else full_start
        df_cni = fetch_cni(code, start_d, end_str)
        new_frames.append(df_cni if not df_cni.empty else fetch_eastmoney(code, "0", start_d))
    elif kind in ("SH_CSI", "SZ_CSI"):
        prefix = "sh" if kind == "SH_CSI" else "sz"
        mkt_id = "1" if kind == "SH_CSI" else "0"
        sy = now_bjt.year - 1 if has_long else 2008
        df_tx = fetch_tencent_close(f"{prefix}{code}", sy, now_bjt.year)
        new_frames.append(df_tx if not df_tx.empty else fetch_eastmoney(code, mkt_id, inc_start if has_long else full_start))
    elif kind == "PURE_CSI":
        start_d = inc_start if has_long else full_start
        df_csi = fetch_csindex(code, start_d, end_str)
        if not df_csi.empty:
            new_frames.append(df_csi)
        if df_csi.empty or df_csi["date"].max().strftime("%Y-%m-%d") < now_bjt.strftime("%Y-%m-%d"):
            df_em = fetch_eastmoney(code, "2", start_d)
            if not df_em.empty:
                new_frames.append(df_em)
        if not has_long:
            time.sleep(random.uniform(0.2, 0.5))

    frames = [f for f in ([old_df] + new_frames) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "close"])

    merged = pd.concat(frames, ignore_index=True).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    merged = clean_series(merged)
    out = merged.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(csv_path, index=False)
    return merged


def update_etf_history(etf_code, prefix):
    csv_path = os.path.join(HISTORY_DIR, f"ETF_{etf_code}.csv")
    old_df = clean_series(pd.read_csv(csv_path)) if os.path.exists(csv_path) else pd.DataFrame(columns=["date", "close"])

    now_bjt = datetime.now(BJT)
    has_long = len(old_df) >= 800
    sy = now_bjt.year - 1 if has_long else 2016

    df_tx = fetch_tencent_close(f"{prefix}{etf_code}", sy, now_bjt.year)
    new_frames = []
    if not df_tx.empty:
        new_frames.append(df_tx)
    else:
        mkt_id = "1" if prefix == "sh" else "0"
        start_d = (now_bjt - timedelta(days=120)).strftime("%Y%m%d") if has_long else "20160101"
        df_em = fetch_eastmoney(etf_code, mkt_id, start_d, fqt="1")
        if not df_em.empty:
            new_frames.append(df_em)

    frames = [f for f in ([old_df] + new_frames) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "close"])

    merged = pd.concat(frames, ignore_index=True).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    merged = clean_series(merged)
    out = merged.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(csv_path, index=False)
    return merged


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>网格实操指引 · 4.5%融资网格 & ATR底仓网格</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --blue: #2563eb;
      --green-bg: #dcfce7;
      --green-bd: #22c55e;
      --green-tx: #14532d;
      --red-bg: #fee2e2;
      --red-bd: #ef4444;
      --red-tx: #7f1d1d;
      --amber-bg: #fef9c3;
      --amber-bd: #eab308;
      --amber-tx: #713f12;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 18px 16px 56px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .container { max-width: 1140px; margin: 0 auto; }
    .topbar {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 16px;
    }
    .nav-tabs { display: flex; gap: 8px; }
    .nav-link {
      text-decoration: none; font-size: 13px; font-weight: 600;
      padding: 7px 14px; border-radius: 8px; border: 1px solid var(--border);
      background: #fff; color: #334155;
    }
    .nav-link:hover { background: #f1f5f9; }
    .nav-link.active { background: #0f172a; color: #fff; border-color: #0f172a; }
    .meta { font-size: 12px; color: var(--muted); }

    /* 分组标的切换栏 */
    .switcher-panel {
      background: #fff; border: 1px solid var(--border); border-radius: 12px;
      padding: 12px 14px; margin-bottom: 16px; display: flex; flex-direction: column; gap: 10px;
    }
    .switcher-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .group-label {
      font-size: 12px; font-weight: 700; color: #475569; min-width: 118px;
      padding: 4px 8px; background: #f1f5f9; border-radius: 6px; text-align: center;
    }
    .etf-pill {
      display: inline-flex; align-items: center; gap: 7px;
      padding: 7px 12px; border-radius: 9px; border: 1px solid var(--border);
      background: #fff; cursor: pointer; font-size: 13px; font-weight: 600;
      transition: all .15s;
    }
    .etf-pill:hover { border-color: #94a3b8; }
    .etf-pill.active-margin { border-color: #0f766e; background: #f0fdfa; color: #115e59; box-shadow: 0 2px 6px rgba(15,118,110,0.14); }
    .etf-pill.active-atr { border-color: var(--blue); background: #eff6ff; color: #1d4ed8; box-shadow: 0 2px 6px rgba(37,99,235,0.14); }
    .status-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
    .dot-go { background: #16a34a; }
    .dot-warn { background: #eab308; }
    .dot-stop { background: #dc2626; }
    .empty-hint { font-size: 13px; color: var(--muted); }
    .empty-hint a { color: var(--blue); font-weight: 600; text-decoration: none; }

    /* 红绿灯总指令横幅 */
    .signal-banner {
      border-radius: 14px; padding: 18px 20px; margin-bottom: 16px;
      border: 2px solid transparent; display: flex; flex-wrap: wrap;
      justify-content: space-between; align-items: center; gap: 16px;
    }
    .signal-go { background: var(--green-bg); border-color: var(--green-bd); color: var(--green-tx); }
    .signal-warn { background: var(--amber-bg); border-color: var(--amber-bd); color: var(--amber-tx); }
    .signal-stop { background: var(--red-bg); border-color: var(--red-bd); color: var(--red-tx); }
    .signal-title { font-size: 19px; font-weight: 800; margin-bottom: 4px; }
    .signal-desc { font-size: 14px; opacity: 0.92; }
    .signal-kpis { display: flex; flex-wrap: wrap; gap: 18px; }
    .kpi { text-align: right; }
    .kpi-lbl { font-size: 12px; opacity: 0.8; }
    .kpi-val { font-size: 20px; font-weight: 800; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

    .overlap-alert {
      background: #fef2f2; border: 1px solid #f87171; color: #991b1b;
      border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; font-weight: 600;
    }

    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 18px 20px; margin-bottom: 16px;
      box-shadow: 0 1px 3px rgba(15,23,42,0.04);
    }
    .card-hd {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; margin-bottom: 14px; padding-bottom: 10px; border-bottom: 1px solid #f1f5f9;
    }
    .card-title { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
    .step-badge {
      background: #0f172a; color: #fff; font-size: 12px; font-weight: 700;
      padding: 2px 8px; border-radius: 6px;
    }
    .mode-badge-atr { background: #1d4ed8; color: #fff; font-size: 12px; font-weight: 700; padding: 2px 8px; border-radius: 6px; }
    .mode-badge-margin { background: #0f766e; color: #fff; font-size: 12px; font-weight: 700; padding: 2px 8px; border-radius: 6px; }

    .form-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px; align-items: end;
    }
    .field label { display: block; font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 5px; }
    .field input, .field select {
      width: 100%; padding: 9px 11px; border: 1px solid #cbd5e1; border-radius: 8px;
      font-size: 14px; font-weight: 600; color: var(--text); background: #fff;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .field input:focus, .field select:focus { outline: none; border-color: var(--blue); }
    .btn-sm {
      padding: 6px 10px; font-size: 12px; font-weight: 600; border-radius: 7px;
      border: 1px solid #cbd5e1; background: #f8fafc; color: #334155; cursor: pointer;
    }
    .btn-sm:hover { background: #e2e8f0; }
    .btn-danger {
      padding: 6px 10px; font-size: 12px; font-weight: 600; border-radius: 7px;
      border: 1px solid #fca5a5; background: #fff1f2; color: #be123c; cursor: pointer;
    }
    .btn-danger:hover { background: #ffe4e6; }

    .action-split {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 14px;
    }
    .action-box { border-radius: 12px; padding: 16px; border: 1px solid var(--border); }
    .box-buy { background: #f0fdf4; border-color: #86efac; }
    .box-sell { background: #fff1f2; border-color: #fda4af; }
    .box-disabled { background: #f8fafc; border-color: #cbd5e1; opacity: 0.72; }
    .box-tag {
      display: inline-block; font-size: 12px; font-weight: 700; padding: 2px 8px;
      border-radius: 999px; margin-bottom: 10px;
    }
    .tag-buy { background: #15803d; color: #fff; }
    .tag-sell { background: #be123c; color: #fff; }
    .tag-stop { background: #64748b; color: #fff; }

    .kv-row {
      display: flex; justify-content: space-between; align-items: baseline;
      padding: 6px 0; border-bottom: 1px dashed rgba(15,23,42,0.1); font-size: 14px; gap: 10px;
    }
    .kv-row:last-child { border-bottom: none; }
    .kv-val { font-weight: 800; font-size: 15px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; text-align: right; }

    .copy-chip {
      cursor: pointer; padding: 2px 8px; border-radius: 6px;
      background: rgba(15,23,42,0.08); transition: background .15s;
    }
    .copy-chip:hover { background: rgba(37,99,235,0.18); }

    .broker-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 10px;
    }
    .broker-item {
      background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 12px;
    }
    .broker-k { font-size: 12px; color: var(--muted); }
    .broker-v { font-size: 15px; font-weight: 800; margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .broker-hint { font-size: 11px; color: #475569; margin-top: 2px; }

    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th {
      background: #f1f5f9; color: #334155; font-weight: 600; text-align: left;
      padding: 10px 10px; border-bottom: 1px solid var(--border); white-space: nowrap;
    }
    td { padding: 10px 10px; border-bottom: 1px solid #f1f5f9; white-space: nowrap; }
    tbody tr:hover { background: #f8fafc; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; }
    .c-buy { color: #15803d; }
    .c-sell { color: #be123c; }

    .callout {
      margin-top: 12px; padding: 10px 14px; border-radius: 9px;
      background: #fffbeb; border: 1px solid #fde68a; font-size: 13px; color: #78350f;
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
    <div class="topbar">
      <div class="nav-tabs">
        <a class="nav-link" href="./index.html">← 40核心行业分位看板</a>
        <a class="nav-link active" href="./margin_grid.html">网格实操指引（融资 + ATR）</a>
      </div>
      <div class="meta" id="globalMeta"></div>
    </div>

    <div class="switcher-panel" id="switcherPanel"></div>
    <div id="appRoot"></div>
  </div>
  <div class="toast" id="toast">已复制</div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const ATR_STORAGE_KEY = "selected_atr_grids_v1";

    let atrItems = [];
    let activeType = "margin"; // "margin" | "atr"
    let activeCode = PAYLOAD.items.length ? PAYLOAD.items[0].etf_code : "";

    document.getElementById("globalMeta").textContent =
      `最新交易日：${PAYLOAD.latest_trade_date} ｜ 更新时间：${PAYLOAD.generated_at}（北京时间）`;

    function showToast(msg) {
      const t = document.getElementById("toast");
      t.textContent = msg;
      t.classList.add("show");
      setTimeout(() => t.classList.remove("show"), 1400);
    }

    function copyText(txt, label) {
      navigator.clipboard.writeText(String(txt));
      showToast(`已复制 ${label || txt}`);
    }

    function roundTick(px) { return Math.round(px * 1000) / 1000; }

    function floor100(amount, price) {
      if (!price || price <= 0) return 100;
      return Math.max(100, Math.floor(amount / price / 100) * 100);
    }

    function getSelectedAtrCodes() {
      try {
        const arr = JSON.parse(localStorage.getItem(ATR_STORAGE_KEY) || "[]");
        return Array.isArray(arr) ? arr : [];
      } catch {
        return [];
      }
    }

    async function loadAtrItemsFromBoard() {
      const codes = getSelectedAtrCodes();
      if (!codes.length) {
        atrItems = [];
        return;
      }
      try {
        const resp = await fetch(`./data.json?t=${Date.now()}`);
        if (!resp.ok) return;
        const boardData = await resp.json();
        const codeSet = new Set(codes);
        atrItems = (boardData.items || []).filter(x => codeSet.has(x.index_code));
      } catch (e) {
        console.warn("读取 data.json 失败:", e);
        atrItems = [];
      }
    }

    function selectTarget(type, code) {
      activeType = type;
      activeCode = code;
      renderSwitcher();
      renderMain();
    }

    function removeAtrTarget(indexCode, name) {
      if (!window.confirm(`确定将「${name}」从 ATR 网格实操页移除吗？（第一页勾选也会同步取消）`)) return;
      const codes = getSelectedAtrCodes().filter(c => c !== indexCode);
      localStorage.setItem(ATR_STORAGE_KEY, JSON.stringify(codes));
      atrItems = atrItems.filter(x => x.index_code !== indexCode);
      if (atrItems.length > 0) {
        activeType = "atr";
        activeCode = atrItems[0].index_code;
      } else if (PAYLOAD.items.length > 0) {
        activeType = "margin";
        activeCode = PAYLOAD.items[0].etf_code;
      }
      renderSwitcher();
      renderMain();
      showToast(`已移除「${name}」`);
    }

    // ==================== 4.5% 融资网格状态存取 ====================
    function loadMarginState(item) {
      const key = `margin_grid_state_v1_${item.etf_code}`;
      try {
        const saved = JSON.parse(localStorage.getItem(key) || "{}");
        return {
          credit: Number(saved.credit) || item.default_credit,
          step: Number(saved.step) || item.default_step_pct,
          anchor: Number(saved.anchor) || item.etf_close,
          pullback: saved.pullback !== undefined ? Number(saved.pullback) : 0.1,
          fillPrice: Number(saved.fillPrice) || item.etf_close,
        };
      } catch {
        return {
          credit: item.default_credit,
          step: item.default_step_pct,
          anchor: item.etf_close,
          pullback: 0.1,
          fillPrice: item.etf_close,
        };
      }
    }

    function updateMarginField(field, val) {
      const item = PAYLOAD.items.find(x => x.etf_code === activeCode);
      const st = loadMarginState(item);
      st[field] = Number(val);
      if (field === "anchor") st.fillPrice = Number(val);
      localStorage.setItem(`margin_grid_state_v1_${item.etf_code}`, JSON.stringify(st));
      renderMain();
    }

    function resetMarginAnchor() {
      const item = PAYLOAD.items.find(x => x.etf_code === activeCode);
      const st = loadMarginState(item);
      st.anchor = item.etf_close;
      st.fillPrice = item.etf_close;
      localStorage.setItem(`margin_grid_state_v1_${item.etf_code}`, JSON.stringify(st));
      renderMain();
      showToast(`已同步最新收盘价 ${item.etf_close.toFixed(3)}`);
    }

    // ==================== ATR 底仓网格状态存取 ====================
    function loadAtrState(item) {
      const key = `atr_grid_state_v1_${item.index_code}`;
      const defaultPx = item.etf_close || 1.000;
      try {
        const saved = JSON.parse(localStorage.getItem(key) || "{}");
        return {
          budget: Number(saved.budget) || 50000,
          baseRatio: saved.baseRatio !== undefined ? Number(saved.baseRatio) : 40,
          step: Number(saved.step) || item.grid_step,
          tranches: Number(saved.tranches) || item.grid_tranches,
          anchor: Number(saved.anchor) || defaultPx,
          pullback: saved.pullback !== undefined ? Number(saved.pullback) : 0.5,
          fillPrice: Number(saved.fillPrice) || defaultPx,
        };
      } catch {
        return {
          budget: 50000,
          baseRatio: 40,
          step: item.grid_step,
          tranches: item.grid_tranches,
          anchor: defaultPx,
          pullback: 0.5,
          fillPrice: defaultPx,
        };
      }
    }

    function updateAtrField(field, val) {
      const item = atrItems.find(x => x.index_code === activeCode);
      if (!item) return;
      const st = loadAtrState(item);
      st[field] = Number(val);
      if (field === "anchor") st.fillPrice = Number(val);
      localStorage.setItem(`atr_grid_state_v1_${item.index_code}`, JSON.stringify(st));
      renderMain();
    }

    function resetAtrDefaults() {
      const item = atrItems.find(x => x.index_code === activeCode);
      if (!item) return;
      const st = loadAtrState(item);
      st.step = item.grid_step;
      st.tranches = item.grid_tranches;
      if (item.etf_close) {
        st.anchor = item.etf_close;
        st.fillPrice = item.etf_close;
      }
      localStorage.setItem(`atr_grid_state_v1_${item.index_code}`, JSON.stringify(st));
      renderMain();
      showToast("已恢复今日最新 ATR 参数与最新价");
    }

    // ==================== 渲染顶部双分组切换栏 ====================
    function renderSwitcher() {
      const panel = document.getElementById("switcherPanel");

      const marginPills = PAYLOAD.items.map(it => {
        const isAct = (activeType === "margin" && activeCode === it.etf_code);
        return `
          <div class="etf-pill ${isAct ? 'active-margin' : ''}" onclick="selectTarget('margin', '${it.etf_code}')">
            <span class="status-dot ${it.is_fused ? 'dot-stop' : 'dot-go'}"></span>
            <span>${it.etf_name}</span>
            <span class="mono" style="font-size:12px;opacity:.75">${it.etf_code}</span>
            <span style="font-size:11px;padding:1px 6px;border-radius:5px;background:${it.is_fused ? '#fee2e2;color:#991b1b' : '#dcfce7;color:#166534'}">
              ${it.is_fused ? '熔断' : '可买'}
            </span>
          </div>
        `;
      }).join("");

      const atrPills = atrItems.length
        ? atrItems.map(it => {
            const isAct = (activeType === "atr" && activeCode === it.index_code);
            const dotCls = it.pct >= 80 ? "dot-stop" : (it.pct < 10 || it.pct <= it.bottom_th ? "dot-go" : "dot-warn");
            return `
              <div class="etf-pill ${isAct ? 'active-atr' : ''}" onclick="selectTarget('atr', '${it.index_code}')">
                <span class="status-dot ${dotCls}"></span>
                <span>${it.index_name}</span>
                <span class="mono" style="font-size:12px;opacity:.75">${it.fund_code}</span>
                <span style="font-size:11px;padding:1px 6px;border-radius:5px;background:#e0e7ff;color:#3730a3">
                  步长${it.grid_step.toFixed(1)}%
                </span>
              </div>
            `;
          }).join("")
        : `<span class="empty-hint">暂未在第一页勾选任何指数 — <a href="./index.html">前往 40 行业看板勾选加入 →</a></span>`;

      panel.innerHTML = `
        <div class="switcher-row">
          <div class="group-label">4.5% 融资网格</div>
          ${marginPills || '<span class="empty-hint">暂无融资标的</span>'}
        </div>
        <div class="switcher-row">
          <div class="group-label">ATR 底仓网格</div>
          ${atrPills}
        </div>
      `;
    }

    // ==================== 渲染主内容 ====================
    function renderMain() {
      if (activeType === "atr") {
        const atrItem = atrItems.find(x => x.index_code === activeCode);
        if (atrItem) {
          renderAtrGuide(atrItem);
          return;
        }
      }
      const mItem = PAYLOAD.items.find(x => x.etf_code === activeCode) || PAYLOAD.items[0];
      if (mItem) {
        activeType = "margin";
        activeCode = mItem.etf_code;
        renderMarginGuide(mItem);
      } else {
        document.getElementById("appRoot").innerHTML = `
          <div class="card">当前暂无可用标的，请先前往第一页勾选 ATR 网格标的或检查数据更新日志。</div>
        `;
      }
    }

    // ==================== 模板 A：4.5% 融资增量网格 ====================
    function renderMarginGuide(item) {
      const st = loadMarginState(item);
      const stepDec = st.step / 100.0;
      const grids = Math.max(3, Math.min(15, Math.round(item.down_buffer_pct / st.step)));
      const unitCredit = st.credit / grids;
      const lowerPx = roundTick(st.anchor * Math.pow(1 - stepDec, grids));
      const upperPx = roundTick(st.anchor * (1 + stepDec * 2));

      const buyPx = roundTick(st.fillPrice);
      const buyShares = floor100(unitCredit, buyPx);
      const buyAmt = buyShares * buyPx;
      const sellPx = roundTick(buyPx * (1 + stepDec));
      const sellAmt = buyShares * sellPx;
      const estFee = (buyAmt + sellAmt) * item.fee_rate;
      const netProfit = sellAmt - buyAmt - estFee;
      const dailyInterest = buyAmt * (item.margin_apr / 100.0 / 360.0);
      const coverDays = dailyInterest > 0 ? Math.floor(netProfit / dailyInterest) : 999;

      const autoLotShares = floor100(unitCredit, st.anchor);
      const maxHoldShares = autoLotShares * grids;

      let gridRowsHtml = "";
      let cumAmt = 0;
      for (let g = 1; g <= grids; g++) {
        const curBuy = roundTick(st.anchor * Math.pow(1 - stepDec, g));
        const gSell = roundTick(curBuy * (1 + stepDec));
        const gShares = floor100(unitCredit, curBuy);
        const gAmt = gShares * curBuy;
        cumAmt += gAmt;
        const gNet = gShares * (gSell - curBuy) - (gShares * (gSell + curBuy) * item.fee_rate);
        const gDayInt = gAmt * (item.margin_apr / 100.0 / 360.0);
        const gDays = gDayInt > 0 ? Math.floor(gNet / gDayInt) : 999;
        gridRowsHtml += `
          <tr>
            <td class="mono">第 ${g} 格</td>
            <td class="mono c-buy"><span class="copy-chip" onclick="copyText('${curBuy.toFixed(3)}', '第${g}格买价')">${curBuy.toFixed(3)}</span></td>
            <td class="mono">${gShares.toLocaleString()} 股</td>
            <td class="mono">¥${Math.round(gAmt).toLocaleString()}</td>
            <td class="mono c-sell"><span class="copy-chip" onclick="copyText('${gSell.toFixed(3)}', '第${g}格卖价')">${gSell.toFixed(3)}</span></td>
            <td class="mono">+¥${gNet.toFixed(1)}</td>
            <td style="color:#475569">可抗 ${gDays} 天息</td>
            <td style="color:#64748b">¥${Math.round(cumAmt).toLocaleString()}</td>
          </tr>
        `;
      }

      document.getElementById("appRoot").innerHTML = `
        <div class="signal-banner ${item.is_fused ? 'signal-stop' : 'signal-go'}">
          <div>
            <div class="signal-title">
              ${item.is_fused
                ? `🔴 [4.5%融资] 今日严禁新开融资买单（已触发 ${item.fuse_pct}% 高位熔断）`
                : `🟢 [4.5%融资] 今日允许运行融资网格（处于安全分位，可直接挂单）`}
            </div>
            <div class="signal-desc">
              分位基准 ${item.bias_source}（样本 ${item.bias_years} 年）当前分位 ${item.bias_pct.toFixed(1)}%，熔断线 &gt;${item.fuse_pct}%。
              ${item.is_fused ? '条件单请切换「仅卖不买」，已有融资单照常卖券还款。' : `距熔断还有 ${(item.fuse_pct - item.bias_pct).toFixed(1)}% 安全空间。`}
            </div>
          </div>
          <div class="signal-kpis">
            <div class="kpi"><div class="kpi-lbl">${item.etf_name} 最新价</div><div class="kpi-val">${item.etf_close.toFixed(3)}</div></div>
            <div class="kpi"><div class="kpi-lbl">偏离分位</div><div class="kpi-val">${item.bias_pct.toFixed(1)}%</div></div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="mode-badge-margin">4.5%融资模式</span><span class="step-badge">第 1 步</span>确认融资预算与步长</div>
            <button class="btn-sm" onclick="resetMarginAnchor()">同步最新收盘价 (${item.etf_close.toFixed(3)})</button>
          </div>
          <div class="form-grid">
            <div class="field">
              <label>融资总授信预算（元）</label>
              <input type="number" step="5000" min="5000" value="${st.credit}" onchange="updateMarginField('credit', this.value)" />
            </div>
            <div class="field">
              <label>网格步长</label>
              <select onchange="updateMarginField('step', this.value)">
                <option value="1.5" ${st.step === 1.5 ? 'selected' : ''}>1.5% 高频小差价（约 11 格）</option>
                <option value="2.0" ${st.step === 2.0 ? 'selected' : ''}>2.0% 黄金均衡（8 格 · 推荐）</option>
                <option value="2.5" ${st.step === 2.5 ? 'selected' : ''}>2.5% 稳健增厚（6 格）</option>
                <option value="3.5" ${st.step === 3.5 ? 'selected' : ''}>3.5% 低频波段（5 格）</option>
              </select>
            </div>
            <div class="field">
              <label>网格基准价（元）</label>
              <input type="number" step="0.001" value="${st.anchor.toFixed(3)}" onchange="updateMarginField('anchor', this.value)" />
            </div>
            <div class="field">
              <label>拐点回落/反弹（%）</label>
              <select onchange="updateMarginField('pullback', this.value)">
                <option value="0" ${st.pullback === 0 ? 'selected' : ''}>0%（触价即成）</option>
                <option value="0.1" ${st.pullback === 0.1 ? 'selected' : ''}>0.1%（推荐）</option>
                <option value="0.2" ${st.pullback === 0.2 ? 'selected' : ''}>0.2%</option>
              </select>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">第 2 步</span>今日「买 1 格 + 挂卖券还款」傻瓜指令</div>
            <div style="display:flex;align-items:center;gap:8px;font-size:13px">
              <span style="color:#475569">按实际成交价重算卖出价：</span>
              <input type="number" step="0.001" value="${buyPx.toFixed(3)}"
                     style="width:94px;padding:5px 8px;border:1px solid #cbd5e1;border-radius:6px;font-family:monospace;font-weight:700"
                     onchange="updateMarginField('fillPrice', this.value)" />
            </div>
          </div>
          <div class="action-split">
            <div class="action-box ${item.is_fused ? 'box-disabled' : 'box-buy'}">
              <span class="box-tag ${item.is_fused ? 'tag-stop' : 'tag-buy'}">${item.is_fused ? '熔断暂停买入' : '动作 A · 融资买入'}</span>
              <div class="kv-row"><span>证券代码</span><span class="kv-val copy-chip" onclick="copyText('${item.etf_code}', '代码')">${item.etf_code}</span></div>
              <div class="kv-row"><span>买入参考价</span><span class="kv-val c-buy copy-chip" onclick="copyText('${buyPx.toFixed(3)}', '买价')">${buyPx.toFixed(3)} 元</span></div>
              <div class="kv-row"><span>买入股数</span><span class="kv-val copy-chip" onclick="copyText('${buyShares}', '股数')">${buyShares.toLocaleString()} 股</span></div>
              <div class="kv-row"><span>单笔融资额</span><span class="kv-val">¥${Math.round(buyAmt).toLocaleString()}（1/${grids} 份）</span></div>
            </div>
            <div class="action-box box-sell">
              <span class="box-tag tag-sell">动作 B · 挂「卖券还款」条件单</span>
              <div class="kv-row"><span>目标卖出价 (+${st.step.toFixed(1)}%)</span><span class="kv-val c-sell copy-chip" onclick="copyText('${sellPx.toFixed(3)}', '卖价')">${sellPx.toFixed(3)} 元</span></div>
              <div class="kv-row"><span>卖出股数与拐点</span><span class="kv-val">${buyShares.toLocaleString()} 股${st.pullback > 0 ? `（回落${st.pullback}%卖）` : ''}</span></div>
              <div class="kv-row"><span>预计净利 / 抗息</span><span class="kv-val" style="color:#0f766e">+¥${netProfit.toFixed(1)}（抗 ${coverDays} 天息）</span></div>
              <div class="kv-row"><span>条件单有效期</span><span class="kv-val">选 30 天（免每日重挂）</span></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd"><div class="card-title"><span class="step-badge">第 3 步</span>券商「自动网格条件单」参数照抄卡</div></div>
          <div class="broker-grid">
            <div class="broker-item"><div class="broker-k">基准价</div><div class="broker-v copy-chip" onclick="copyText('${st.anchor.toFixed(3)}')">${st.anchor.toFixed(3)} 元</div><div class="broker-hint">空仓大涨可随现价上移</div></div>
            <div class="broker-item"><div class="broker-k">价格笼子区间</div><div class="broker-v">${lowerPx.toFixed(3)} ~ ${upperPx.toFixed(3)}</div><div class="broker-hint">向下兜底 ${grids} 格</div></div>
            <div class="broker-item"><div class="broker-k">对称步长</div><div class="broker-v">跌 ${st.step.toFixed(1)}% / 涨 ${st.step.toFixed(1)}%</div><div class="broker-hint">${st.pullback > 0 ? `拐点反弹/回落 ${st.pullback}%` : '触价直成'}</div></div>
            <div class="broker-item"><div class="broker-k">每格股数</div><div class="broker-v copy-chip" onclick="copyText('${autoLotShares}')">${autoLotShares.toLocaleString()} 股</div><div class="broker-hint">约 ¥${Math.round(autoLotShares * st.anchor).toLocaleString()}/格</div></div>
            <div class="broker-item"><div class="broker-k">最大持仓上限</div><div class="broker-v">${maxHoldShares.toLocaleString()} 股 (${grids}格)</div><div class="broker-hint">买满自动停买</div></div>
            <div class="broker-item"><div class="broker-k">当前风控模式</div><div class="broker-v">${item.is_fused ? '仅卖不买' : '融资买入+卖券还款'}</div><div class="broker-hint">&gt;${item.fuse_pct}% 自动熔断</div></div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd"><div class="card-title"><span class="step-badge">附表</span>向下 ${grids} 格逐笔挂单价目表</div></div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>档位</th><th>融资买入价</th><th>股数</th><th>单笔金额</th><th>卖券还款价 (+${st.step.toFixed(1)}%)</th><th>单笔净利</th><th>可抗利息</th><th>累计占用</th></tr></thead>
              <tbody>${gridRowsHtml}</tbody>
            </table>
          </div>
        </div>
      `;
    }

    // ==================== 模板 B：ATR 底仓网格（来自第一页勾选） ====================
    function renderAtrGuide(item) {
      const st = loadAtrState(item);
      const stepDec = st.step / 100.0;
      const grids = Math.max(2, Math.min(12, Math.round(st.tranches)));
      const bandPct = (st.step * grids).toFixed(1);

      // 40/60 双账隔离计算
      const baseBudget = st.budget * (st.baseRatio / 100.0);
      const gridTotalBudget = st.budget - baseBudget;
      const unitGridBudget = gridTotalBudget / grids;

      const buyPx = roundTick(st.fillPrice);
      const baseShares = baseBudget > 0 ? floor100(baseBudget, buyPx) : 0;
      const baseAmt = baseShares * buyPx;

      const gridShares = floor100(unitGridBudget, buyPx);
      const gridAmt = gridShares * buyPx;
      const gridSellPx = roundTick(buyPx * (1 + stepDec));
      const gridProfit = gridShares * (gridSellPx - buyPx) - gridShares * (gridSellPx + buyPx) * 0.0001;

      const lowerPx = roundTick(st.anchor * Math.pow(1 - stepDec, grids));
      const upperPx = roundTick(st.anchor * Math.pow(1 + stepDec, grids));
      const autoLotShares = floor100(unitGridBudget, st.anchor);
      const maxGridShares = autoLotShares * grids;

      // 检查是否与其他已勾选的 ATR 标的强相关重叠
      const selectedSet = new Set(atrItems.map(x => x.index_code));
      const overlaps = (item.high_corr || []).filter(p => selectedSet.has(p.code));
      const overlapHtml = overlaps.length > 0
        ? `<div class="overlap-alert">⚠️ 强相关仓位重叠提醒：当前你同时勾选了与「${item.index_name}」强相关的标的：${overlaps.map(o => `${o.name}(${o.corr.toFixed(2)})`).join('、')}。建议将这几只合并计算总预算上限，防止同向杀跌同时打满网格！</div>`
        : "";

      const isHigh = item.pct >= 80.0;
      const isLow = (item.pct <= item.bottom_th || item.pct < 10.0);
      const bannerCls = isHigh ? "signal-stop" : (isLow ? "signal-go" : "signal-warn");
      const bannerTitle = isHigh
        ? `🔴 [ATR网格] 高位禁止新开网格（当前分位 ${item.pct.toFixed(1)}% ≥ 80%）`
        : (isLow
          ? `🟢 [ATR网格] 处于低位黄金区（当前分位 ${item.pct.toFixed(1)}% · 可建底仓并开网）`
          : `🟡 [ATR网格] 中性区间（当前分位 ${item.pct.toFixed(1)}% · 建议轻仓或仅用已有底仓做 T）`);

      const missingPxTip = !item.etf_close
        ? `<div class="callout" style="margin-top:0;margin-bottom:14px;background:#eff6ff;border-color:#93c5fd;color:#1e3a8a;">未自动抓到 <strong>${item.fund_code}</strong> 的场内 ETF 价格（可能为场外联接基金），请在下方「ETF 基准价」输入框手动填入你实际交易的 ETF 现价，所有股数与买卖价将自动重算。</div>`
        : "";

      let gridRowsHtml = "";
      let cumGridAmt = 0;
      for (let g = 1; g <= grids; g++) {
        const curBuy = roundTick(st.anchor * Math.pow(1 - stepDec, g));
        const gSell = roundTick(curBuy * (1 + stepDec));
        const gShares = floor100(unitGridBudget, curBuy);
        const gAmt = gShares * curBuy;
        cumGridAmt += gAmt;
        const gProfit = gShares * (gSell - curBuy) - gShares * (gSell + curBuy) * 0.0001;
        const retainedShares = Math.floor(gProfit / gSell);
        gridRowsHtml += `
          <tr>
            <td class="mono">下跌第 ${g} 格</td>
            <td class="mono c-buy"><span class="copy-chip" onclick="copyText('${curBuy.toFixed(3)}', '第${g}格买价')">${curBuy.toFixed(3)}</span></td>
            <td class="mono">${gShares.toLocaleString()} 股</td>
            <td class="mono">¥${Math.round(gAmt).toLocaleString()}</td>
            <td class="mono c-sell"><span class="copy-chip" onclick="copyText('${gSell.toFixed(3)}', '第${g}格卖价')">${gSell.toFixed(3)}</span></td>
            <td class="mono">+¥${gProfit.toFixed(1)}</td>
            <td style="color:#0f766e">约留 ${retainedShares} 股利润</td>
            <td style="color:#64748b">¥${Math.round(cumGridAmt).toLocaleString()}</td>
          </tr>
        `;
      }

      document.getElementById("appRoot").innerHTML = `
        <div class="signal-banner ${bannerCls}">
          <div>
            <div class="signal-title">${bannerTitle}</div>
            <div class="signal-desc">
              指数 ${item.index_name}(${item.index_code}) · 对应基金 ${item.fund_name}(${item.fund_code})
              ${item.bottom_note ? ` · ⚠️ 历史提示：${item.bottom_note}` : ''}
              ｜ 止盈纪律：<strong>${item.tp_main}</strong>（${item.tp_sub}）
            </div>
          </div>
          <div class="signal-kpis">
            <div class="kpi"><div class="kpi-lbl">ETF 最新参考价</div><div class="kpi-val">${item.etf_close ? item.etf_close.toFixed(3) : '手动输入'}</div></div>
            <div class="kpi"><div class="kpi-lbl">ATR 推荐步长</div><div class="kpi-val">${item.grid_step.toFixed(1)}%</div></div>
            <div class="kpi"><div class="kpi-lbl">兜底份数</div><div class="kpi-val">${item.grid_tranches} 份</div></div>
          </div>
        </div>

        ${overlapHtml}
        ${missingPxTip}

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="mode-badge-atr">ATR底仓网格</span><span class="step-badge">第 1 步</span>设定行业总预算与 40/60 双账比例（自动记忆）</div>
            <div style="display:flex;gap:8px;">
              <button class="btn-sm" onclick="resetAtrDefaults()">恢复今日 ATR 推荐参数</button>
              <button class="btn-danger" onclick="removeAtrTarget('${item.index_code}', '${item.index_name}')">移除此标的</button>
            </div>
          </div>
          <div class="form-grid">
            <div class="field">
              <label>该行业总投入预算（元）</label>
              <input type="number" step="5000" min="5000" value="${st.budget}" onchange="updateAtrField('budget', this.value)" />
            </div>
            <div class="field">
              <label>永久底仓比例（防主升浪卖飞）</label>
              <select onchange="updateAtrField('baseRatio', this.value)">
                <option value="40" ${st.baseRatio === 40 ? 'selected' : ''}>40% 永久底仓 + 60% 网格（推荐）</option>
                <option value="50" ${st.baseRatio === 50 ? 'selected' : ''}>50% 永久底仓 + 50% 网格</option>
                <option value="30" ${st.baseRatio === 30 ? 'selected' : ''}>30% 永久底仓 + 70% 网格</option>
                <option value="0"  ${st.baseRatio === 0  ? 'selected' : ''}>0% 纯网格（不留永久底仓）</option>
              </select>
            </div>
            <div class="field">
              <label>ATR 网格步长（%）</label>
              <input type="number" step="0.5" min="1.5" max="10" value="${st.step.toFixed(1)}" onchange="updateAtrField('step', this.value)" />
            </div>
            <div class="field">
              <label>向下兜底份数（默认兜底 20%）</label>
              <input type="number" step="1" min="2" max="12" value="${grids}" onchange="updateAtrField('tranches', this.value)" />
            </div>
            <div class="field">
              <label>ETF 基准价（元）</label>
              <input type="number" step="0.001" value="${st.anchor.toFixed(3)}" onchange="updateAtrField('anchor', this.value)" />
            </div>
            <div class="field">
              <label>拐点回落/反弹（%）</label>
              <select onchange="updateAtrField('pullback', this.value)">
                <option value="0"   ${st.pullback === 0   ? 'selected' : ''}>0%（触价立即成交）</option>
                <option value="0.3" ${st.pullback === 0.3 ? 'selected' : ''}>0.3%</option>
                <option value="0.5" ${st.pullback === 0.5 ? 'selected' : ''}>0.5%（高波防急拉 · 推荐）</option>
                <option value="0.8" ${st.pullback === 0.8 ? 'selected' : ''}>0.8%</option>
              </select>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">第 2 步</span>今日直接「建仓 + 挂卖出策略单」傻瓜指令</div>
            <div style="display:flex;align-items:center;gap:8px;font-size:13px">
              <span style="color:#475569">按盘中实际成交价重算卖出价：</span>
              <input type="number" step="0.001" value="${buyPx.toFixed(3)}"
                     style="width:94px;padding:5px 8px;border:1px solid #cbd5e1;border-radius:6px;font-family:monospace;font-weight:700"
                     onchange="updateAtrField('fillPrice', this.value)" />
            </div>
          </div>

          <div class="action-split">
            <div class="action-box ${isHigh ? 'box-disabled' : 'box-buy'}">
              <span class="box-tag ${isHigh ? 'tag-stop' : 'tag-buy'}">${isHigh ? '高位禁止新开仓' : '动作 A · 今日首次买入拆分'}</span>
              <div class="kv-row">
                <span>基金代码（点击复制）</span>
                <span class="kv-val copy-chip" onclick="copyText('${item.fund_code}', '代码 ${item.fund_code}')">${item.fund_code}</span>
              </div>
              <div class="kv-row">
                <span>参考买入价</span>
                <span class="kv-val c-buy copy-chip" onclick="copyText('${buyPx.toFixed(3)}', '买价')">${buyPx.toFixed(3)} 元</span>
              </div>
              <div class="kv-row">
                <span>① 永久底仓 (${st.baseRatio}% 锁仓不入网)</span>
                <span class="kv-val copy-chip" onclick="copyText('${baseShares}', '底仓股数')">${baseShares.toLocaleString()} 股 (¥${Math.round(baseAmt).toLocaleString()})</span>
              </div>
              <div class="kv-row">
                <span>② 网格首格买入 (1/${grids} 机动仓)</span>
                <span class="kv-val copy-chip" onclick="copyText('${gridShares}', '单格股数')">${gridShares.toLocaleString()} 股 (¥${Math.round(gridAmt).toLocaleString()})</span>
              </div>
              <div class="kv-row">
                <span>剩余机动预留现金（向下接货）</span>
                <span class="kv-val" style="color:#475569">¥${Math.round(Math.max(0, gridTotalBudget - gridAmt)).toLocaleString()}（余 ${grids - 1} 格）</span>
              </div>
            </div>

            <div class="action-box box-sell">
              <span class="box-tag tag-sell">动作 B · 成交后立刻挂「网格止盈」与底仓纪律</span>
              <div class="kv-row">
                <span>网格首格卖出价 (+${st.step.toFixed(1)}%)</span>
                <span class="kv-val c-sell copy-chip" onclick="copyText('${gridSellPx.toFixed(3)}', '卖价')">${gridSellPx.toFixed(3)} 元</span>
              </div>
              <div class="kv-row">
                <span>单格卖出方式（留利润复利）</span>
                <span class="kv-val">按金额卖 ¥${Math.round(gridAmt).toLocaleString()}（拐点 ${st.pullback}%）</span>
              </div>
              <div class="kv-row">
                <span>单格预计毛利</span>
                <span class="kv-val" style="color:#0f766e">+¥${gridProfit.toFixed(1)}（约 +${st.step.toFixed(1)}%）</span>
              </div>
              <div class="kv-row">
                <span>网格向上破网止盈</span>
                <span class="kv-val">涨穿 ${upperPx.toFixed(3)} (+${bandPct}%) 停网落袋</span>
              </div>
              <div class="kv-row">
                <span>永久底仓终极止盈规则</span>
                <span class="kv-val" style="color:#b91c1c">${item.top_note === '动量警报' ? `达 ${item.top_th}% 分位后破 MA20 卖` : `达 ${item.top_th}% 分位分批清仓`}</span>
              </div>
            </div>
          </div>

          <div class="callout">
            <strong>ATR 双账隔离实操要点：</strong>
            ① <strong>${st.baseRatio}% 永久底仓</strong>绝不放进网格卖出，保证大牛市不卖飞，同时第二天起可充当“底仓池”让网格实现变相 <strong>T+0</strong>；
            ② <strong>${100 - st.baseRatio}% 机动仓</strong>打满 ${grids} 格（跌破 <strong>${lowerPx.toFixed(3)} 元</strong>）后立即停止补仓并休眠，严禁追加预算摊平。
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">第 3 步</span>券商「自动网格条件单」参数照抄卡</div>
            <span class="meta">仅托管 ${100 - st.baseRatio}% 机动仓，勾选「按金额委托 / 留利润」效果最佳</span>
          </div>
          <div class="broker-grid">
            <div class="broker-item"><div class="broker-k">基准价</div><div class="broker-v copy-chip" onclick="copyText('${st.anchor.toFixed(3)}')">${st.anchor.toFixed(3)} 元</div><div class="broker-hint">以首日建仓价为中枢</div></div>
            <div class="broker-item"><div class="broker-k">价格区间笼子</div><div class="broker-v">${lowerPx.toFixed(3)} ~ ${upperPx.toFixed(3)}</div><div class="broker-hint">对称覆盖 -${bandPct}% ~ +${bandPct}%</div></div>
            <div class="broker-item"><div class="broker-k">触发涨跌幅</div><div class="broker-v">跌 ${st.step.toFixed(1)}% 买 / 涨 ${st.step.toFixed(1)}% 卖</div><div class="broker-hint">${st.pullback > 0 ? `拐点反弹/回落 ${st.pullback}% 成交` : '触价直接成交'}</div></div>
            <div class="broker-item"><div class="broker-k">每格委托金额 / 股数</div><div class="broker-v copy-chip" onclick="copyText('${Math.round(unitGridBudget)}')">¥${Math.round(unitGridBudget).toLocaleString()} / ${autoLotShares.toLocaleString()}股</div><div class="broker-hint">优先选按金额委托（自动留利润）</div></div>
            <div class="broker-item"><div class="broker-k">网格最大加仓上限</div><div class="broker-v">${maxGridShares.toLocaleString()} 股（${grids} 格）</div><div class="broker-hint">不含永久底仓 ${baseShares.toLocaleString()} 股</div></div>
            <div class="broker-item"><div class="broker-k">破网与止盈纪律</div><div class="broker-v">破下限休眠 / 破上限停网</div><div class="broker-hint">底仓按 ${item.top_th}% 分位规则单独止盈</div></div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">附表</span>向下 ${grids} 格逐笔加仓与对应卖出价目表（点击价格复制）</div>
            <span class="meta">基准价 ${st.anchor.toFixed(3)} · 步长 ${st.step.toFixed(1)}% · 机动预算 ¥${Math.round(gridTotalBudget).toLocaleString()}</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>加仓档位</th>
                  <th>网格买入价</th>
                  <th>买入股数</th>
                  <th>单笔金额</th>
                  <th>对应高抛价 (+${st.step.toFixed(1)}%)</th>
                  <th>预计单笔毛利</th>
                  <th>留利润份额</th>
                  <th>累计网格投入</th>
                </tr>
              </thead>
              <tbody>${gridRowsHtml}</tbody>
            </table>
          </div>
        </div>
      `;
    }

    // ==================== 页面初始化 ====================
    async function init() {
      await loadAtrItemsFromBoard();
      // 若没有任何融资标的但有已选 ATR，则默认展示第一个 ATR
      if (!PAYLOAD.items.length && atrItems.length) {
        activeType = "atr";
        activeCode = atrItems[0].index_code;
      }
      renderSwitcher();
      renderMain();
    }

    init();
  </script>
</body>
</html>
"""


def main():
    items = []
    latest_dates = []

    for row in MARGIN_GRID_CONFIG:
        (
            etf_code, etf_name, etf_prefix,
            idx_code, idx_name, idx_kind,
            default_step_pct, down_buffer_pct, fuse_pct,
            margin_apr, fee_rate, default_credit
        ) = row

        idx_df = update_index_history(idx_code, idx_kind)
        etf_df = update_etf_history(etf_code, etf_prefix)
        print(f"[INFO] {etf_code} {etf_name} | 底层指数({idx_code})={len(idx_df)}条 | ETF前复权={len(etf_df)}条")

        if etf_df.empty:
            print(f"[WARN] {etf_code} {etf_name} ETF 行情抓取失败，跳过")
            continue

        if len(idx_df) >= 260:
            bias_df = idx_df.copy()
            bias_source = f"{idx_name}({idx_code})"
        elif len(etf_df) >= 260:
            bias_df = etf_df.copy()
            bias_source = f"{etf_name}({etf_code})前复权全历史"
        else:
            print(f"[WARN] {etf_code} {etf_name} 历史数据均不足 260 条，跳过")
            continue

        bias_df["ma250"] = bias_df["close"].rolling(250).mean()
        bias_df["bias250"] = (bias_df["close"] - bias_df["ma250"]) / bias_df["ma250"]
        valid_bias = bias_df["bias250"].dropna()
        bias_pct = round(float((valid_bias <= bias_df["bias250"].iloc[-1]).mean() * 100.0), 1)
        bias_years = round((bias_df["date"].max() - bias_df["date"].min()).days / 365.25, 1)
        is_fused = bool(bias_pct > fuse_pct)

        etf_close = round(float(etf_df["close"].iloc[-1]), 3)
        trade_date = etf_df["date"].iloc[-1].strftime("%Y-%m-%d")
        latest_dates.append(trade_date)

        items.append({
            "etf_code": etf_code,
            "etf_name": etf_name,
            "index_code": idx_code,
            "index_name": idx_name,
            "bias_source": bias_source,
            "bias_years": bias_years,
            "trade_date": trade_date,
            "etf_close": etf_close,
            "bias_pct": bias_pct,
            "fuse_pct": float(fuse_pct),
            "is_fused": is_fused,
            "default_step_pct": float(default_step_pct),
            "down_buffer_pct": float(down_buffer_pct),
            "margin_apr": float(margin_apr),
            "fee_rate": float(fee_rate),
            "default_credit": int(default_credit),
        })
        print(
            f"[OK] 融资网格 {etf_code} {etf_name} | {trade_date} | 现价={etf_close:.3f} | "
            f"分位={bias_pct:.1f}% (源:{bias_source}) | 状态={'熔断停买' if is_fused else '允许运行'}"
        )

    payload = {
        "generated_at": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "latest_trade_date": max(latest_dates) if latest_dates else "-",
        "items": items,
    }

    with open(os.path.join(DOCS_DIR, "margin_data.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    with open(os.path.join(DOCS_DIR, "margin_grid.html"), "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n双模式网格实操页生成完成 -> {DOCS_DIR}/margin_grid.html")


if __name__ == "__main__":
    main()
