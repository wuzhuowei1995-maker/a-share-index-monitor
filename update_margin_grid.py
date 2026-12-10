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
    """腾讯前复权日线（GitHub Actions 海外 IP 最稳主力源）"""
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
    """尝试获取底层指数长历史并缓存"""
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
    """获取并缓存 ETF 全历史前复权日线（优先腾讯，既提供最新真实价，又可作 bias250 兜底源）"""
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

    # 若发生分红除权，以最新前复权序列覆盖重叠段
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
  <title>4.5%融资网格 · 每日傻瓜式下单指引</title>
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
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 18px 16px 56px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .container { max-width: 1120px; margin: 0 auto; }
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

    .etf-switcher { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }
    .etf-pill {
      display: flex; align-items: center; gap: 8px;
      padding: 9px 15px; border-radius: 10px; border: 1px solid var(--border);
      background: #fff; cursor: pointer; font-size: 14px; font-weight: 600;
      transition: all .15s;
    }
    .etf-pill:hover { border-color: #94a3b8; }
    .etf-pill.active { border-color: var(--blue); background: #eff6ff; color: #1d4ed8; box-shadow: 0 2px 8px rgba(37,99,235,0.12); }
    .status-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
    .dot-go { background: #16a34a; }
    .dot-stop { background: #dc2626; }

    .signal-banner {
      border-radius: 14px; padding: 18px 20px; margin-bottom: 18px;
      border: 2px solid transparent; display: flex; flex-wrap: wrap;
      justify-content: space-between; align-items: center; gap: 16px;
    }
    .signal-go { background: var(--green-bg); border-color: var(--green-bd); color: var(--green-tx); }
    .signal-stop { background: var(--red-bg); border-color: var(--red-bd); color: var(--red-tx); }
    .signal-title { font-size: 20px; font-weight: 800; margin-bottom: 4px; }
    .signal-desc { font-size: 14px; opacity: 0.92; }
    .signal-kpis { display: flex; flex-wrap: wrap; gap: 18px; }
    .kpi { text-align: right; }
    .kpi-lbl { font-size: 12px; opacity: 0.8; }
    .kpi-val { font-size: 20px; font-weight: 800; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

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

    .form-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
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
      padding: 6px 0; border-bottom: 1px dashed rgba(15,23,42,0.1); font-size: 14px;
    }
    .kv-row:last-child { border-bottom: none; }
    .kv-val { font-weight: 800; font-size: 16px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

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
    .broker-v { font-size: 16px; font-weight: 800; margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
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
        <a class="nav-link active" href="./margin_grid.html">4.5%融资网格实操指引</a>
      </div>
      <div class="meta" id="globalMeta"></div>
    </div>

    <div class="etf-switcher" id="etfSwitcher"></div>
    <div id="appRoot"></div>
  </div>
  <div class="toast" id="toast">已复制</div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    let activeCode = PAYLOAD.items.length ? PAYLOAD.items[0].etf_code : "";

    document.getElementById("globalMeta").textContent =
      `最新交易日：${PAYLOAD.latest_trade_date} ｜ 更新时间：${PAYLOAD.generated_at}（北京时间）`;

    function showToast(msg) {
      const t = document.getElementById("toast");
      t.textContent = msg;
      t.classList.add("show");
      setTimeout(() => t.classList.remove("show"), 1300);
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

    function loadState(item) {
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

    function saveState(code, st) {
      localStorage.setItem(`margin_grid_state_v1_${code}`, JSON.stringify(st));
    }

    function renderSwitcher() {
      const box = document.getElementById("etfSwitcher");
      box.innerHTML = PAYLOAD.items.map(it => `
        <div class="etf-pill ${it.etf_code === activeCode ? 'active' : ''}" onclick="selectEtf('${it.etf_code}')">
          <span class="status-dot ${it.is_fused ? 'dot-stop' : 'dot-go'}"></span>
          <span>${it.etf_name}</span>
          <span class="mono" style="font-size:12px;opacity:.75">${it.etf_code}</span>
          <span style="font-size:12px;padding:1px 6px;border-radius:5px;background:${it.is_fused ? '#fee2e2;color:#991b1b' : '#dcfce7;color:#166534'}">
            ${it.is_fused ? '熔断停买' : '可买'}
          </span>
        </div>
      `).join("");
    }

    function selectEtf(code) {
      activeCode = code;
      renderSwitcher();
      renderMain();
    }

    function updateField(field, val) {
      const item = PAYLOAD.items.find(x => x.etf_code === activeCode);
      const st = loadState(item);
      st[field] = Number(val);
      if (field === "anchor") st.fillPrice = Number(val);
      saveState(activeCode, st);
      renderMain();
    }

    function resetAnchorToLatest() {
      const item = PAYLOAD.items.find(x => x.etf_code === activeCode);
      const st = loadState(item);
      st.anchor = item.etf_close;
      st.fillPrice = item.etf_close;
      saveState(activeCode, st);
      renderMain();
      showToast(`已同步最新收盘价 ${item.etf_close.toFixed(3)}`);
    }

    function renderMain() {
      const root = document.getElementById("appRoot");
      if (!PAYLOAD.items.length) {
        root.innerHTML = `
          <div class="card" style="border-color:#fca5a5;background:#fef2f2;color:#7f1d1d;">
            <div style="font-size:16px;font-weight:700;margin-bottom:6px;">当前暂无可用标的數據</div>
            <div style="font-size:13px;">请前往 GitHub Actions 查看 <code>python update_margin_grid.py</code> 运行日志，确认网络接口是否正常返回数据。</div>
          </div>
        `;
        return;
      }

      const item = PAYLOAD.items.find(x => x.etf_code === activeCode) || PAYLOAD.items[0];
      const st = loadState(item);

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
            <td class="mono c-buy">
              <span class="copy-chip" onclick="copyText('${curBuy.toFixed(3)}', '第${g}格买价 ${curBuy.toFixed(3)}')">${curBuy.toFixed(3)}</span>
            </td>
            <td class="mono">${gShares.toLocaleString()} 股</td>
            <td class="mono">¥${Math.round(gAmt).toLocaleString()}</td>
            <td class="mono c-sell">
              <span class="copy-chip" onclick="copyText('${gSell.toFixed(3)}', '第${g}格卖价 ${gSell.toFixed(3)}')">${gSell.toFixed(3)}</span>
            </td>
            <td class="mono">+¥${gNet.toFixed(1)}</td>
            <td style="color:#475569">可抗 ${gDays} 天息</td>
            <td style="color:#64748b">¥${Math.round(cumAmt).toLocaleString()}</td>
          </tr>
        `;
      }

      root.innerHTML = `
        <div class="signal-banner ${item.is_fused ? 'signal-stop' : 'signal-go'}">
          <div>
            <div class="signal-title">
              ${item.is_fused
                ? `🔴 今日严禁新开融资买单（已触发 ${item.fuse_pct}% 高位熔断）`
                : `🟢 今日允许运行融资网格（处于安全分位，可按下方指令挂单）`}
            </div>
            <div class="signal-desc">
              ${item.is_fused
                ? `分位基准 ${item.bias_source}（样本 ${item.bias_years} 年）当前年线偏离分位达 ${item.bias_pct.toFixed(1)}%，高于 ${item.fuse_pct}% 红线。券商条件单请切换为「仅卖不买」，已有融资单照常逢高卖券还款。`
                : `分位基准 ${item.bias_source}（样本 ${item.bias_years} 年）当前分位为 ${item.bias_pct.toFixed(1)}%（低于 ${item.fuse_pct}% 红线），距熔断尚有 ${(item.fuse_pct - item.bias_pct).toFixed(1)}% 安全空间。`}
            </div>
          </div>
          <div class="signal-kpis">
            <div class="kpi">
              <div class="kpi-lbl">${item.etf_name} 最新价</div>
              <div class="kpi-val">${item.etf_close.toFixed(3)}</div>
            </div>
            <div class="kpi">
              <div class="kpi-lbl">偏离分位</div>
              <div class="kpi-val">${item.bias_pct.toFixed(1)}%</div>
            </div>
            <div class="kpi">
              <div class="kpi-lbl">熔断红线</div>
              <div class="kpi-val">&gt; ${item.fuse_pct}%</div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">第 1 步</span>确认你的融资预算与步长（修改后自动记忆）</div>
            <button class="btn-sm" onclick="resetAnchorToLatest()">一键重置基准价为最新收盘价 (${item.etf_close.toFixed(3)})</button>
          </div>
          <div class="form-grid">
            <div class="field">
              <label>融资总授信预算（元）</label>
              <input type="number" step="5000" min="5000" value="${st.credit}" onchange="updateField('credit', this.value)" />
            </div>
            <div class="field">
              <label>网格步长（决定格数与频率）</label>
              <select onchange="updateField('step', this.value)">
                <option value="1.5" ${st.step === 1.5 ? 'selected' : ''}>1.5% 高频小差价（约 11 格，月均 3.4 次）</option>
                <option value="2.0" ${st.step === 2.0 ? 'selected' : ''}>2.0% 黄金均衡（8 格，月均 2.0 次 · 推荐）</option>
                <option value="2.5" ${st.step === 2.5 ? 'selected' : ''}>2.5% 稳健增厚（6 格，月均 1.2 次）</option>
                <option value="3.5" ${st.step === 3.5 ? 'selected' : ''}>3.5% 低频波段（5 格，高资金效率）</option>
              </select>
            </div>
            <div class="field">
              <label>网格基准价（元，默认最新收盘）</label>
              <input type="number" step="0.001" value="${st.anchor.toFixed(3)}" onchange="updateField('anchor', this.value)" />
            </div>
            <div class="field">
              <label>条件单拐点回落/反弹（%）</label>
              <select onchange="updateField('pullback', this.value)">
                <option value="0" ${st.pullback === 0 ? 'selected' : ''}>0%（触价立即成交）</option>
                <option value="0.1" ${st.pullback === 0.1 ? 'selected' : ''}>0.1%（防急拉急杀 · 推荐）</option>
                <option value="0.2" ${st.pullback === 0.2 ? 'selected' : ''}>0.2%（宽幅追踪）</option>
              </select>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">第 2 步</span>今天直接「买 1 格 + 挂卖出策略单」傻瓜指令</div>
            <div style="display:flex;align-items:center;gap:8px;font-size:13px">
              <span style="color:#475569">若按盘中实际成交价重算卖出价：</span>
              <input type="number" step="0.001" value="${buyPx.toFixed(3)}"
                     style="width:96px;padding:5px 8px;border:1px solid #cbd5e1;border-radius:6px;font-family:monospace;font-weight:700"
                     onchange="updateField('fillPrice', this.value)" />
            </div>
          </div>

          <div class="action-split">
            <div class="action-box ${item.is_fused ? 'box-disabled' : 'box-buy'}">
              <span class="box-tag ${item.is_fused ? 'tag-stop' : 'tag-buy'}">
                ${item.is_fused ? '动作 A · 熔断暂停（今日不买）' : '动作 A · 两融账户「融资买入」'}
              </span>
              <div class="kv-row">
                <span>证券代码（点击复制）</span>
                <span class="kv-val copy-chip" onclick="copyText('${item.etf_code}', '代码 ${item.etf_code}')">${item.etf_code}</span>
              </div>
              <div class="kv-row">
                <span>建议买入价</span>
                <span class="kv-val c-buy copy-chip" onclick="copyText('${buyPx.toFixed(3)}', '买价 ${buyPx.toFixed(3)}')">${buyPx.toFixed(3)} 元</span>
              </div>
              <div class="kv-row">
                <span>买入数量（100股整数倍）</span>
                <span class="kv-val copy-chip" onclick="copyText('${buyShares}', '股数 ${buyShares}')">${buyShares.toLocaleString()} 股</span>
              </div>
              <div class="kv-row">
                <span>本次占用融资额</span>
                <span class="kv-val">¥${Math.round(buyAmt).toLocaleString()}（1/${grids} 份）</span>
              </div>
            </div>

            <div class="action-box box-sell">
              <span class="box-tag tag-sell">动作 B · 成交后立刻挂「卖券还款」策略单</span>
              <div class="kv-row">
                <span>委托类型</span>
                <span class="kv-val">条件单 · 价格触发 / 止盈卖出</span>
              </div>
              <div class="kv-row">
                <span>目标卖出价（+${st.step.toFixed(1)}%）</span>
                <span class="kv-val c-sell copy-chip" onclick="copyText('${sellPx.toFixed(3)}', '卖价 ${sellPx.toFixed(3)}')">${sellPx.toFixed(3)} 元</span>
              </div>
              <div class="kv-row">
                <span>卖出数量 & 拐点设置</span>
                <span class="kv-val">${buyShares.toLocaleString()} 股${st.pullback > 0 ? `（回落 ${st.pullback}% 卖）` : '（触价即卖）'}</span>
              </div>
              <div class="kv-row">
                <span>预计净赚 / 利息安全垫</span>
                <span class="kv-val" style="color:#0f766e">+¥${netProfit.toFixed(1)}（可覆盖 ${coverDays} 天息）</span>
              </div>
            </div>
          </div>

          <div class="callout">
            <strong>A 股 T+1 实操防呆提示：</strong>
            ① 如果两融账户里<strong>已有 ${item.etf_name} 昨日底仓（≥ ${buyShares.toLocaleString()} 股）</strong>，今天融资买入成交后，<strong>当天即可挂出「卖券还款」条件单</strong>（当日急拉自动用底仓完成 T+0 闭环）；
            ② 如果账户里<strong>没有昨日底仓</strong>，请挂<strong>「价格条件单（有效期选 30 天）」</strong>，这样次日起只要触及 <strong>${sellPx.toFixed(3)} 元</strong>就会全自动卖券还款，无需每天手动重挂。
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">第 3 步</span>券商「自动网格条件单」参数照抄卡（一步托管）</div>
            <span class="meta">如果券商支持两融网格条件单，直接把下面 6 个框抄进 App 即可全自动跑</span>
          </div>
          <div class="broker-grid">
            <div class="broker-item">
              <div class="broker-k">基准价（触发中枢）</div>
              <div class="broker-v copy-chip" onclick="copyText('${st.anchor.toFixed(3)}', '基准价')">${st.anchor.toFixed(3)} 元</div>
              <div class="broker-hint">空仓时若大涨可随现价上移</div>
            </div>
            <div class="broker-item">
              <div class="broker-k">网格价格区间（防破网笼子）</div>
              <div class="broker-v">${lowerPx.toFixed(3)} ~ ${upperPx.toFixed(3)}</div>
              <div class="broker-hint">下限向下兜底 ${grids} 格（约 -${(grids * st.step).toFixed(0)}%）</div>
            </div>
            <div class="broker-item">
              <div class="broker-k">触发涨跌幅（对称步长）</div>
              <div class="broker-v">跌 ${st.step.toFixed(1)}% 买 / 涨 ${st.step.toFixed(1)}% 卖</div>
              <div class="broker-hint">${st.pullback > 0 ? `开启拐点：反弹/回落 ${st.pullback}% 成交` : '触价直接委托成交'}</div>
            </div>
            <div class="broker-item">
              <div class="broker-k">每格委托股数</div>
              <div class="broker-v copy-chip" onclick="copyText('${autoLotShares}', '每格股数')">${autoLotShares.toLocaleString()} 股</div>
              <div class="broker-hint">单格约 ¥${Math.round(autoLotShares * st.anchor).toLocaleString()}（按股数委托）</div>
            </div>
            <div class="broker-item">
              <div class="broker-k">最大持仓上限（熔断格数）</div>
              <div class="broker-v">${maxHoldShares.toLocaleString()} 股（${grids} 格）</div>
              <div class="broker-hint">买满自动停手，严禁追加杠杆</div>
            </div>
            <div class="broker-item">
              <div class="broker-k">交易方式与风控开关</div>
              <div class="broker-v">${item.is_fused ? '仅卖不买（已熔断）' : '融资买入 + 卖券还款'}</div>
              <div class="broker-hint">网页变红灯(&gt;${item.fuse_pct}%)时手动暂停买入</div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <div class="card-title"><span class="step-badge">附表</span>向下 ${grids} 格逐笔挂单与对应「卖券还款」价目表（点击价格复制）</div>
            <span class="meta">基准价 ${st.anchor.toFixed(3)} · 步长 ${st.step.toFixed(1)}% · 融资利率 ${item.margin_apr}%</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>网格档位</th>
                  <th>融资买入价</th>
                  <th>买入股数</th>
                  <th>单笔融资额</th>
                  <th>对应卖券还款价 (+${st.step.toFixed(1)}%)</th>
                  <th>扣佣单笔净利</th>
                  <th>可覆盖融资利息</th>
                  <th>累计融资占用</th>
                </tr>
              </thead>
              <tbody>${gridRowsHtml}</tbody>
            </table>
          </div>
        </div>
      `;
    }

    renderSwitcher();
    renderMain();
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

        # 优先使用底层指数计算 bias250；若海外 IP 拉取指数失败，自动无缝回退 ETF 自身 8 年前复权历史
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

    print(f"\n融资网格实操页生成完成：共 {len(items)} 只标的 -> {DOCS_DIR}/margin_grid.html")


if __name__ == "__main__":
    main()
