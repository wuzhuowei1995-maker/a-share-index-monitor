import os
import json
import math
import time
import random
from datetime import datetime, timedelta, timezone
import requests
import numpy as np
import pandas as pd
import akshare as ak
from config import INDEX_CONFIG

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


def fetch_tencent(code, prefix, start_year, end_year):
    mkt_code = f"{prefix}{code}"
    rows = []
    for y in range(start_year, end_year + 1, 2):
        beg, end = f"{y}-01-01", f"{min(y + 1, end_year)}-12-31"
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={mkt_code},day,{beg},{end},640,qfq"
        try:
            r = SESSION.get(url, timeout=10)
            node = r.json().get("data", {}).get(mkt_code, {})
            for item in (node.get("day") or node.get("qfqday") or []):
                if len(item) >= 3:
                    rows.append((item[0], item[2]))
        except Exception:
            continue
        time.sleep(0.12)
    return clean_series(pd.DataFrame(rows, columns=["date", "close"]))


def fetch_cni(code, start_date, end_date):
    try:
        df = ak.index_hist_cni(symbol=code, start_date=start_date, end_date=end_date)
        if df is not None and not df.empty:
            return clean_series(df.rename(columns={"日期": "date", "收盘价": "close"}))
    except Exception:
        pass
    return pd.DataFrame(columns=["date", "close"])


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


def fetch_eastmoney(code, market_id, start_date, end_date="20500101", retries=2):
    url = f"{EM_BASE_URL}/api/qt/stock/kline/get"
    params = {
        "secid": f"{market_id}.{code}",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56",
        "klt": "101", "fqt": "0", "beg": start_date, "end": end_date, "lmt": "10000",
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


def fetch_etf_spot_prices(fund_codes):
    """通过腾讯行情接口一次性批量抓取场内 ETF 最新价（精确到 0.001 元）"""
    mkt_codes = []
    for fc in fund_codes:
        s = str(fc).strip()
        if len(s) == 6 and s.isdigit():
            if s.startswith(("50", "51", "52", "56", "58")):
                mkt_codes.append(f"sh{s}")
            elif s.startswith(("15", "16")):
                mkt_codes.append(f"sz{s}")

    prices = {}
    for i in range(0, len(mkt_codes), 30):
        batch = mkt_codes[i:i + 30]
        try:
            r = SESSION.get("https://qt.gtimg.cn/q=" + ",".join(batch), timeout=10)
            r.encoding = "gbk"
            for line in r.text.strip().splitlines():
                if '="' not in line:
                    continue
                parts = line.split('="', 1)[1].rstrip('";').split("~")
                if len(parts) > 4:
                    fcode = parts[2].strip()
                    px = float(parts[3]) if parts[3] else 0.0
                    if px <= 0 and parts[4]:
                        px = float(parts[4])
                    if px > 0:
                        prices[fcode] = round(px, 3)
        except Exception:
            continue
    return prices


def update_single_index(code, kind):
    csv_path = os.path.join(HISTORY_DIR, f"{code}.csv")
    old_df = pd.DataFrame(columns=["date", "close"])
    if os.path.exists(csv_path):
        old_df = clean_series(pd.read_csv(csv_path))

    now_bjt = datetime.now(BJT)
    end_str = now_bjt.strftime("%Y%m%d")
    has_long_history = len(old_df) >= 1000
    inc_start = (now_bjt - timedelta(days=90)).strftime("%Y%m%d")
    full_start = "20050101"

    new_frames = []
    if kind == "CNI":
        start_d = inc_start if has_long_history else "20080101"
        df_cni = fetch_cni(code, start_d, end_str)
        new_frames.append(df_cni if not df_cni.empty else fetch_eastmoney(code, "0", start_d))
    elif kind in ("SH_CSI", "SZ_CSI"):
        prefix = "sh" if kind == "SH_CSI" else "sz"
        mkt_id = "1" if kind == "SH_CSI" else "0"
        sy = now_bjt.year - 1 if has_long_history else 2008
        df_tx = fetch_tencent(code, prefix, sy, now_bjt.year)
        new_frames.append(df_tx if not df_tx.empty else fetch_eastmoney(code, mkt_id, inc_start if has_long_history else "20080101"))
    elif kind == "PURE_CSI":
        if has_long_history:
            df_csi = fetch_csindex(code, inc_start, end_str)
            if not df_csi.empty:
                new_frames.append(df_csi)
            if df_csi.empty or df_csi["date"].max().strftime("%Y-%m-%d") < now_bjt.strftime("%Y-%m-%d"):
                df_em = fetch_eastmoney(code, "2", inc_start)
                if not df_em.empty:
                    new_frames.append(df_em)
        else:
            df_csi = fetch_csindex(code, full_start, end_str)
            df_em = fetch_eastmoney(code, "2", full_start)
            if not df_csi.empty:
                new_frames.append(df_csi)
            if not df_em.empty:
                new_frames.append(df_em)
            time.sleep(random.uniform(0.3, 0.8))

    frames = [f for f in ([old_df] + new_frames) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "close"])

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    merged = clean_series(merged)

    out_csv = merged.copy()
    out_csv["date"] = out_csv["date"].dt.strftime("%Y-%m-%d")
    out_csv.to_csv(csv_path, index=False)
    return merged


def classify_signal(pct, bottom_th, top_th):
    if pct <= bottom_th:
        return "green", "触及底部"
    if pct < 10.0:
        return "yellow", "低于10%分位"
    if pct >= top_th:
        return "darkred", "触发顶部"
    if pct > 80.0:
        return "lightred", "超过80%分位"
    return "normal", "中性区间"


def calc_forward_grid_plan(df, pct, top_th, top_note):
    ret = df["close"].pct_change().dropna()
    atr_60 = float(ret.tail(60).abs().mean() * 1.35 * 100.0)
    atr_14 = float(ret.tail(14).abs().mean() * 1.35 * 100.0)

    raw_step = max(atr_60 * 1.3, atr_14 * 1.2)
    step = float(np.clip(round(raw_step * 2) / 2.0, 2.5, 6.5))
    tranches = int(np.clip(math.ceil(20.0 / step), 4, 8))
    band_pct = round(step * tranches, 1)

    latest_close = float(df["close"].iloc[-1])
    ma20 = float(df["close"].tail(20).mean())
    below_ma20 = latest_close < ma20

    if pct >= 80.0:
        grid_main = "高位不开新网"
        grid_sub = f"参考步长 {step:.1f}% · 建议暂停建网"
    else:
        grid_main = f"步长 {step:.1f}% · {tranches} 份"
        grid_sub = f"区间 -{band_pct:.1f}% ~ +{band_pct:.1f}%"

    if pct >= top_th:
        if top_note == "动量警报":
            if below_ma20:
                tp_main, tp_cls = "已破20日线 · 执行止盈", "tp-alert"
            else:
                tp_main, tp_cls = "守20日线 · 破线止盈", "tp-warn"
            tp_sub = f"MA20={ma20:.2f}（网格仓全部止盈）"
        else:
            tp_main, tp_cls = "触顶 · 分批止盈清仓", "tp-alert"
            tp_sub = f"已达 {int(top_th)}% 顶部阈值"
    elif pct > 80.0:
        tp_main, tp_cls = "停止开网 · 逢高减仓", "tp-warn"
        tp_sub = f"底仓守 {int(top_th)}% 分位" + ("破MA20" if top_note == "动量警报" else "止盈")
    else:
        tp_main, tp_cls = f"网格每涨 {step:.1f}% 卖1份", "tp-normal"
        base_rule = f"底仓持至 {int(top_th)}% 破MA20" if top_note == "动量警报" else f"底仓持至 {int(top_th)}% 分位"
        tp_sub = f"破 +{band_pct:.1f}% 停网 · {base_rule}"

    return {
        "grid_step": step,
        "grid_tranches": tranches,
        "band_pct": band_pct,
        "ma20": round(ma20, 2),
        "below_ma20": bool(below_ma20),
        "grid_main": grid_main,
        "grid_sub": grid_sub,
        "tp_main": tp_main,
        "tp_sub": tp_sub,
        "tp_cls": tp_cls,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>A股40核心行业指数 · 分位与网格执行看板</title>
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
      margin: 0; padding: 20px 16px 48px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text);
    }
    .container { max-width: 1460px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 18px;
    }
    h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
    .meta { font-size: 13px; color: var(--muted); margin-top: 3px; }
    .nav-btn {
      display: inline-flex; align-items: center; gap: 8px;
      text-decoration: none; background: #0f172a; color: #fff;
      padding: 9px 16px; border-radius: 9px; font-size: 13px; font-weight: 600;
      transition: background .15s;
    }
    .nav-btn:hover { background: #1e293b; }
    .nav-count {
      background: #22c55e; color: #052e16; font-size: 12px; font-weight: 800;
      padding: 1px 7px; border-radius: 999px;
    }

    .summary-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 10px; margin-bottom: 16px;
    }
    .stat-card {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 14px; cursor: pointer; transition: transform .12s, box-shadow .12s;
    }
    .stat-card:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(15,23,42,0.06); }
    .stat-card.active { outline: 2px solid #2563eb; }
    .stat-label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
    .stat-val { font-size: 24px; font-weight: 700; }
    .c-green { color: #15803d; }
    .c-yellow { color: #a16207; }
    .c-lightred { color: #e11d48; }
    .c-darkred { color: #991b1b; }
    .c-blue { color: #2563eb; }

    .controls {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      margin-bottom: 14px;
    }
    .controls input, .controls select {
      padding: 8px 12px; border: 1px solid var(--border); border-radius: 8px;
      background: #fff; font-size: 13px; color: var(--text);
    }
    .controls input { min-width: 220px; }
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
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    thead th {
      position: sticky; top: 0; background: #f1f5f9; color: #334155;
      font-weight: 600; text-align: left; padding: 11px 10px;
      border-bottom: 1px solid var(--border); white-space: nowrap;
      cursor: pointer; user-select: none; z-index: 2;
    }
    thead th:hover { background: #e2e8f0; }
    tbody td { padding: 10px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
    tbody tr:last-child td { border-bottom: none; }

    /* 四档核心着色 */
    tr.row-green    { background-color: #dcfce7; }
    tr.row-green:hover { background-color: #bbf7d0; }
    tr.row-yellow   { background-color: #fef9c3; }
    tr.row-yellow:hover { background-color: #fef08a; }
    tr.row-lightred { background-color: #ffe4e6; }
    tr.row-lightred:hover { background-color: #fecdd3; }
    tr.row-darkred  { background-color: #fca5a5; }
    tr.row-darkred:hover { background-color: #f87171; }
    tr.row-normal:hover { background-color: #f8fafc; }

    /* 高相关冲突置灰样式（覆盖背景，保留警示标签清晰度） */
    tr.row-corr-dim {
      background-color: #f1f5f9 !important;
      color: #94a3b8 !important;
    }
    tr.row-corr-dim .idx-name,
    tr.row-corr-dim .plan-main,
    tr.row-corr-dim .pct-val,
    tr.row-corr-dim .tp-normal,
    tr.row-corr-dim .tp-warn,
    tr.row-corr-dim .tp-alert,
    tr.row-corr-dim .mono {
      color: #94a3b8 !important;
    }
    tr.row-corr-dim .badge { opacity: 0.45; }
    tr.row-selected {
      box-shadow: inset 4px 0 0 #2563eb;
    }

    .chk-cell { text-align: center; width: 66px; }
    .atr-chk {
      width: 18px; height: 18px; cursor: pointer; accent-color: #2563eb;
      vertical-align: middle;
    }
    .corr-warn-tag {
      display: inline-block; margin-top: 4px; font-size: 11px; font-weight: 700;
      padding: 2px 7px; border-radius: 5px; background: #fff7ed;
      border: 1px solid #fb923c; color: #c2410c; white-space: nowrap;
    }
    .corr-overlap-tag {
      display: inline-block; margin-top: 4px; font-size: 11px; font-weight: 700;
      padding: 2px 7px; border-radius: 5px; background: #fef2f2;
      border: 1px solid #f87171; color: #b91c1c; white-space: nowrap;
    }

    .idx-name { font-weight: 600; color: #0f172a; }
    .sub-meta { font-size: 12px; color: #475569; margin-top: 2px; white-space: nowrap; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 600; }
    .copyable { cursor: pointer; padding: 2px 6px; border-radius: 5px; background: rgba(15,23,42,0.06); }
    .copyable:hover { background: rgba(37,99,235,0.14); }

    .pct-val { font-size: 15px; font-weight: 700; }
    .badge {
      display: inline-block; font-size: 11px; font-weight: 600;
      padding: 2px 7px; border-radius: 999px; margin-left: 6px; white-space: nowrap;
    }
    .b-green    { background: #15803d; color: #fff; }
    .b-yellow   { background: #ca8a04; color: #fff; }
    .b-lightred { background: #f43f5e; color: #fff; }
    .b-darkred  { background: #991b1b; color: #fff; }
    .b-normal   { background: #e2e8f0; color: #475569; }
    .tag-note {
      display: inline-block; font-size: 11px; padding: 1px 6px; border-radius: 4px;
      border: 1px solid rgba(15,23,42,0.18); color: #334155; background: rgba(255,255,255,0.65);
      margin-left: 4px; white-space: nowrap;
    }

    .plan-main { font-weight: 600; color: #0f172a; white-space: nowrap; }
    .tp-normal { font-weight: 600; color: #0f172a; white-space: nowrap; }
    .tp-warn   { font-weight: 700; color: #b45309; white-space: nowrap; }
    .tp-alert  { font-weight: 700; color: #991b1b; white-space: nowrap; }

    .toast {
      position: fixed; bottom: 20px; right: 20px; background: #0f172a; color: #fff;
      padding: 8px 14px; border-radius: 8px; font-size: 13px; opacity: 0;
      transition: opacity .2s; pointer-events: none; z-index: 99;
    }
    .toast.show { opacity: 0.92; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>A股40核心行业指数 · 分位与网格执行看板</h1>
        <div class="meta" id="metaInfo"></div>
      </div>
      <a class="nav-btn" href="./margin_grid.html" id="goGridBtn"><a class="nav-btn" href="./us_index.html" style="background:#1d4ed8;">美股36行业看板 →</a>
        <span>进入网格实操指引页</span>
        <span class="nav-count" id="navAtrCount">0 只 ATR</span>
        <span>→</span>
      </a>
    </header>

    <div class="summary-grid" id="summaryCards"></div>

    <div class="controls">
      <input type="text" id="searchInput" placeholder="搜索指数名 / 指数代码 / 基金代码 / 基金名..." />
      <select id="sectorSelect"><option value="ALL">全部大类</option></select>
      <button class="btn-clear" onclick="clearSelectedAtr()">清空已选 ATR 网格</button>
      <div class="legend">
        <span><i class="dot" style="background:#22c55e"></i>跌破底部</span>
        <span><i class="dot" style="background:#eab308"></i>跌破10%</span>
        <span><i class="dot" style="background:#fb7185"></i>超过80%</span>
        <span><i class="dot" style="background:#991b1b"></i>触发顶部</span>
        <span><i class="dot" style="background:#cbd5e1;border:1px solid #94a3b8"></i>与已选强相关(≥0.75)</span>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="chk-cell" data-key="_selected">ATR网格</th>
            <th data-key="index_name">指数名称 ⇅</th>
            <th data-key="fund_code">基金代码 ⇅</th>
            <th data-key="fund_name">基金名称 ⇅</th>
            <th data-key="pct">当前分位 ⇅</th>
            <th data-key="bottom_th">阈值分位 ⇅</th>
            <th data-key="grid_step">网格区间与份数 ⇅</th>
            <th data-key="tp_main">止盈操作 ⇅</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>
  </div>
  <div class="toast" id="toast">已复制</div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const ATR_STORAGE_KEY = "selected_atr_grids_v1";

    let currentFilter = "ALL";
    let sortKey = "pct";
    let sortAsc = true;
    let selectedAtr = new Set(loadSelectedAtr());

    const metaEl = document.getElementById("metaInfo");
    metaEl.textContent = `最新交易日：${PAYLOAD.latest_trade_date} ｜ 页面构建时间：${PAYLOAD.generated_at}（北京时间）｜ 共 ${PAYLOAD.items.length} 只指数`;

    const sectors = [...new Set(PAYLOAD.items.map(x => x.sector))];
    const sectorSel = document.getElementById("sectorSelect");
    sectors.forEach(s => {
      const opt = document.createElement("option");
      opt.value = s; opt.textContent = s;
      sectorSel.appendChild(opt);
    });

    function loadSelectedAtr() {
      try {
        const arr = JSON.parse(localStorage.getItem(ATR_STORAGE_KEY) || "[]");
        const validSet = new Set(PAYLOAD.items.map(x => x.index_code));
        return Array.isArray(arr) ? arr.filter(c => validSet.has(c)) : [];
      } catch {
        return [];
      }
    }

    function saveSelectedAtr() {
      localStorage.setItem(ATR_STORAGE_KEY, JSON.stringify([...selectedAtr]));
      document.getElementById("navAtrCount").textContent = `${selectedAtr.size} 只 ATR`;
    }

    function getConflicts(item) {
      const peers = item.high_corr || [];
      return peers.filter(p => selectedAtr.has(p.code));
    }

    function toggleAtr(code, checkboxEl) {
      const item = PAYLOAD.items.find(x => x.index_code === code);
      if (!item) return;

      if (checkboxEl.checked) {
        const conflicts = getConflicts(item);
        if (conflicts.length > 0) {
          const detail = conflicts.map(c => `• ${c.name}（周度相关性 ${c.corr.toFixed(2)}）`).join("\n");
          const msg =
            `【高相关性风险警告】\n\n` +
            `「${item.index_name}」与你已选的以下 ATR 网格标的强相关（≥ 0.75）：\n` +
            `${detail}\n\n` +
            `同时开启网格会叠加同源风险，下跌时易同步抽干现金。\n` +
            `确定仍要强行加入第二页吗？`;
          if (!window.confirm(msg)) {
            checkboxEl.checked = false;
            return;
          }
        }
        selectedAtr.add(code);
        showToast(`已将「${item.index_name}」同步至第二页 ATR 实操指引`);
      } else {
        selectedAtr.delete(code);
        showToast(`已从 ATR 网格移除「${item.index_name}」`);
      }
      saveSelectedAtr();
      renderSummary();
      renderTable();
    }

    function clearSelectedAtr() {
      if (selectedAtr.size === 0) return;
      if (!window.confirm(`确定清空已勾选的 ${selectedAtr.size} 只 ATR 网格标的吗？`)) return;
      selectedAtr.clear();
      saveSelectedAtr();
      renderSummary();
      renderTable();
      showToast("已清空全部 ATR 勾选");
    }

    function renderSummary() {
      const counts = { ALL: PAYLOAD.items.length, SELECTED: selectedAtr.size, green: 0, yellow: 0, lightred: 0, darkred: 0 };
      PAYLOAD.items.forEach(x => { if (counts[x.level] !== undefined) counts[x.level]++; });
      const cards = [
        { k: "ALL", label: "全部监控指数", val: counts.ALL, cls: "" },
        { k: "SELECTED", label: "已选 ATR 网格", val: counts.SELECTED, cls: "c-blue" },
        { k: "green", label: "跌破底部（绿）", val: counts.green, cls: "c-green" },
        { k: "yellow", label: "跌破10%分位（黄）", val: counts.yellow, cls: "c-yellow" },
        { k: "lightred", label: "超过80%分位（浅红）", val: counts.lightred, cls: "c-lightred" },
        { k: "darkred", label: "触发顶部（深红）", val: counts.darkred, cls: "c-darkred" },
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
          renderSummary();
          renderTable();
        };
      });
    }

    function showToast(msg) {
      const t = document.getElementById("toast");
      t.textContent = msg;
      t.classList.add("show");
      setTimeout(() => t.classList.remove("show"), 1600);
    }

    function renderTable() {
      const q = document.getElementById("searchInput").value.trim().toLowerCase();
      const sec = sectorSel.value;
      let rows = PAYLOAD.items.filter(x => {
        if (currentFilter === "SELECTED") {
          if (!selectedAtr.has(x.index_code)) return false;
        } else if (currentFilter !== "ALL" && x.level !== currentFilter) {
          return false;
        }
        if (sec !== "ALL" && x.sector !== sec) return false;
        if (q) {
          const hay = `${x.index_code} ${x.index_name} ${x.fund_code} ${x.fund_name} ${x.sector}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      rows.sort((a, b) => {
        if (sortKey === "_selected") {
          const sa = selectedAtr.has(a.index_code) ? 1 : 0;
          const sb = selectedAtr.has(b.index_code) ? 1 : 0;
          if (sa !== sb) return sortAsc ? sb - sa : sa - sb;
          return a.pct - b.pct;
        }
        const va = a[sortKey], vb = b[sortKey];
        if (typeof va === "number" && typeof vb === "number") return sortAsc ? va - vb : vb - va;
        return sortAsc ? String(va).localeCompare(String(vb), "zh") : String(vb).localeCompare(String(va), "zh");
      });

      const tbody = document.getElementById("tableBody");
      tbody.innerHTML = rows.map(x => {
        const isSel = selectedAtr.has(x.index_code);
        const conflicts = getConflicts(x);
        const isDim = !isSel && conflicts.length > 0;

        let rowClasses = [`row-${x.level}`];
        if (isDim) rowClasses.push("row-corr-dim");
        if (isSel) rowClasses.push("row-selected");

        const biasStr = (x.bias_pct >= 0 ? "+" : "") + x.bias_pct.toFixed(1) + "%";
        const botTag = x.bottom_note ? `<span class="tag-note">${x.bottom_note}</span>` : "";
        const topTag = x.top_note ? `<span class="tag-note">${x.top_note}</span>` : "";
        const etfPxStr = x.etf_close ? ` · ETF ¥${x.etf_close.toFixed(3)}` : "";

        let corrHtml = "";
        if (conflicts.length > 0) {
          const topC = conflicts[0];
          const more = conflicts.length > 1 ? ` 等${conflicts.length}只` : "";
          corrHtml = isSel
            ? `<div><span class="corr-overlap-tag">⚠️ 与已选「${topC.name}」重叠(${topC.corr.toFixed(2)})${more}</span></div>`
            : `<div><span class="corr-warn-tag">强相关置灰：${topC.name}(${topC.corr.toFixed(2)})${more}</span></div>`;
        }

        return `
          <tr class="${rowClasses.join(' ')}">
            <td class="chk-cell">
              <input type="checkbox" class="atr-chk" ${isSel ? "checked" : ""}
                     onchange="toggleAtr('${x.index_code}', this)"
                     title="${isDim ? '与已选标的强相关，点击将弹出风险警告' : '勾选后自动加入第二页 ATR 网格指引'}" />
            </td>
            <td>
              <div class="idx-name">${x.index_name}</div>
              <div class="sub-meta">${x.index_code} · ${x.sector} · 偏离 ${biasStr}${etfPxStr}</div>
              ${corrHtml}
            </td>
            <td>
              <span class="mono copyable" title="点击复制" onclick="navigator.clipboard.writeText('${x.fund_code}'); showToast('已复制 ${x.fund_code}')">${x.fund_code}</span>
            </td>
            <td>${x.fund_name}</td>
            <td>
              <span class="pct-val">${x.pct.toFixed(1)}%</span>
              <span class="badge b-${x.level}">${x.level_label}</span>
            </td>
            <td>
              <div>底 <strong>${x.bottom_th}%</strong>${botTag}</div>
              <div class="sub-meta">顶 <strong>${x.top_th}%</strong>${topTag}</div>
            </td>
            <td>
              <div class="plan-main">${x.grid_main}</div>
              <div class="sub-meta">${x.grid_sub}</div>
            </td>
            <td>
              <div class="${x.tp_cls}">${x.tp_main}</div>
              <div class="sub-meta">${x.tp_sub}</div>
            </td>
          </tr>
        `;
      }).join("");
    }

    document.querySelectorAll("thead th").forEach(th => {
      th.onclick = () => {
        const k = th.dataset.key;
        if (sortKey === k) sortAsc = !sortAsc;
        else { sortKey = k; sortAsc = (k === "pct" || k === "bottom_th" || k === "grid_step" || k === "_selected"); }
        renderTable();
      };
    });
    document.getElementById("searchInput").oninput = renderTable;
    sectorSel.onchange = renderTable;

    saveSelectedAtr();
    renderSummary();
    renderTable();
  </script>
</body>
</html>
"""


def main():
    items = []
    latest_dates = []
    close_series_map = {}

    # 批量抓一次全部 40 只场内 ETF 的最新真实盘口价
    etf_price_map = fetch_etf_spot_prices([r[4] for r in INDEX_CONFIG])
    print(f"[INFO] 批量获取场内 ETF 最新价成功：{len(etf_price_map)} 只")

    for row in INDEX_CONFIG:
        code, name, sector, kind, fund_code, fund_name, bot_th, bot_note, top_th, top_note = row
        df = update_single_index(code, kind)
        if len(df) < 260:
            print(f"[WARN] {code} {name} 数据不足 ({len(df)} 条)，跳过")
            continue

        close_series_map[code] = df.set_index("date")["close"]

        df["ma250"] = df["close"].rolling(250).mean()
        df["bias250"] = (df["close"] - df["ma250"]) / df["ma250"]
        valid_bias = df["bias250"].dropna()
        latest = df.iloc[-1]

        pct = round(float((valid_bias <= latest["bias250"]).mean() * 100.0), 1)
        bias_pct = round(float(latest["bias250"] * 100.0), 2)
        trade_date = latest["date"].strftime("%Y-%m-%d")
        latest_dates.append(trade_date)

        level, level_label = classify_signal(pct, bot_th, top_th)
        plan = calc_forward_grid_plan(df, pct, top_th, top_note)

        items.append({
            "index_code": code,
            "index_name": name,
            "sector": sector,
            "fund_code": fund_code,
            "fund_name": fund_name,
            "etf_close": etf_price_map.get(str(fund_code).strip()),
            "trade_date": trade_date,
            "close": round(float(latest["close"]), 2),
            "bias_pct": bias_pct,
            "pct": pct,
            "bottom_th": int(bot_th),
            "bottom_note": bot_note,
            "top_th": int(top_th),
            "top_note": top_note,
            "level": level,
            "level_label": level_label,
            **plan,
        })
        print(f"[OK] {code} {name:14s} | {trade_date} | pct={pct:5.1f}% | ETF={etf_price_map.get(str(fund_code).strip())} | {plan['grid_main']}")

    # 现算 40 池周度收益率相关性矩阵，标记所有 >= 0.75 强相关对
    corr_map = {it["index_code"]: [] for it in items}
    if len(close_series_map) >= 2:
        panel = pd.DataFrame(close_series_map).sort_index()
        weekly_ret = panel.resample("W-FRI").last().dropna(how="all").pct_change(fill_method=None)
        corr_mat = weekly_ret.corr(min_periods=52)
        name_lookup = {it["index_code"]: it["index_name"] for it in items}
        for c1 in corr_mat.columns:
            peers = []
            for c2 in corr_mat.columns:
                if c1 == c2:
                    continue
                val = corr_mat.loc[c1, c2]
                if pd.notna(val) and val >= 0.75:
                    peers.append({
                        "code": c2,
                        "name": name_lookup.get(c2, c2),
                        "corr": round(float(val), 2),
                    })
            peers.sort(key=lambda x: x["corr"], reverse=True)
            corr_map[c1] = peers

    for it in items:
        it["high_corr"] = corr_map.get(it["index_code"], [])

    items.sort(key=lambda x: x["pct"])
    payload = {
        "generated_at": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "latest_trade_date": max(latest_dates) if latest_dates else "-",
        "items": items,
    }

    with open(os.path.join(DOCS_DIR, "data.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    with open(os.path.join(DOCS_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n生成完成：共 {len(items)} 只指数（含相关性矩阵与ETF现价）-> {DOCS_DIR}/index.html")


if __name__ == "__main__":
    main()
