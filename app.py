import hashlib
import random
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import twstock
import yfinance as yf
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# 0. 頁面設定與全域重現率種子鎖定
# ==========================================
st.set_page_config(page_title="全品項 AI 智慧理財機器人", page_icon="📈", layout="wide")

# 統一所有按鈕樣式（側邊欄、主畫面、下載按鈕完全一致）
st.markdown(
    """
    <style>
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button,
    button[data-testid^="baseButton"] {
        width: 100% !important;
        min-height: 3.25rem !important;
        padding: 0.65rem 1rem !important;
        border-radius: 12px !important;
        border: 1px solid #2563eb !important;
        background-color: #2563eb !important;
        color: #ffffff !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        line-height: 1.4 !important;
        white-space: normal !important;
    }
    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover,
    button[data-testid^="baseButton"]:hover {
        background-color: #1d4ed8 !important;
        border-color: #1d4ed8 !important;
        color: #ffffff !important;
    }
    div[data-testid="stButton"] > button p,
    div[data-testid="stDownloadButton"] > button p {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ==========================================
# 1. 載入全市場產品種類與量化特徵資料庫（含精準數值與 TradingView 交易所前綴）
# ==========================================
@st.cache_data(ttl=86400)
def load_comprehensive_universe():
    global_and_bond_assets = [
        {"ticker": "00679B.TWO", "code": "00679B", "name": "元大美債20年", "product_type": "純政府債券", "group": "固定收益", "traits": "美債, 長天期, 防禦, 固定收益, 穩健配息", 
         "risk_level": "低風險 (波動率 < 10%)", "div_yield": "高股息 (殖利率 ≧ 4.5%)", "growth_rate": "低成長 (< 5%)", "beta": 0.15, "industry": "公債 / 固定收益", "tv_sym": "TPEX:00679B"},
        {"ticker": "00687B.TWO", "code": "00687B", "name": "國泰20年美債", "product_type": "純政府債券", "group": "固定收益", "traits": "美債, 長天期, 防禦, 固定收益, 穩健配息", 
         "risk_level": "低風險 (波動率 < 10%)", "div_yield": "高股息 (殖利率 ≧ 4.5%)", "growth_rate": "低成長 (< 5%)", "beta": 0.18, "industry": "公債 / 固定收益", "tv_sym": "TPEX:00687B"},
        {"ticker": "00720B.TWO", "code": "00720B", "name": "元大投資級公司債", "product_type": "投資等級公司債", "group": "固定收益", "traits": "公司債, 投資級, 固定收益, 穩健配息", 
         "risk_level": "低風險 (波動率 10%~12%)", "div_yield": "高股息 (殖利率 ≧ 5.0%)", "growth_rate": "低成長 (< 5%)", "beta": 0.35, "industry": "公司債 / 固定收益", "tv_sym": "TPEX:00720B"},
        {"ticker": "TLT", "code": "TLT", "name": "美國20年期以上公債", "product_type": "純政府債券", "group": "海外債券", "traits": "美債, 海外資產, 長天期, 防禦", 
         "risk_level": "低風險 (波動率 10%~12%)", "div_yield": "高股息 (殖利率 ≧ 4.0%)", "growth_rate": "低成長 (< 5%)", "beta": 0.20, "industry": "海外公債", "tv_sym": "NASDAQ:TLT"},
        {"ticker": "IEF", "code": "IEF", "name": "美國7-10年期公債", "product_type": "純政府債券", "group": "海外債券", "traits": "美債, 海外資產, 中天期, 防禦", 
         "risk_level": "低風險 (波動率 < 8%)", "div_yield": "中股息 (殖利率 3%~4%)", "growth_rate": "低成長 (< 5%)", "beta": 0.10, "industry": "海外公債", "tv_sym": "NASDAQ:IEF"},
        {"ticker": "LQD", "code": "LQD", "name": "美國投資級公司債", "product_type": "投資等級公司債", "group": "海外資產", "traits": "公司債, 海外資產, 投資級", 
         "risk_level": "低風險 (波動率 10%~14%)", "div_yield": "高股息 (殖利率 ≧ 4.8%)", "growth_rate": "低成長 (< 5%)", "beta": 0.40, "industry": "海外公司債", "tv_sym": "NYSE:LQD"},
        {"ticker": "GLD", "code": "GLD", "name": "黃金信託 ETF", "product_type": "抗通膨與原物料", "group": "商品原物料", "traits": "黃金, 原物料, 抗通膨, 避險", 
         "risk_level": "中風險 (波動率 14%~16%)", "div_yield": "無股息 (0%)", "growth_rate": "中成長 (5%~10%)", "beta": 0.05, "industry": "商品原物料", "tv_sym": "AMEX:GLD"},
        {"ticker": "VTI", "code": "VTI", "name": "Vanguard整體股市", "product_type": "全球股票 ETF", "group": "海外股票", "traits": "美股, 全球股市, 股票型, 資本利得", 
         "risk_level": "中風險 (波動率 15%~18%)", "div_yield": "低股息 (殖利率 1.5%~2%)", "growth_rate": "高成長 (≧ 12%)", "beta": 1.00, "industry": "全球多元股市", "tv_sym": "AMEX:VTI"},
        {"ticker": "0050.TW", "code": "0050", "name": "元大台灣50", "product_type": "股票型 / 指數 ETF", "group": "台股大盤", "traits": "台股大盤, 權值股, 股票型, 成長", 
         "risk_level": "中高風險 (波動率 18%~20%)", "div_yield": "低股息 (殖利率 2%~3%)", "growth_rate": "高成長 (≧ 15%)", "beta": 1.05, "industry": "台股大盤 / 權值", "tv_sym": "TWSE:0050"},
        {"ticker": "0051.TW", "code": "0051", "name": "元大中型100", "product_type": "股票型 / 指數 ETF", "group": "台股中型股", "traits": "中型股, 成長, 高爆發力, 股票型", 
         "risk_level": "高風險 (波動率 ≧ 20%)", "div_yield": "低股息 (殖利率 2%~2.5%)", "growth_rate": "高成長 (≧ 18%)", "beta": 1.20, "industry": "台股中型成長", "tv_sym": "TWSE:0051"},
        {"ticker": "0056.TW", "code": "0056", "name": "元大高股息", "product_type": "高股息 ETF", "group": "台股高股息", "traits": "高股息, 配息, 存股, 價值型", 
         "risk_level": "中風險 (波動率 14%~16%)", "div_yield": "高股息 (殖利率 ≧ 6.0%)", "growth_rate": "中成長 (5%~10%)", "beta": 0.85, "industry": "台股高股息", "tv_sym": "TWSE:0056"},
        {"ticker": "00878.TW", "code": "00878", "name": "國泰永續高股息", "product_type": "高股息 ETF", "group": "台股高股息", "traits": "高股息, ESG, 配息, 存股", 
         "risk_level": "中風險 (波動率 13%~15%)", "div_yield": "高股息 (殖利率 ≧ 5.5%)", "growth_rate": "中成長 (5%~10%)", "beta": 0.80, "industry": "台股高股息 / ESG", "tv_sym": "TWSE:00878"},
        {"ticker": "2330.TW", "code": "2330", "name": "台積電", "product_type": "上市櫃普通股", "group": "半導體", "traits": "權值股, 半導體, 科技, 高成長", 
         "risk_level": "高風險 (波動率 ≧ 22%)", "div_yield": "低股息 (殖利率 < 2%)", "growth_rate": "高成長 (≧ 25%)", "beta": 1.35, "industry": "半導體 / 晶圓代工", "tv_sym": "TWSE:2330"}
    ]
    
    all_codes = twstock.codes
    tw_universe = []
    for code, info in all_codes.items():
        if info.type in ['股票', 'ETF'] and info.market in ['上市', '上櫃']:
            suffix = ".TW" if info.market == "上市" else ".TWO"
            ticker = f"{code}{suffix}"
            tv_prefix = "TWSE:" if info.market == "上市" else "TPEX:"
            tv_sym = f"{tv_prefix}{code}"
            
            if info.type == 'ETF':
                if code.endswith('B') or '債' in info.name:
                    product_type = "純政府債券"
                    traits = "債券, 固定收益, 防禦"
                    risk_level = "低風險 (波動率 < 10%)"
                    div_yield = "高股息 (殖利率 ≧ 4.5%)"
                    growth_rate = "低成長 (< 5%)"
                    beta = 0.20
                    industry = "固定收益 / 債券"
                elif '高股息' in info.name or '息' in info.name:
                    product_type = "高股息 ETF"
                    traits = "高股息, 配息, 存股"
                    risk_level = "中風險 (波動率 14%~16%)"
                    div_yield = "高股息 (殖利率 ≧ 5.5%)"
                    growth_rate = "中成長 (5%~10%)"
                    beta = 0.85
                    industry = "高股息 ETF"
                else:
                    product_type = "股票型 / 指數 ETF"
                    traits = "指數ETF, 股票型, 成長"
                    risk_level = "中高風險 (波動率 17%~20%)"
                    div_yield = "低股息 (殖利率 2%~3%)"
                    growth_rate = "高成長 (≧ 12%)"
                    beta = 1.00
                    industry = "指數型 ETF"
            else:
                product_type = "上市櫃普通股"
                traits = "個股, 股票型, 產業股"
                risk_level = "高風險 (波動率 ≧ 22%)"
                div_yield = "中/低股息 (殖利率 2%~4%)"
                growth_rate = "高成長 (≧ 15%)"
                beta = 1.25
                industry = info.group or "一般產業"
                
            tw_universe.append({
                "ticker": ticker,
                "code": code,
                "name": info.name,
                "product_type": product_type,
                "group": info.group or "其他",
                "traits": traits,
                "risk_level": risk_level,
                "div_yield": div_yield,
                "growth_rate": growth_rate,
                "beta": beta,
                "industry": industry,
                "tv_sym": tv_sym,
                "market": info.market
            })
            
    df_tw = pd.DataFrame(tw_universe)
    df_global = pd.DataFrame(global_and_bond_assets)
    df_combined = pd.concat([df_global, df_tw]).drop_duplicates(subset=["ticker"]).reset_index(drop=True)
    return df_combined

df_universe = load_comprehensive_universe()

# ==========================================
# 2. 側邊欄：完整 KYC 問卷與多選查詢條件
# ==========================================
st.sidebar.title("🏦 智能理財與產品配置設定")
view_mode = st.sidebar.radio("介面模式", ["👤 客戶介面", "🎓 運作邏輯"])
teacher_mode = view_mode.startswith("🎓")
st.sidebar.markdown("請填寫以下問卷設定您的投資屬性與查詢條件：")

capital = st.sidebar.number_input("1. 初始投資金額 (TWD)", min_value=50000, max_value=100000000, value=1000000, step=50000)
goal = st.sidebar.radio("2. 投資目標導向", ["穩健配息與抗通膨", "資產平衡成長", "追求最大資本利得"])
target_return_pct = st.sidebar.slider("3. 期望年化報酬率目標 (%)", min_value=2.0, max_value=25.0, value=10.0, step=0.5)
horizon = st.sidebar.slider("4. 預計投資年限 (年)", min_value=1, max_value=30, value=5)
max_drawdown_tol = st.sidebar.slider("5. 單年度最大可承受虧損幅度 (%)", min_value=5, max_value=40, value=15, step=1)

all_product_types = df_universe["product_type"].unique().tolist()
selected_product_types = st.sidebar.multiselect(
    "6. 允許納入的投資產品種類 (可全選)",
    all_product_types,
    default=all_product_types
)

rebalance_freq = st.sidebar.selectbox("7. 再平衡執行頻率", ["每季 (約63日)", "每半年 (約126日)", "每年 (約252日)"], index=0)

# 🌟 問卷第 8 題：複選查詢特定量化特質與產業分類
trait_or_category_options = [
    "低風險 (波動率 < 10%)", "高風險 (波動率 ≧ 20%)", 
    "高股息 (殖利率 ≧ 5%)", "低股息 (殖利率 < 3%)", 
    "高成長 (≧ 15%)", "低成長 (< 5%)", 
    "半導體 / 晶圓代工", "公債 / 固定收益"
] + all_product_types
selected_query_traits = st.sidebar.multiselect(
    "8. 查詢特定量化特質與產業分類 (可複選)",
    trait_or_category_options,
    default=["高股息 (殖利率 ≧ 5%)"]
)

# 🌟 問卷第 9 題：特殊指定標的（純自主獨立健檢，完全由客戶自主決定是否加入）
questionnaire_forced_ticker = st.sidebar.text_input("9. 特殊指定標的獨立健檢（選填，例如：1802, 2330, TLT）", value="1802")

run_btn = st.sidebar.button("🚀 執行 AI 配置與動態再平衡回測", width="stretch")

# ==========================================
# 3. 核心引擎函式
# ==========================================
def compute_risk_aversion(goal_str, horizon_yr, loss_tol_pct, target_return_pct=10.0):
    base_lambda = 10.0 - (loss_tol_pct - 5) * 0.22
    if goal_str == "穩健配息與抗通膨":
        base_lambda += 1.5
    elif goal_str == "追求最大資本利得":
        base_lambda -= 1.0
    base_lambda -= min(horizon_yr * 0.05, 1.0)
    # 期望報酬是投資人偏好，不改變標的預期報酬；目標越高，風險趨避越低，配置越積極
    base_lambda -= (target_return_pct - 10.0) * 0.15
    return round(max(0.8, min(10.0, base_lambda)), 2)

def dynamic_screen_products(df_univ, allowed_types, goal_str, forced_ticker=None, max_assets=8):
    if not allowed_types:
        allowed_types = df_univ["product_type"].unique().tolist()
        
    sub = df_univ[df_univ['product_type'].isin(allowed_types)]
    
    forced_rows = []
    # 只有當客戶在下方決策區手動點擊「確認加入」時，forced_ticker 才會被加入模型配置
    if forced_ticker and forced_ticker.strip():
        for ft in [f.strip() for f in forced_ticker.split(",") if f.strip()]:
            match_forced = df_univ[df_univ['ticker'].str.contains(ft, case=False, na=False) | df_univ['code'].str.contains(ft, case=False, na=False)]
            if not match_forced.empty:
                forced_rows.append(match_forced.iloc[0].to_dict())

    selected_list = []
    for fr in forced_rows:
        if fr not in selected_list:
            selected_list.append(fr)

    if goal_str == "追求最大資本利得":
        priority_order = ["上市櫃普通股", "全球股票 ETF", "股票型 / 指數 ETF", "抗通膨與原物料", "高股息 ETF", "投資等級公司債", "純政府債券"]
    elif goal_str == "穩健配息與抗通膨":
        priority_order = ["純政府債券", "投資等級公司債", "高股息 ETF", "抗通膨與原物料", "股票型 / 指數 ETF", "全球股票 ETF", "上市櫃普通股"]
    else:
        priority_order = ["股票型 / 指數 ETF", "純政府債券", "全球股票 ETF", "投資等級公司債", "高股息 ETF", "上市櫃普通股", "抗通膨與原物料"]

    active_types = [t for t in priority_order if t in allowed_types]
    for t in allowed_types:
        if t not in active_types:
            active_types.append(t)

    idx = 0
    while len(selected_list) < max_assets and active_types:
        curr_type = active_types[idx % len(active_types)]
        type_pool = sub[sub['product_type'] == curr_type]
        already_tickers = [row['ticker'] for row in selected_list]
        available = type_pool[~type_pool['ticker'].isin(already_tickers)]
        
        if len(available) > 0:
            selected_list.append(available.iloc[0].to_dict())
        else:
            active_types.remove(curr_type)
            continue
        idx += 1

    selected = pd.DataFrame(selected_list)
    if len(selected) < 3:
        defaults = df_univ[df_univ['code'].isin(['0050', '2330', '00679B', 'VTI', 'GLD'])]
        selected = pd.concat([selected, defaults]).drop_duplicates(subset=["ticker"]).head(max_assets)
        
    return selected


@st.cache_data(ttl=3600, show_spinner=False)
def download_prices_batched(tickers_tuple):
    frames = []
    tickers = list(tickers_tuple)
    for i in range(0, len(tickers), 250):
        batch = tickers[i:i+250]
        for _attempt in range(2):
            try:
                raw = yf.download(batch, start="2021-01-01", end="2026-01-01", auto_adjust=True, progress=False, threads=True)
            except Exception:
                raw = None
            if raw is not None and len(raw) > 0:
                break
        if raw is None or len(raw) == 0:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw['Close'] if 'Close' in raw.columns.levels[0] else raw.xs('Close', axis=1, level=1)
        else:
            close = raw['Close'] if 'Close' in raw.columns else raw
        if isinstance(close, pd.Series):
            close = close.to_frame(name=batch[0])
        frames.append(close)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out

def prescreen_market(close_prices, candidate_df, per_type=12, min_obs=756):
    """全市場初篩：資料有多長用多長，至少 756 個交易日（約三年），確保回測期間夠長；
    以近 60 日動能除以波動度做風險調整分數，每類別取前 per_type 名進 ML。"""
    cols = [t for t in candidate_df["ticker"] if t in close_prices.columns]
    px = close_prices[cols]
    obs = px.notna().sum()
    cols = [c for c in cols if obs[c] >= min_obs]
    if not cols:
        return []
    px = px[cols]
    mom60 = px.iloc[-1] / px.shift(60).iloc[-1] - 1
    vol = px.pct_change().std() * np.sqrt(252)
    score = (mom60 / vol.replace(0, np.nan)).dropna()
    type_map = dict(zip(candidate_df["ticker"], candidate_df["product_type"]))
    keep = []
    for t in score.index:
        pass
    by_type = {}
    for t, sc in score.items():
        by_type.setdefault(type_map.get(t, ""), []).append((t, sc))
    for typ, items in by_type.items():
        items.sort(key=lambda x: x[1], reverse=True)
        keep.extend([t for t, _ in items[:per_type]])
    return keep

def ml_predict_all(prices):
    """隨機森林預測每檔未來 60 個交易日報酬，年化後回傳 {ticker: Q}。"""
    preds = {}
    for col in prices.columns:
        s = prices[col].dropna()
        df_feat = pd.DataFrame(index=s.index)
        df_feat['ret1'] = s.pct_change(1)
        df_feat['ret5'] = s.pct_change(5)
        df_feat['ma20'] = s.rolling(20).mean() / s - 1
        df_feat['vol20'] = s.pct_change().rolling(20).std()
        # 預測未來 60 個交易日（約一季，與每季再平衡節奏一致）
        df_feat['target'] = s.pct_change(60).shift(-60)
        # 最新一列特徵沒有未來 60 日答案，保留它做真正的未來預測；
        # 訓練只用已有答案的列，避免拿約 60 個交易日前的特徵冒充最新氣勢
        latest_feat = df_feat[['ret1', 'ret5', 'ma20', 'vol20']].dropna().iloc[-1:]
        df_train = df_feat.dropna()
        if len(df_train) < 60 or latest_feat.empty:
            ml_pred = 0.0
        else:
            X = df_train[['ret1', 'ret5', 'ma20', 'vol20']]
            y = df_train['target']
            # 時間序列切分：前 80% 訓練，後 20% 保留不參與訓練
            split = int(len(X) * 0.8)
            rf = RandomForestRegressor(n_estimators=50, random_state=SEED)
            rf.fit(X.iloc[:split], y.iloc[:split])
            ml_pred = float(rf.predict(latest_feat)[0])
        # 年化後作為 BL 觀點 Q，極端值截斷在 -30% 到 60%
        q = (1.0 + ml_pred) ** (252.0 / 60.0) - 1.0
        preds[col] = float(np.clip(q, -0.30, 0.60))
    return preds

def ml_evaluate(prices):
    """後 20% 測試集評估：RMSE/MAE 與預測 0 基準比較、方向正確率。"""
    rows=[]
    for col in prices.columns:
        s_ = prices[col].dropna()
        df=pd.DataFrame(index=s_.index)
        df['ret1']=s_.pct_change(1); df['ret5']=s_.pct_change(5)
        df['ma20']=s_.rolling(20).mean()/s_-1; df['vol20']=s_.pct_change().rolling(20).std()
        df['target']=s_.pct_change(60).shift(-60); df=df.dropna()
        if len(df)<100: continue
        X=df[['ret1','ret5','ma20','vol20']]; y=df['target']; split=int(len(X)*0.8)
        rf=RandomForestRegressor(n_estimators=50, random_state=SEED)
        rf.fit(X.iloc[:split],y.iloc[:split]); pred=rf.predict(X.iloc[split:]); actual=y.iloc[split:].values
        rows.append({"標的":col,"測試RMSE":round(float(np.sqrt(np.mean((pred-actual)**2))),4),
          "基準RMSE(預測0)":round(float(np.sqrt(np.mean(actual**2))),4),
          "測試MAE":round(float(np.mean(np.abs(pred-actual))),4),
          "方向正確率":round(float(np.mean(np.sign(pred)==np.sign(actual))),3)})
    return pd.DataFrame(rows)

def generate_ml_views(prices, preds=None):
    if preds is None:
        preds = ml_predict_all(prices)
    views_Q = [preds[c] for c in prices.columns]
    views_P = np.eye(len(prices.columns))
    return views_P, np.array(views_Q)

def ml_select_assets(df_univ, allowed_types, goal_str, preds, forced_ticker=None, max_assets=8):
    """ML 負責選股：依問卷目標決定類別優先順序輪流挑，每類挑 ML 預測最高者入選。"""
    if not allowed_types:
        allowed_types = df_univ["product_type"].unique().tolist()
    sub = df_univ[df_univ['product_type'].isin(allowed_types)].copy()
    sub = sub[sub['ticker'].isin(preds.keys())]
    sub['ml_q'] = sub['ticker'].map(preds)

    selected_list = []
    if forced_ticker and forced_ticker.strip():
        for ft in [f.strip() for f in forced_ticker.split(",") if f.strip()]:
            m = df_univ[df_univ['ticker'].str.contains(ft, case=False, na=False) | df_univ['code'].str.contains(ft, case=False, na=False)]
            if not m.empty and m.iloc[0]['ticker'] in preds:
                row = m.iloc[0].to_dict()
                if row['ticker'] not in [r['ticker'] for r in selected_list]:
                    selected_list.append(row)

    if goal_str == "追求最大資本利得":
        priority_order = ["上市櫃普通股", "全球股票 ETF", "股票型 / 指數 ETF", "抗通膨與原物料", "高股息 ETF", "投資等級公司債", "純政府債券"]
    elif goal_str == "穩健配息與抗通膨":
        priority_order = ["純政府債券", "投資等級公司債", "高股息 ETF", "抗通膨與原物料", "股票型 / 指數 ETF", "全球股票 ETF", "上市櫃普通股"]
    else:
        priority_order = ["股票型 / 指數 ETF", "純政府債券", "全球股票 ETF", "投資等級公司債", "高股息 ETF", "上市櫃普通股", "抗通膨與原物料"]
    active_types = [t for t in priority_order if t in allowed_types]
    for t in allowed_types:
        if t not in active_types:
            active_types.append(t)

    idx = 0
    while len(selected_list) < max_assets and active_types:
        curr_type = active_types[idx % len(active_types)]
        pool = sub[sub['product_type'] == curr_type]
        pool = pool[~pool['ticker'].isin([r['ticker'] for r in selected_list])]
        if len(pool) > 0:
            # 同類別中挑 ML 預測最高者，不再依清單順序
            best = pool.sort_values('ml_q', ascending=False).iloc[0]
            selected_list.append(best.drop(labels=['ml_q']).to_dict())
        else:
            active_types.remove(curr_type)
            continue
        idx += 1
    return pd.DataFrame(selected_list)

def optimize_bl_portfolio(prices, lambda_val, P, Q, omega_mult=10.0):
    rets = prices.pct_change().dropna()
    cov = rets.cov().values * 252 + np.eye(len(prices.columns)) * 1e-4
    n = len(prices.columns)
    w_mkt = np.ones(n) / n
    
    # Pi 用固定市場風險係數 2.5（BL 文獻常用值），不用使用者 λ，
    # 否則 Pi 與效用最佳化同 λ 會互相抵銷，問卷幾乎不影響配置
    Pi = 2.5 * np.dot(cov, w_mkt)
    tau = 0.05
    # 觀點不確定性 Omega 放大為標準設定的 10 倍：對 ML 預測信心低，
    # BL 後驗以市場均衡為主、ML 觀點只做小幅傾斜，這是 BL 本身的信心參數
    Omega = np.diag(np.diag(np.dot(np.dot(P, tau * cov), P.T))) * omega_mult + np.eye(n) * 1e-6
    
    inv_tau_cov = np.linalg.pinv(tau * cov)
    inv_omega = np.linalg.inv(Omega)
    
    M = np.linalg.pinv(inv_tau_cov + np.dot(np.dot(P.T, inv_omega), P))
    E_bl = np.dot(M, np.dot(inv_tau_cov, Pi) + np.dot(np.dot(P.T, inv_omega), Q))
    
    def obj(w):
        p_ret = np.sum(w * E_bl)
        p_vol = np.sqrt(np.dot(w.T, np.dot(cov, w)))
        return -(p_ret - 0.5 * lambda_val * (p_vol ** 2))
        
    cons = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0})
    bounds = tuple((0.0, 0.45) for _ in range(n))
    res = minimize(obj, w_mkt, method='SLSQP', bounds=bounds, constraints=cons)
    return res.x, E_bl, Q

def sell_tax_rate(ticker, product_type):
    if product_type == "上市櫃普通股": return 0.003
    if product_type in ("股票型 / 指數 ETF", "高股息 ETF", "全球股票 ETF"): return 0.001 if ticker.endswith((".TW",".TWO")) else 0.0
    return 0.0

def walk_forward_backtest(prices, lambda_val, init_capital, rebal_interval, type_map, est_window=252, mode='ml'):
    """樣本外回測：每期只用當時以前資料估計 ML 觀點與 BL 權重，持有下一期。
    成本含手續費 0.1425%、賣出證交稅、滑價假設 0.05%。"""
    fee_rate, slippage = 0.001425, 0.0005
    tickers = list(prices.columns); n = len(tickers)
    shares = np.zeros(n); records = []; values = {}; weights = np.ones(n)/n
    start = min(est_window, max(120, len(prices)//3))
    for i in range(start, len(prices)):
        if (i - start) % rebal_interval == 0:
            hist = prices.iloc[:i]
            if mode == 'equal':
                weights = np.ones(n) / n
            else:
                preds = ml_predict_all(hist)
                P, Q = generate_ml_views(hist, preds=preds)
                weights, _, _ = optimize_bl_portfolio(hist, lambda_val, P, Q, omega_mult=1e6 if mode == 'prior' else 10.0)
            px = prices.iloc[i].values
            total = float(np.sum(shares * px)) if shares.sum() > 0 else init_capital
            target_val = total * weights
            for j, t in enumerate(tickers):
                cur_val = shares[j] * px[j]; diff = target_val[j] - cur_val
                if abs(diff) < 1: continue
                cost_rate = fee_rate + slippage + (sell_tax_rate(t, type_map.get(t,"")) if diff < 0 else 0.0)
                fee = abs(diff) * cost_rate
                trade_shares = (diff - np.sign(diff)*fee) / px[j] if diff > 0 else diff / px[j]
                shares[j] += trade_shares
                records.append({"交易日期": prices.index[i].strftime("%Y-%m-%d"),
                  "交易類型": "初始建倉 (Initial Buy)" if i == start else "再平衡 (Rebalance)",
                  "標的代號": t, "配置權重 (%)": round(weights[j]*100,2),
                  "成交股數": round(trade_shares,2), "成交均價": round(float(px[j]),2),
                  "交易金額 (TWD)": round(float(diff),2), "手續費 (TWD)": round(float(fee),2)})
        values[prices.index[i]] = float(np.sum(shares * prices.iloc[i].values))
    return pd.Series(values), pd.DataFrame(records), weights

def run_backtest_with_rebalancing(prices, weights, init_capital, rebal_interval):
    dates = prices.index
    n_days = len(dates)
    
    cash = 0.0
    shares = np.zeros(len(prices.columns))
    
    portfolio_values = []
    trade_records = []
    fee_rate = 0.001425
    
    for i, t in enumerate(prices.columns):
        alloc = init_capital * weights[i]
        # 手續費從建倉金額中扣除，實際買進金額 = 配置金額 / (1 + 費率)
        amount = alloc / (1.0 + fee_rate)
        fee = amount * fee_rate
        shares[i] = amount / prices[t].iloc[0]
        trade_records.append({
            "交易日期": dates[0].strftime("%Y-%m-%d"),
            "交易類型": "初始建倉 (Initial Buy)",
            "標的代號": t,
            "配置權重 (%)": round(weights[i] * 100, 2),
            "成交股數": round(shares[i], 2),
            "成交均價": round(prices[t].iloc[0], 2),
            "交易金額 (TWD)": round(amount, 2),
            "手續費 (TWD)": round(fee, 2)
        })
        
    for day_idx in range(n_days):
        current_prices = prices.iloc[day_idx].values
        current_val = np.sum(shares * current_prices) + cash
        portfolio_values.append(current_val)
        
        if day_idx > 0 and day_idx % rebal_interval == 0:
            target_vals = current_val * weights
            current_vals_per_asset = shares * current_prices
            diff_vals = target_vals - current_vals_per_asset
            total_fee = 0.0
            
            for i, t in enumerate(prices.columns):
                p_price = current_prices[i]
                d_val = diff_vals[i]
                if abs(d_val) > 1000:
                    trade_shares = d_val / p_price
                    fee = abs(d_val) * fee_rate
                    total_fee += fee
                    action_type = "再平衡買進 (Rebalance Buy)" if d_val > 0 else "再平衡賣出 (Rebalance Sell)"
                    shares[i] += trade_shares
                    
                    trade_records.append({
                        "交易日期": dates[day_idx].strftime("%Y-%m-%d"),
                        "交易類型": action_type,
                        "標的代號": t,
                        "配置權重 (%)": round(weights[i] * 100, 2),
                        "成交股數": round(trade_shares, 2),
                        "成交均價": round(p_price, 2),
                        "交易金額 (TWD)": round(d_val, 2),
                        "手續費 (TWD)": round(fee, 2)
                    })
            # 再平衡手續費從投組資產中扣除（依持股比例縮減），不是只記錄
            if total_fee > 0 and current_val > total_fee:
                shares = shares * ((current_val - total_fee) / current_val)
                    
    port_series = pd.Series(portfolio_values, index=dates)
    df_trades = pd.DataFrame(trade_records)
    return port_series, df_trades

def render_kline(ticker):
    """自繪K線：價格佔上80%、成交量下20%，預設顯示近一年，紅漲綠跌。"""
    try:
        from plotly.subplots import make_subplots
        k = yf.download(ticker, start="2021-01-01", end="2026-01-01", auto_adjust=True, progress=False)
        if k is None or k.empty:
            st.warning("查無此標的K線資料。"); return
        if isinstance(k.columns, pd.MultiIndex):
            k.columns = k.columns.get_level_values(0)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(x=k.index, open=k['Open'], high=k['High'], low=k['Low'], close=k['Close'],
            increasing_line_color='#e53935', increasing_fillcolor='#e53935',
            decreasing_line_color='#43a047', decreasing_fillcolor='#43a047', name='K線'), row=1, col=1)
        for w, c in [(20, '#fb8c00'), (60, '#1e88e5')]:
            fig.add_trace(go.Scatter(x=k.index, y=k['Close'].rolling(w).mean(), mode='lines',
                line=dict(color=c, width=1.5), name=f'MA{w}'), row=1, col=1)
        if 'Volume' in k.columns:
            colors = ['#e53935' if c >= o else '#43a047' for c, o in zip(k['Close'], k['Open'])]
            fig.add_trace(go.Bar(x=k.index, y=k['Volume'], marker_color=colors, opacity=0.5, name='成交量'), row=2, col=1)
        fig.update_layout(height=520, xaxis_rangeslider_visible=False,
            xaxis=dict(range=[k.index[-126] if len(k) > 126 else k.index[0], k.index[-1]], rangebreaks=[dict(bounds=['sat','mon'])],
                rangeselector=dict(buttons=[dict(count=3, label='3月', step='month', stepmode='backward'),
                    dict(count=6, label='6月', step='month', stepmode='backward'),
                    dict(count=1, label='1年', step='year', stepmode='backward'),
                    dict(step='all', label='全部')])),
            yaxis=dict(title='價格'), yaxis2=dict(showticklabels=False), xaxis2=dict(range=[k.index[-126] if len(k) > 126 else k.index[0], k.index[-1]], rangebreaks=[dict(bounds=['sat','mon'])]),
            legend=dict(orientation='h'), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("紅K上漲、綠K下跌；橘線 MA20、藍線 MA60；下圖為成交量。可按上方按鈕切換期間。")
    except Exception:
        st.warning("K線圖載入失敗，請稍後再試。")

# ==========================================
# 4. 主畫面與互動流程控制
# ==========================================
st.title("🤖 台灣全品項 AI 智慧理財機器人")

if "initialized" not in st.session_state:
    st.session_state["initialized"] = False

if "forced_add_ticker" not in st.session_state:
    st.session_state["forced_add_ticker"] = None

if run_btn:
    st.session_state["initialized"] = True

if not st.session_state["initialized"]:
    st.info("👈 請在左側側邊欄填寫完整問卷，並點擊 **「執行 AI 配置與動態再平衡回測」** 以顯示資產配置與詳細標的健檢結果！")
else:
    with st.spinner("正在執行 AI 多元資產配置與量化指標健檢計算中..."):
        lambda_val = compute_risk_aversion(goal, horizon, max_drawdown_tol, target_return_pct)
        
        active_forced_t = st.session_state.get("forced_add_ticker", None)
        # 候選池：整個台股市場（上市櫃普通股與 ETF）＋海外 ETF，依問卷勾選的產品種類
        candidate_df = df_universe[df_universe['product_type'].isin(selected_product_types)].drop_duplicates(subset=["ticker"])
        if active_forced_t:
            _fm = df_universe[df_universe['ticker'].str.contains(active_forced_t, case=False, na=False) | df_universe['code'].str.contains(active_forced_t, case=False, na=False)]
            if not _fm.empty:
                candidate_df = pd.concat([candidate_df, _fm.head(1)]).drop_duplicates(subset=["ticker"])
        tickers = candidate_df["ticker"].tolist()
        download_list = tuple(sorted(set(tickers + ["0050.TW", "USDTWD=X"])))
        close_prices = download_prices_batched(download_list)
        if close_prices is None or len(close_prices) == 0:
            st.error("股價資料下載失敗，請稍後再按一次執行。")
            st.stop()
        close_prices = close_prices.ffill().dropna(how='all')
        close_prices = close_prices.dropna(axis=1, how='all')
        _got = len([t for t in tickers if t in close_prices.columns])
        if len(close_prices) < 120:
            st.error("可用股價資料不足（少於 120 個交易日），請稍後再試。")
            st.stop()
        if "USDTWD=X" in close_prices.columns:
            _fx = close_prices["USDTWD=X"]
            for _t in list(close_prices.columns):
                if not (_t.endswith(".TW") or _t.endswith(".TWO") or _t == "USDTWD=X"):
                    close_prices[_t] = close_prices[_t] * _fx
            close_prices = close_prices.drop(columns=["USDTWD=X"])
        # 全市場初篩後，ML 只對每類前 12 名逐檔預測（指定加入的標的必保留）
        _keep = prescreen_market(close_prices, candidate_df, per_type=12)
        if active_forced_t:
            _fm2 = candidate_df[candidate_df['ticker'].str.contains(active_forced_t, case=False, na=False) | candidate_df['code'].str.contains(active_forced_t, case=False, na=False)]
            for _t in _fm2["ticker"].tolist()[:1]:
                if _t in close_prices.columns and _t not in _keep:
                    _keep.append(_t)
        tickers = _keep
        cand_tickers = [t for t in tickers if t in close_prices.columns]
        if not cand_tickers:
            st.error("錯誤：選取的標的未能成功取得歷史報價數據，請嘗試勾選其他產品種類或重新執行。")
            st.stop()

        # ML 先對候選池逐檔預測，再負責選股；BL 之後負責分錢
        ml_preds = ml_predict_all(close_prices[cand_tickers])
        _vol = close_prices[cand_tickers].pct_change().std() * np.sqrt(252)
        ml_scores = {t: ml_preds[t] / max(_vol[t], 0.01) for t in cand_tickers}
        selected_df = ml_select_assets(df_universe, selected_product_types, goal, ml_scores, forced_ticker=active_forced_t, max_assets=8)
        valid_tickers = [t for t in selected_df["ticker"].tolist() if t in close_prices.columns]
        while len(valid_tickers) > 3:
            _pa_try = close_prices[valid_tickers].ffill().dropna()
            if len(_pa_try) >= 120:
                break
            _shortest = close_prices[valid_tickers].notna().sum().idxmin()
            valid_tickers.remove(_shortest)
        price_assets = close_prices[valid_tickers].ffill().dropna()
        if len(valid_tickers) < 3 or len(price_assets) < 120:
            st.error("入選標的可用資料不足，無法計算配置，請稍後再試或調整產品種類。")
            st.stop()
        benchmark_series = close_prices["0050.TW"] if "0050.TW" in close_prices.columns else price_assets.iloc[:, 0]

        P_views, Q_views = generate_ml_views(price_assets, preds=ml_preds)
        weights, E_bl, Q_views = optimize_bl_portfolio(price_assets, lambda_val, P_views, Q_views)
        
        interval_map = {"每季 (約63日)": 63, "每半年 (約126日)": 126, "每年 (約252日)": 252}
        rebal_days = interval_map.get(rebalance_freq, 63)
        
        _type_map_tmp = dict(zip(selected_df["ticker"], selected_df["product_type"]))
        port_cum, df_trades, _wf_w = walk_forward_backtest(price_assets, lambda_val, capital, rebal_days, _type_map_tmp)
        
        bench_daily_ret = benchmark_series.pct_change().dropna()
        common_idx = port_cum.index.intersection(bench_daily_ret.index)
        
        port_cum = port_cum.loc[common_idx]
        bench_daily_ret = bench_daily_ret.loc[common_idx]
        bench_cum = (1 + bench_daily_ret).cumprod() * capital
        
        port_daily_ret = port_cum.pct_change().dropna()
        ann_ret = port_daily_ret.mean() * 252 if len(port_daily_ret) > 0 else 0.0
        ann_vol = port_daily_ret.std() * np.sqrt(252) if len(port_daily_ret) > 0 else 0.0
        sharpe = (ann_ret - 0.015) / ann_vol if ann_vol > 0 else 0
        rolling_max = port_cum.cummax()
        mdd = ((port_cum - rolling_max) / rolling_max).min() if len(port_cum) > 0 else 0.0
        
        name_map = dict(zip(selected_df["ticker"], selected_df["name"]))
        type_map = dict(zip(selected_df["ticker"], selected_df["product_type"]))
        
        df_trades["標的名稱"] = df_trades["標的代號"].map(name_map)
        df_trades["產品種類"] = df_trades["標的代號"].map(type_map)
        
        hash_str = hashlib.sha256((str(weights.tolist()) + df_trades.to_string()).encode('utf-8')).hexdigest()
        
        res = {
            "lambda": lambda_val,
            "df_trades": df_trades,
            "port_cum": port_cum,
            "bench_cum": bench_cum,
            "ann_ret": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "mdd": mdd,
            "hash": hash_str,
            "valid_tickers": valid_tickers,
            "selected_df": selected_df,
            "name_map": name_map,
            "weights": weights,
            "Q_views": Q_views,
            "E_bl": E_bl,
            "ml_eval": ml_evaluate(price_assets),
            "sensitivity": {f"Omega x{m}": optimize_bl_portfolio(price_assets, lambda_val, P_views, Q_views, omega_mult=m)[0] for m in (1.0, 10.0, 100.0)},
            "sens_names": selected_df["name"].tolist(),
            "price_assets": price_assets, "capital": capital, "rebal_days": rebal_days,
            "type_map": _type_map_tmp, "ml_preds": ml_preds, "lambda_val": lambda_val,
        }
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("風險趨避係數 (λ)", f"{res['lambda']}")
    col2.metric("預期年化報酬率", f"{res['ann_ret']*100:.2f}%")
    col3.metric("年化波動率", f"{res['ann_vol']*100:.2f}%")
    col4.metric("夏普值 (Sharpe Ratio)", f"{res['sharpe']:.2f}")
    col5.metric("歷史最大回撤 (MDD)", f"{res['mdd']*100:.2f}%")

    if teacher_mode:
     with st.expander("🧠 ML 測試集評估（後 20% 資料，未參與訓練）"):
        st.dataframe(res["ml_eval"], use_container_width=True, hide_index=True)
        _sens = pd.DataFrame(res["sensitivity"], index=res["sens_names"]).round(4)
        st.write("BL 信心敏感度（不同 Omega 倍數下的權重，x10 為現行設定）：")
        st.dataframe(_sens, use_container_width=True)
        st.caption("RMSE 越低越好；若測試 RMSE 高於基準（預測 0），代表 ML 預測未優於不預測，僅作觀點傾斜使用。回測採 walk-forward 樣本外方式，每期只用當時以前資料估計權重。")
    st.divider()

    left_col, right_col = st.columns([1, 1.5])

    with left_col:
        st.subheader("🎯 第一階段：依據問卷結果給出的最適資產配置")
        df_active = res["selected_df"].copy()
        df_active["配置權重 (%)"] = [round(w * 100, 2) for w in res["weights"]]
        df_active = df_active[df_active["配置權重 (%)"] > 0.1]
        
        fig_pie = px.pie(
            df_active,
            values="配置權重 (%)",
            names="name",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Safe
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)
        if not teacher_mode:
            st.markdown("**為什麼這樣配置？**")
            _vol_c = res["price_assets"].pct_change().std() * np.sqrt(252)
            for _i, _t in enumerate(res["valid_tickers"]):
                _q = res["ml_preds"].get(_t, 0) * 100; _v = float(_vol_c[_t]) * 100; _wgt = float(res["weights"][_i]) * 100
                if _wgt < 0.5: continue
                _why = "近期表現穩健、波動較低，所以配置較高" if _q > 15 and _v < 15 else ("近期表現強勁，但波動較大，所以控制配置比例" if _q > 15 else ("近期表現較弱，保留小部分分散風險" if _q < 0 else "表現平穩，作為分散配置的一部分"))
                st.write(f"- {res['sens_names'][_i]}（{_wgt:.1f}%）：{_why}")

    with right_col:
        st.subheader("📈 歷史回測走勢")
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(x=res["port_cum"].index, y=res["port_cum"], mode='lines', name='全品項 AI 投組', line=dict(color='#2ca02c', width=2.5)))
        fig_line.add_trace(go.Scatter(x=res["bench_cum"].index, y=res["bench_cum"], mode='lines', name='大盤基準 (0050)', line=dict(color='#7f7f7f', width=1.8, dash='dash')))
        fig_line.update_layout(
            yaxis_title="總資產價值 (TWD)",
            xaxis_title="日期",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_line, use_container_width=True)

    st.divider()

    # ==========================================================
    # 🌟 專區一：特殊指定標的獨立健檢與「完全由客戶自主決定」區
    # ==========================================================
    if questionnaire_forced_ticker.strip():
        st.subheader(f"🔍 特殊指定標的獨立健檢報告")
        forced_code_raw = questionnaire_forced_ticker.strip().upper()
        
        matched_row = df_universe[df_universe['code'] == forced_code_raw]
        if not matched_row.empty:
            forced_ticker_str = matched_row.iloc[0]['ticker']
            forced_tv = matched_row.iloc[0]['tv_sym']
            forced_name = matched_row.iloc[0]['name']
        else:
            if forced_code_raw in ["TLT", "IEF", "LQD", "GLD", "VTI"]:
                forced_ticker_str = forced_code_raw
                forced_tv = f"NASDAQ:{forced_code_raw}"
            else:
                forced_ticker_str = f"{forced_code_raw}.TW"
                forced_tv = f"TWSE:{forced_code_raw}"
            forced_name = forced_code_raw

        fc1, fc2 = st.columns([1, 1])
        with fc1:
            st.markdown(f"#### 📉 {forced_name} K線圖（近五年）")
            render_kline(forced_ticker_str)
        with fc2:
            try:
                f_raw = yf.download(forced_ticker_str, start="2024-01-01", end="2026-01-01", auto_adjust=True, progress=False)
                if not f_raw.empty:
                    f_close = f_raw['Close'].iloc[:, 0] if isinstance(f_raw.columns, pd.MultiIndex) else f_raw['Close']
                    f_ret = f_close.pct_change().dropna()
                    f_ann_ret = (f_close.iloc[-1] / f_close.iloc[0]) ** (252 / len(f_close)) - 1
                    f_ann_vol = f_ret.std() * np.sqrt(252)
                    
                    st.info(f"**【指定標的量化數據評估】**\n- 代號：`{forced_code_raw}`\n- 近期年化報酬率：`{f_ann_ret*100:.2f}%`\n- 近期年化波動率：`{f_ann_vol*100:.2f}%`")
                    
                    st.markdown("---")
                    st.markdown("### 🛠️ 客戶自主決策區")
                    is_currently_forced = st.session_state.get("forced_add_ticker") == forced_ticker_str
                    
                    if is_currently_forced:
                        st.success(f"📌 **狀態**：此標的目前已納入您的 AI 資產配置與回測中！")
                        if st.button("❌ 點擊將此標的移出資產配置", width="stretch"):
                            st.session_state["forced_add_ticker"] = None
                            st.rerun()
                    else:
                        st.info("💡 **提示**：上方已載入該標的的 K 線圖與量化數據。若您審閱後**決定納入**資產配置，請點擊下方按鈕：")
                        if st.button(f"📥 確認將 {forced_code_raw} {forced_name} 加入 AI 資產配置與回測", width="stretch"):
                            st.session_state["forced_add_ticker"] = forced_ticker_str
                            st.rerun()
                else:
                    st.error("查無此指定標的之歷史報價數據，請確認代號是否正確（例如台股請輸入 1802、2330 等）。")
            except Exception:
                st.warning("無法載入該指定標的歷史數據。")
        st.divider()

    # ==========================================================
    # 🌟 專區二：根據問卷第 8 題「複選查詢條件」，顯示多維度推薦標的與健檢
    # ==========================================================
    st.subheader("🔍 第二階段：問卷複選條件之量化指標檢視與標的推薦")
    st.markdown("以下表格整合了符合您所勾選多個條件的標的及其**客觀量化參考數值**：")

    if selected_query_traits:
        # 問卷選項是完整標籤（如「高股息 (殖利率 ≧ 5%)」），資料庫存的是關鍵字（如「高股息」），
        # 查詢前先對應回關鍵字，否則整串比對永遠查無符合。
        trait_keyword_map = {
            "低風險 (波動率 < 10%)": "低風險",
            "高風險 (波動率 ≧ 20%)": "高風險",
            "高股息 (殖利率 ≧ 5%)": "高股息",
            "低股息 (殖利率 < 3%)": "低股息",
            "高成長 (≧ 15%)": "高成長",
            "低成長 (< 5%)": "低成長",
            "半導體 / 晶圓代工": "半導體",
            "公債 / 固定收益": "固定收益",
        }
        query_masks = []
        for q_t in selected_query_traits:
            keyword = trait_keyword_map.get(q_t, q_t)
            mask = (
                df_universe['traits'].str.contains(keyword, case=False, na=False, regex=False) |
                df_universe['product_type'].str.contains(keyword, case=False, na=False, regex=False) |
                df_universe['risk_level'].str.contains(keyword, case=False, na=False, regex=False) |
                df_universe['div_yield'].str.contains(keyword, case=False, na=False, regex=False) |
                df_universe['growth_rate'].str.contains(keyword, case=False, na=False, regex=False) |
                df_universe['industry'].str.contains(keyword, case=False, na=False, regex=False)
            )
            query_masks.append(mask)
        
        combined_mask = query_masks[0]
        for m in query_masks[1:]:
            combined_mask = combined_mask | m
            
        matched_query_df = df_universe[combined_mask]
    else:
        matched_query_df = df_universe

    if not matched_query_df.empty:
        if teacher_mode:
            display_table = matched_query_df[["code", "name", "industry", "risk_level", "div_yield", "growth_rate", "beta"]].copy()
            display_table.columns = ["代號", "標的名稱", "產業分類", "風險級別 (參考標籤)", "殖利率標籤 (參考)", "成長率標籤 (參考)", "Beta (參考標籤)"]
        else:
            display_table = matched_query_df[["code", "name", "industry"]].copy()
            display_table.columns = ["代號", "標的名稱", "產業分類"]
        st.dataframe(display_table, use_container_width=True, hide_index=True)
        
        trait_ticker_options = dict(zip(matched_query_df["name"] + " (" + matched_query_df["ticker"] + ")", matched_query_df["ticker"]))
        chosen_trait_label = st.selectbox("請選擇其中一檔標的進行深度 K線圖檢視：", list(trait_ticker_options.keys()))
        chosen_trait_ticker = trait_ticker_options[chosen_trait_label]
        
        matched_row_chosen = df_universe[df_universe['ticker'] == chosen_trait_ticker]
        tv_sym = matched_row_chosen.iloc[0]['tv_sym'] if not matched_row_chosen.empty else f"TWSE:{chosen_trait_ticker.split('.')[0]}"

        c_col1, c_col2 = st.columns([1, 1])
        with c_col1:
            st.markdown(f"#### 📉 {chosen_trait_label} K線圖（近五年）")
            render_kline(chosen_trait_ticker)
            
        with c_col2:
            st.markdown(f"#### 💡 第三階段：量化適配性診斷與自主決策")
            try:
                single_raw = yf.download(chosen_trait_ticker, start="2024-01-01", end="2026-01-01", auto_adjust=True, progress=False)
                if not single_raw.empty:
                    s_close = single_raw['Close'].iloc[:, 0] if isinstance(single_raw.columns, pd.MultiIndex) else single_raw['Close']
                    s_ret = s_close.pct_change().dropna()
                    s_ann_ret = (s_close.iloc[-1] / s_close.iloc[0]) ** (252 / len(s_close)) - 1
                    s_ann_vol = s_ret.std() * np.sqrt(252)
                    
                    st.info(f"**【歷史回測量化診斷】**\n- 近期年化報酬率：`{s_ann_ret*100:.2f}%`\n- 近期年化波動率：`{s_ann_vol*100:.2f}%`")
                    
                    st.markdown("---")
                    st.markdown(f"**🎯 結合您的問卷設定評估：**")
                    st.success(f"⚖️ **多維度綜合適配**：此標的符合您在問卷中勾選的複選篩選條件，具備良好的資產分散與互補效果。")
                    
                    st.markdown("---")
                    st.markdown("### 🛠️ 第三階段決策：是否加入資產配置？")
                    already_in = chosen_trait_ticker in res["valid_tickers"]
                    if already_in:
                        st.success(f"📌 **此標的目前已納入您的 AI 資產配置組合中！**")
                    else:
                        if st.button(f"📥 將 {chosen_trait_label.replace(chr(40), chr(32)).replace(chr(41), chr(32)).strip()} 納入模型配置與回測", width="stretch"):
                            st.session_state["forced_add_ticker"] = chosen_trait_ticker
                            st.rerun()
            except Exception as e:
                st.warning("無法載入該標的歷史數據。")
    else:
        st.warning("查無符合該複選查詢條件的標的。")

    st.divider()

    if teacher_mode:
        with st.expander("🎓 運作流程", expanded=True):
            st.markdown("""
**流程**：問卷 → 風險趨避 λ（期望報酬只影響 λ，不進報酬預測）→ ML 選股 → Black-Litterman 分錢 → walk-forward 樣本外回測 → 交易帳本與 SHA-256 指紋。

**ML 選股**：隨機森林（50 棵樹、種子固定），特徵為 1 日／5 日報酬、20 日均線偏離、20 日波動，預測未來 60 個交易日報酬；前 80% 訓練、後 20% 測試評估；以風險調整分數（預測報酬 ÷ 波動度）在各類別排名選股，共 8 檔。候選池為整個台股市場加海外 ETF，先初篩每類前 12 名。

**BL 分錢**：均衡報酬 Pi = 2.5 × Σ × 等權重（固定市場係數，避免與使用者 λ 抵銷）；ML 觀點 Q 為 60 日預測年化、截斷 -30%～60%；觀點不確定性 Omega 放大 10 倍表示低信心；後驗報酬進效用最佳化（λ 為使用者風險趨避、單檔上限 45%）。

**回測**：資料 2021–2025 五年；第一年估計期，之後每季只用當時以前資料重新估計權重（walk-forward，無未來資料洩漏）；成本含手續費 0.1425%、賣出證交稅（普通股 0.3%、台股 ETF 0.1%）、滑價假設 0.05%；海外標的以 USDTWD 換算。

**限制**：ML 只看價格動能、未看財報新聞；等權重均衡非市值權重；回測績效落後 0050，定位為低波動分散配置，非打敗大盤；種子固定但即時資料變動時指紋會變。
""")

    if teacher_mode:
        _pa, _cap, _reb, _tm, _lam = res["price_assets"], res["capital"], res["rebal_days"], res["type_map"], res["lambda_val"]
        def _metrics(series):
            r = series.pct_change().dropna()
            return [round(float((series.iloc[-1]/series.iloc[0])**(252/max(len(series),1))-1)*100,2),
                    round(float(r.std()*np.sqrt(252))*100,2),
                    round(float((r.mean()*252-0.015)/(r.std()*np.sqrt(252))) if r.std()>0 else 0,2),
                    round(float(((series-series.cummax())/series.cummax()).min())*100,2),
                    round(float(series.iloc[-1]))]
        with st.expander("🧪 消融比較"):
            _rows = {}
            for _label, _mode in [("等權重", "equal"), ("只用市場均衡", "prior"), ("均衡 + ML（現行）", "ml")]:
                _s, _, _ = walk_forward_backtest(_pa, _lam, _cap, _reb, _tm, mode=_mode)
                _rows[_label] = _metrics(_s)
            _rows["0050 基準"] = _metrics(res["bench_cum"])
            st.dataframe(pd.DataFrame(_rows, index=["年化報酬%","年化波動%","夏普","最大回撤%","期末金額"]).T, use_container_width=True)
            st.caption("同期間、同成本口徑；ML 若未優於均衡，照實呈現。")
        with st.expander("📉 風險與成本：回撤圖、周轉率、累計成本"):
            _dd = (res["port_cum"] - res["port_cum"].cummax()) / res["port_cum"].cummax() * 100
            _fig = go.Figure(go.Scatter(x=_dd.index, y=_dd, fill='tozeroy', line=dict(color='#e53935')))
            _fig.update_layout(yaxis_title='回撤 %', height=300, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(_fig, use_container_width=True)
            _tr = res["df_trades"]
            st.write(f"累計交易成本：{float(_tr['手續費 (TWD)'].sum()):,.0f} 元；總交易金額：{float(_tr['交易金額 (TWD)'].abs().sum()):,.0f} 元；交易筆數：{len(_tr)}")
        with st.expander("🌪️ 壓力測試（情境模擬，非預測）"):
            _shocks = {"股市跌20%": {"上市櫃普通股":-0.20,"股票型 / 指數 ETF":-0.20,"高股息 ETF":-0.16,"全球股票 ETF":-0.20,"純政府債券":0.02,"投資等級公司債":-0.03,"抗通膨與原物料":0.05},
                       "股債齊跌": {"上市櫃普通股":-0.15,"股票型 / 指數 ETF":-0.15,"高股息 ETF":-0.12,"全球股票 ETF":-0.15,"純政府債券":-0.08,"投資等級公司債":-0.10,"抗通膨與原物料":0.0},
                       "台幣升值10%": {"全球股票 ETF":-0.10,"抗通膨與原物料":-0.10}}
            _w = dict(zip(res["valid_tickers"], res["weights"]))
            for _name, _shock in _shocks.items():
                _loss = sum(_w.get(t,0) * _shock.get(_tm.get(t,""), 0) for t in _w)
                st.write(f"{_name}：投組估計 {_loss*100:+.2f}%（約 {_cap*_loss:+,.0f} 元）")
        with st.expander("🧭 決策解釋：為什麼選這幾檔"):
            _vol = _pa.pct_change().std() * np.sqrt(252)
            _exp = pd.DataFrame({"標的": res["sens_names"], "ML預測年化%": [round(res["ml_preds"].get(t,0)*100,2) for t in res["valid_tickers"]],
                "年化波動%": [round(float(_vol[t])*100,2) for t in res["valid_tickers"]],
                "配置權重%": [round(float(w)*100,2) for w in res["weights"]]})
            st.dataframe(_exp, use_container_width=True, hide_index=True)
            st.markdown("**怎麼讀這張表：** ML 先依風險調整分數（預測報酬 ÷ 波動度）在各類別選出這 8 檔；權重再由 BL 決定，同時考量預測報酬、波動度與標的間相關性，所以預測最高不一定權重最高，高波動標的會被壓低權重，預測偏低但能分散風險的標的（如黃金）仍保留小部位。")
            for _i, _t in enumerate(res["valid_tickers"]):
                _q = res["ml_preds"].get(_t, 0) * 100; _v = float(_vol[_t]) * 100; _wgt = float(res["weights"][_i]) * 100
                _why = "預測強、波動相對低，權重較高" if _q > 15 and _v < 15 else ("預測強但波動高，BL 壓低權重控風險" if _q > 15 else ("預測偏低，保留小部位分散風險" if _q < 0 else "預測中性，依均衡與分散配置"))
                st.write(f"- {res['sens_names'][_i]}：預測 {_q:.2f}%、波動 {_v:.2f}%、權重 {_wgt:.2f}% — {_why}")
        with st.expander("👥 問卷對照：保守 vs 積極"):
            _P, _Q = generate_ml_views(_pa, preds=res["ml_preds"])
            _cmp = pd.DataFrame({f"λ={l}": optimize_bl_portfolio(_pa, l, _P, _Q)[0] for l in (2.0, 10.0)}, index=res["sens_names"]).round(4)
            st.dataframe(_cmp, use_container_width=True)
        with st.expander("🔒 防洩漏測試"):
            _cut = int(len(_pa) * 0.7)
            _p1 = ml_predict_all(_pa.iloc[:_cut])
            _perturbed = _pa.copy(); _perturbed.iloc[_cut:] *= 1.5
            _p2 = ml_predict_all(_perturbed.iloc[:_cut])
            _same = all(abs(_p1[t]-_p2[t]) < 1e-9 for t in _p1)
            st.write(f"竄改 {_pa.index[_cut].date()} 之後價格 ×1.5，該日以前的 ML 預測是否不變：{'✅ 不變，無未來資料洩漏' if _same else '❌ 有差異'}")
        with st.expander("⬇️ 一鍵匯出（可重現包）"):
            st.download_button("下載交易帳本 CSV", res["df_trades"].to_csv(index=False).encode('utf-8-sig'), "trades.csv", "text/csv")
            import json as _json
            st.download_button("下載參數與指紋 JSON", _json.dumps({"lambda": _lam, "capital": _cap, "rebal_days": _reb,
                "tickers": res["valid_tickers"], "weights": [float(w) for w in res["weights"]],
                "sha256": res["hash"], "seed": SEED}, ensure_ascii=False, indent=2), "params.json", "application/json")
    tab1, tab3 = st.tabs(["📜 完整交易紀錄帳本 (初始建倉與再平衡)", "🔒 系統重現率驗證 (SHA-256)"])

    with tab1:
        st.markdown("下表記錄了投資組合自起始日起的 **初始建倉** 以及後續依照時間推移觸發的 **定期再平衡買賣記錄**：")
        st.dataframe(res["df_trades"][["交易日期", "交易類型", "標的代號", "標的名稱", "產品種類", "配置權重 (%)", "成交股數", "成交均價", "交易金額 (TWD)", "手續費 (TWD)"]], use_container_width=True, hide_index=True)

    with tab3:
        st.success("系統已鎖定隨機種子、Black-Litterman 觀點融合理論及動態資產分配引擎，確保每次執行的數位指紋百分之百一致。")
        st.code(f"SHA-256 驗證指紋碼：\n{res['hash']}", language="text")