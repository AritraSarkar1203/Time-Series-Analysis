import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Page Config
st.set_page_config(page_title='AI Stock Dashboard', layout='wide')

# --- Top header with lightweight styling ---
st.markdown("""
<style>
.title-row{display:flex;align-items:center;gap:16px}
.brand{font-size:26px;font-weight:700}
.kpi{background:#f6f9fc;padding:12px;border-radius:8px;text-align:center}
.small{color:gray;font-size:12px}
</style>
""", unsafe_allow_html=True)

col1, col2 = st.columns([3,1])
with col1:
    st.markdown('<div class="title-row"><div class="brand">AI Stock Forecast Dashboard</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown('')


@st.cache_data
def load_forecast(path='data/forecast.csv'):
    df = pd.read_csv(path)
    # ensure Date parsed
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    # melt forecasts into long format
    value_cols = [c for c in df.columns if c != 'Date']
    long = df.melt(id_vars='Date', value_vars=value_cols, var_name='series', value_name='value')
    # parse series like 'RELIANCE.NS_ARIMA_Forecast'
    parts = long['series'].str.rsplit('_', n=2, expand=True)
    # when rsplit yields fewer parts, fill with NaN
    parts.columns = ['ticker', 'model', 'suffix']
    long = pd.concat([long, parts], axis=1)
    # normalize model names
    long['model'] = long['model'].str.upper().replace({'ARIMA': 'ARIMA', 'LSTM': 'LSTM'})
    long = long.drop(columns=['series', 'suffix'])
    return df, long


@st.cache_data
def load_correlation(path='data/correlation.csv'):
    # Try reading with default header first
    try:
        corr = pd.read_csv(path, index_col=0)
    except Exception:
        corr = pd.read_csv(path, header=None)

    # Coerce values to numeric where possible
    corr = corr.apply(pd.to_numeric, errors='coerce')
    # Drop rows/cols that are all NaN
    corr = corr.dropna(axis=0, how='all').dropna(axis=1, how='all')
    # If not square, try to keep intersection of indexes and columns
    if corr.shape[0] != corr.shape[1]:
        common = list(set(corr.index).intersection(set(corr.columns)))
        common.sort()
        if len(common) > 0:
            corr = corr.loc[common, common]
    return corr


@st.cache_data
def load_volatility(path='data/volatility.csv'):
    df = pd.read_csv(path, header=0)
    # Ensure first column is Date-like
    first_col = df.columns[0]
    df = df.rename(columns={first_col: 'Date'})
    # Drop rows where Date is missing or equals 'Ticker' header
    df = df[~df['Date'].isin([np.nan, '', 'Ticker'])]
    # Try parsing dates (many are dd-mm-YYYY)
    df['Date_parsed'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    # If parsing fails for most, try month-first
    if df['Date_parsed'].isna().sum() > (len(df) // 2):
        df['Date_parsed'] = pd.to_datetime(df['Date'], dayfirst=False, errors='coerce')
    df = df.drop(columns=['Date']).rename(columns={'Date_parsed': 'Date'})
    df = df.set_index('Date')
    # Convert remaining columns to numeric
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.sort_index()
    return df


try:
    forecast_df, forecast_long = load_forecast('data/forecast.csv')
except Exception as e:
    st.error(f'Failed to load forecast data: {e}')
    raise

try:
    corr = load_correlation('data/correlation.csv')
except Exception as e:
    st.error(f'Failed to load correlation data: {e}')
    corr = pd.DataFrame()

try:
    vol = load_volatility('data/volatility.csv')
except Exception as e:
    st.error(f'Failed to load volatility data: {e}')
    vol = pd.DataFrame()

# Sidebar controls
st.sidebar.header('Controls')
try:
    tickers = sorted(forecast_long['ticker'].dropna().unique())
except Exception:
    tickers = []

if not tickers:
    st.sidebar.error('No tickers found in forecast data')
    st.stop()

selected_ticker = st.sidebar.selectbox('Ticker', tickers)
models = st.sidebar.multiselect('Model(s)', options=sorted(forecast_long['model'].dropna().unique()), default=['ARIMA', 'LSTM'])

# date range based on forecast
min_date = forecast_long['Date'].min()
max_date = forecast_long['Date'].max()
if pd.isna(min_date) or pd.isna(max_date):
    date_range = st.sidebar.date_input('Date range')
else:
    date_range = st.sidebar.date_input('Date range', value=(min_date.date(), max_date.date()))

st.sidebar.markdown('---')
st.sidebar.write('Data sources: forecast.csv, correlation.csv, volatility.csv')

# Filter forecast_long
fl = forecast_long[forecast_long['ticker'] == selected_ticker]
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    fl = fl[(fl['Date'] >= start) & (fl['Date'] <= end)]

st.header(f'Forecasts for {selected_ticker}')
# KPI: latest forecast values for selected ticker
latest = fl.sort_values('Date').groupby('model').last()['value'] if not fl.empty else None
kpicol1, kpicol2, kpicol3 = st.columns(3)
if latest is not None and not latest.empty:
    with kpicol1:
        v = latest.get('ARIMA', np.nan)
        st.markdown(f"<div class='kpi'><div style='font-size:18px;font-weight:700'>{v:,.2f}</div><div class='small'>ARIMA (latest)</div></div>", unsafe_allow_html=True)
    with kpicol2:
        v = latest.get('LSTM', np.nan)
        st.markdown(f"<div class='kpi'><div style='font-size:18px;font-weight:700'>{v:,.2f}</div><div class='small'>LSTM (latest)</div></div>", unsafe_allow_html=True)
    with kpicol3:
        # simple diff between models
        try:
            diff = latest.get('LSTM', np.nan) - latest.get('ARIMA', np.nan)
        except Exception:
            diff = np.nan
        st.markdown(f"<div class='kpi'><div style='font-size:18px;font-weight:700'>{diff:,.2f}</div><div class='small'>LSTM - ARIMA</div></div>", unsafe_allow_html=True)
else:
    kpicol1.write('No KPI data')
if fl.empty:
    st.warning('No forecast data for the selected ticker / date range.')
else:
    plot_df = fl[fl['model'].isin(models)]
    if plot_df.empty:
        st.warning('No data for the chosen model(s).')
    else:
        fig = px.line(plot_df, x='Date', y='value', color='model', markers=True,
                      labels={'value': 'Price', 'model': 'Model'}, title=f'{selected_ticker} - Forecasts')
        fig.update_layout(legend=dict(title='Model', orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
        st.plotly_chart(fig, use_container_width=True)
        # download button for the plotted data
        csv = plot_df.sort_values('Date').to_csv(index=False).encode('utf-8')
        st.download_button('Download forecasts (CSV)', data=csv, file_name=f'{selected_ticker}_forecasts.csv', mime='text/csv')
        with st.expander('Show raw forecast table'):
            st.dataframe(plot_df.sort_values('Date').reset_index(drop=True))

st.markdown('---')

st.header('Correlation Heatmap')
if corr.empty:
    st.warning('Correlation data not available or could not be parsed.')
else:
    # clamp and annotate
    tickers_corr = corr.index.astype(str).tolist()
    fig_corr = px.imshow(corr.values, x=tickers_corr, y=tickers_corr, color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                        labels=dict(x='Ticker', y='Ticker', color='Correlation'), title='Ticker Correlation')
    fig_corr.update_layout(margin=dict(l=20,r=20,t=40,b=20))
    st.plotly_chart(fig_corr, use_container_width=True)
    # allow export
    st.download_button('Download correlation (CSV)', data=corr.to_csv().encode('utf-8'), file_name='correlation.csv', mime='text/csv')
    with st.expander('Show correlation matrix'):
        st.dataframe(corr)

st.markdown('---')

# -----------------------------
# Portfolio allocation & strategy
# -----------------------------
st.header('Portfolio Allocation & Strategy')

# simple sector mapping for known tickers (editable)
sector_map = {
    'RELIANCE.NS': 'Energy',
    'HDFCBANK.NS': 'Financials',
    'TCS.NS': 'Information Technology',
    'SUNPHARMA.NS': 'Healthcare',
    'HINDUNILVR.NS': 'Consumer Staples',
    'MARUTI.NS': 'Consumer Discretionary'
}

# available tickers (from forecast)
all_tickers = sorted(forecast_long['ticker'].dropna().unique())

st.markdown('Adjust portfolio weights and inspect allocation. We compute a portfolio-level forecast by weighting each ticker forecast using the selected model.')

with st.form('weights_form'):
    cols = st.columns(len(all_tickers))
    weights = {}
    for i, t in enumerate(all_tickers):
        with cols[i]:
            weights[t] = st.number_input(label=t, min_value=0.0, max_value=1.0, value=round(1.0/len(all_tickers), 3), step=0.01, key=f'w_{t}')
    submitted = st.form_submit_button('Apply weights')

if not submitted:
    # use defaults (equal weights)
    weights = {t: round(1.0/len(all_tickers), 3) for t in all_tickers}

# normalize weights to sum to 1 if their sum > 0
totw = sum(weights.values())
if totw > 0:
    weights = {k: v/totw for k, v in weights.items()}

# show allocation charts
alloc_df = pd.DataFrame({'ticker': list(weights.keys()), 'weight': list(weights.values())})
alloc_df['sector'] = alloc_df['ticker'].map(sector_map).fillna('Other')

col_a, col_b = st.columns([1,1])
with col_a:
    fig_alloc = px.pie(alloc_df, names='ticker', values='weight', title='Portfolio Allocation (by weight)')
    st.plotly_chart(fig_alloc, use_container_width=True)
with col_b:
    fig_alloc_bar = px.bar(alloc_df.sort_values('weight', ascending=False), x='ticker', y='weight', color='sector', title='Allocation by Ticker (bar)')
    st.plotly_chart(fig_alloc_bar, use_container_width=True)

# Choose model to aggregate for portfolio forecast
selected_model_for_portfolio = st.selectbox('Model to aggregate (portfolio forecast)', options=sorted(forecast_long['model'].dropna().unique()), index=0)

# Build portfolio forecast series
pf = forecast_long[(forecast_long['model'] == selected_model_for_portfolio) & (forecast_long['ticker'].isin(all_tickers))]
if not pf.empty:
    # pivot to wide: Date x ticker
    pf_wide = pf.pivot(index='Date', columns='ticker', values='value')
    # align to selected tickers
    pf_wide = pf_wide.reindex(columns=all_tickers)
    # multiply by weights
    weight_series = pd.Series(weights)
    # fill missing with NaN then treat as zero contribution
    pf_wide = pf_wide.fillna(0)
    portfolio_series = (pf_wide * weight_series).sum(axis=1)
    # show portfolio forecast plot
    fig_pf = px.line(x=portfolio_series.index, y=portfolio_series.values, labels={'x': 'Date', 'y': 'Portfolio Forecast'}, title=f'Portfolio Forecast ({selected_model_for_portfolio})')
    st.plotly_chart(fig_pf, use_container_width=True)
    # show expected numeric KPIs
    latest_pf = portfolio_series.sort_index().iloc[-1]
    st.metric('Portfolio expected (latest)', f'{latest_pf:,.2f}')
    # downloadable CSV
    out_df = pd.DataFrame({'Date': portfolio_series.index, 'portfolio_forecast': portfolio_series.values})
    st.download_button('Download portfolio forecast', data=out_df.to_csv(index=False).encode('utf-8'), file_name='portfolio_forecast.csv', mime='text/csv')
else:
    st.info('Not enough forecast data to compute portfolio forecast for the selected model.')

st.markdown('---')

st.header('Volatility Trend')
if vol.empty:
    st.warning('Volatility data not available or could not be parsed.')
else:
    vol_tickers = vol.columns.tolist()
    sel_vol = st.multiselect('Tickers (volatility)', options=vol_tickers, default=vol_tickers[:3])
    if sel_vol:
        vol_plot = vol[sel_vol].copy()
        vol_plot = vol_plot.dropna(how='all')
        # use Plotly for interactive line
        fig_vol = go.Figure()
        for c in vol_plot.columns:
            fig_vol.add_trace(go.Scatter(x=vol_plot.index, y=vol_plot[c], mode='lines', name=c))
        fig_vol.update_layout(title='Volatility over time', xaxis_title='Date', yaxis_title='Volatility', legend=dict(orientation='h', y=1.02))
        st.plotly_chart(fig_vol, use_container_width=True)
        st.download_button('Download volatility (CSV)', data=vol_plot.reset_index().to_csv(index=False).encode('utf-8'), file_name='volatility.csv', mime='text/csv')
        with st.expander('Show volatility table'):
            st.dataframe(vol_plot.head(100))
