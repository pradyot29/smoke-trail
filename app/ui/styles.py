import streamlit as st

FLAME_LOGO = """<svg viewBox="0 0 64 64" aria-hidden="true" class="brand-logo">
<defs><linearGradient id="smoke-brand-icon" x1="0" y1="1" x2="1" y2="0">
<stop stop-color="#ffb26c"/><stop offset=".53" stop-color="#ff776d"/>
<stop offset="1" stop-color="#b69bff"/></linearGradient></defs>
<path d="M25 59c-9 0-16-6-16-15 0-6 4-11 9-15-1 5 1 7 4 9 2-7 8-11 7-20 8 6 13 14 13 23 0 10-7 18-17 18Z" fill="url(#smoke-brand-icon)"/>
<path d="M25 57c-4 0-7-3-7-7 0-3 4-7 8-11 0 4 6 7 6 11 0 4-3 7-7 7Z" fill="#ffe0b6"/>
<path d="M30 19c0-5 5-8 11-8h9c4 0 6-2 6-5M39 24h10c5 0 7-2 7-5" fill="none" stroke="url(#smoke-brand-icon)" stroke-width="3.3" stroke-linecap="round"/>
</svg>"""

SKYLINE = """<svg class="skyline" viewBox="0 0 700 126" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
<path fill="currentColor" d="M0 126V96h19V79h19v17h19V66h7V54h4v12h6v30h17V84h16V68h13v16h20V62h12v-9h15v9h12v34h24V71h15V61h11v10h18v25h14V73h23V62h7V45h9V35h42v10h9v17h7v11h22v23h23V80h10V60h20v20h10v16h22V79h12V65h9v14h12v17h22V55h6V38h4V21h4v17h6v17h6v41h18V83h12V67h14v16h13v13h17V68h14V55h5V43h5v12h5v13h14v28h21V82h20v14h22V76h14V59h13v17h16v20h24V75h14v21h25V79h14v17h25v30z"/>
<path fill="#14212e" d="M311 126V81a13 13 0 0 1 26 0v45z"/></svg>"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {--ink:#f4f7fb;--muted:#b4c3d5;--border:#daeaff26;--glass:#88a7c217;--gap:24px;}
.stApp {background:radial-gradient(ellipse at 80% 0%,#203143 0,transparent 42%),
linear-gradient(158deg,#0c1320,#121e2c 65%,#101923);color:var(--ink);}
.stApp,.stApp :where(h1,h2,h3,h4,p,button,label,span,div) {font-family:Inter,system-ui,sans-serif;}
.block-container {width:100%;max-width:1400px;box-sizing:border-box;margin-inline:auto;padding:1.1rem 24px 3rem;}
[data-testid="stHeader"] {background:transparent;pointer-events:none;}
[data-testid="stHeader"] button {pointer-events:auto;}
[data-testid="stToolbar"],[data-testid="stDecoration"],footer {display:none!important;}
[data-testid="stSidebar"] {background:#121d2b;}
.stMainBlockContainer [data-testid="stVerticalBlock"] {min-width:0;}
.st-key-brand-header [data-testid="stHorizontalBlock"] {
display:grid;grid-template-columns:minmax(0,1fr) 38px;gap:12px;align-items:center;}
.st-key-brand-header [data-testid="stColumn"] {width:100%!important;min-width:0;}
.brand {box-sizing:border-box;width:100%;display:flex;justify-content:space-between;align-items:center;gap:12px;padding-bottom:16px;}
.brand-name {display:flex;align-items:center;gap:10px;min-width:0;}
.brand-logo {width:46px;height:46px;flex:0 0 auto;}
.brand h1 {font-weight:800;font-size:clamp(1.55rem,3.3vw,2.2rem);line-height:1.12;
letter-spacing:-.025em;margin:0;padding:0;background:linear-gradient(94deg,#ffb371,#ff736f 52%,#bba0ff);
background-clip:text;color:transparent;white-space:nowrap;}
.brand p {color:#b8c7dc;font-size:.87rem;margin:.25rem 0 0;line-height:1.25;overflow-wrap:break-word;}
.brand-live {min-width:0;flex:0 0 auto;color:#dbf5e8;text-align:right;font-size:.78rem;font-weight:700;}
.brand-live span,.brand-live small {display:block;}
.brand-live small {color:var(--muted);font-weight:500;margin-top:.15rem;}
.st-key-refresh-icon [data-testid="stBaseButton-secondary"] {
width:38px;height:38px;min-height:38px;border-radius:50%;padding:0;background:#243246;border-color:#526780;}
.st-key-refresh-icon p {font-size:1.25rem;}
.stTabs [data-baseweb="tab-list"] {display:flex;flex-wrap:wrap;gap:.2rem .65rem;}
.stTabs [role="tab"] {white-space:normal;}
.st-key-live-hero-shell,.st-key-replay-hero-shell,.glass,.weather,.brief,.journey,.hour-card,.detail-card {
box-sizing:border-box;width:100%;min-width:0;max-width:100%;border:1px solid var(--border);
border-radius:20px;background:var(--glass);box-shadow:0 12px 32px #03081245;backdrop-filter:blur(12px);}
.st-key-live-hero-shell,.st-key-replay-hero-shell {
position:relative;isolation:isolate;overflow:hidden;padding:28px;--accent:#aabccc;
background:radial-gradient(ellipse at 5% 0%,color-mix(in srgb,var(--accent) 28%,transparent),transparent 75%),
linear-gradient(125deg,#1d2b3b 40%,#263851);border-color:color-mix(in srgb,var(--accent) 45%,#52657a);
box-shadow:0 12px 45px color-mix(in srgb,var(--accent) 16%,#050a12);}
.st-key-live-hero-shell [data-testid="stButtonGroup"],.st-key-replay-hero-shell [data-testid="stButtonGroup"] {
max-width:100%;position:relative;z-index:2;}
[class*="hero-shell"] [data-testid="stButtonGroup"]>div {flex-flow:row nowrap;gap:5px;}
[class*="hero-shell"] [data-testid="stElementContainer"]:has(.smoke-hero) {position:static;}
.st-key-live-hero-shell [data-testid="stButtonGroup"] button,.st-key-replay-hero-shell [data-testid="stButtonGroup"] button {
border-radius:999px;min-height:32px;padding:.24rem .72rem;}
.smoke-hero {display:grid;grid-template-columns:minmax(0,65fr) minmax(0,35fr);gap:var(--gap);align-items:center;
width:100%;box-sizing:border-box;}
.smoke-hero>* {min-width:0;}
.smoke-hero h2 {font-size:clamp(1.6rem,2.6vw,2.6rem);font-weight:700;line-height:1.2;
letter-spacing:normal;margin:0 0 16px;color:#fff;padding:0;overflow-wrap:anywhere;}
.hero-meta,.subtle,.weather-label,.hint {color:var(--muted);font-size:.83rem;}
.hero-meta {margin-bottom:.4rem;}
.live-dot {display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:.2rem;background:#66edaa;
box-shadow:0 0 0 4px #66edaa32;animation:livePulse 2.3s infinite;}
@keyframes livePulse {50% {box-shadow:0 0 0 8px #66edaa00;}}
.hero-copy,.weather {position:relative;z-index:1;min-width:0;}
.aqi-value {font-size:clamp(2rem,4.5vw,3.5rem);line-height:1;font-weight:800;}
.aqi-block {display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;}
.skyline {position:absolute;z-index:0;bottom:0;left:0;width:100%;height:100px;color:#c0d9ed;opacity:.13;pointer-events:none;}
.weather {padding:.8rem 1rem;background:#c1d9fa19;min-width:0;}
.weather-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 16px;margin-top:.5rem;}
.weather-grid>div {min-width:0;}
.weather-grid strong {display:block;font-size:.96rem;overflow-wrap:anywhere;}
.face {position:absolute;top:16px;right:28px;z-index:3;border:1px solid var(--accent);
display:grid;place-items:center;width:56px;height:56px;box-sizing:border-box;border-radius:50%;
color:#fff;font-size:1.2rem;background:#162433;pointer-events:none;}
.wind-arrow {display:inline-block;transform:rotate(var(--angle));color:#a3dfff;margin-right:.3rem;}
.pill {--pill:#aabccc;display:inline-flex;align-items:center;gap:.32rem;padding:.17rem .52rem;
background:color-mix(in srgb,var(--pill) 18%,#172435);border:1px solid color-mix(in srgb,var(--pill) 60%,#334c63);
border-radius:999px;color:#fff;font-size:.72rem;max-width:100%;white-space:normal;overflow-wrap:anywhere;}
.dot {width:.46rem;height:.46rem;border-radius:50%;background:var(--pill);flex:0 0 .46rem;}
.brief,.journey {padding:16px 20px;margin:0;}
.brief p {margin:.22rem 0;}
.advice {border-left:3px solid var(--accent);padding:.35rem .85rem;color:#edf2f8;margin:.65rem 0 0;}
.journey-grid {display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2fr) minmax(0,1fr);
gap:var(--gap);align-items:center;}
.journey-end:last-child {text-align:right;}
.journey-end strong,.journey-center strong {display:block;}
.journey-center {text-align:center;}
.smoke-path {width:100%;height:44px;color:#f8bf7d;}
.smoke-path path {stroke-dasharray:8 8;animation:drift 3s linear infinite;}
@keyframes drift {to {stroke-dashoffset:-32;}}
.hour-strip,.detail-grid {width:100%;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,146px),1fr));
grid-auto-rows:1fr;gap:var(--gap);padding:0;}
.hour-card {padding:12px;min-height:112px;}
.hour-card:hover,.detail-card:hover {transform:translateY(-2px);border-top-color:#88abc4;}
.hour-card,.detail-card {transition:transform .18s,border-color .18s;}
.hour-card strong {display:block;margin:.32rem 0;}
.hour-tag {font-size:.72rem;color:#dce8f9;}
.detail-grid {grid-template-columns:repeat(auto-fit,minmax(min(100%,167px),1fr));margin-top:var(--gap);}
.detail-card {padding:.8rem 1rem;border-left:3px solid var(--edge);}
.detail-value {display:block;font-weight:750;font-size:1.4rem;line-height:1.25;}
[data-testid="stHorizontalBlock"]:has(.station-rank) {gap:var(--gap);}
[data-testid="stHorizontalBlock"]:has(.station-rank)>[data-testid="stColumn"] {min-width:0;}
.station-rank {margin:.2rem 0;padding:0;list-style:none;display:grid;gap:.36rem;}
.station-rank li {display:grid;grid-template-columns:1rem minmax(0,1fr) minmax(0,auto);gap:.4rem;align-items:center;
padding:.34rem 0;border-bottom:1px solid #344659;font-size:.83rem;}
.station-name {min-width:0;overflow-wrap:anywhere;display:block;}
.stPlotlyChart,.stDeckGlJsonChart {min-width:0;max-width:100%;}
@media(max-width:899px) {
.smoke-hero {grid-template-columns:minmax(0,1fr);}
[data-testid="stHorizontalBlock"]:has(.station-rank) {flex-direction:column;}
[data-testid="stHorizontalBlock"]:has(.station-rank)>[data-testid="stColumn"] {width:100%!important;flex:1 1 auto!important;}
}
@media(max-width:540px) {
.block-container {padding-top:.8rem;}
.brand-logo {width:32px;height:32px;}
.brand-name {gap:7px;}
.brand p,.brand-live small {font-size:.73rem;}
.brand-live {font-size:.7rem;}
.journey-grid {grid-template-columns:minmax(0,1fr);text-align:center;}
.journey-end:last-child {text-align:center;}
.station-rank li {grid-template-columns:1.2rem minmax(0,1fr) auto;}
.hour-strip,.detail-grid {grid-template-columns:repeat(2,minmax(0,1fr));}
}
@media(prefers-reduced-motion:reduce) {.live-dot,.smoke-path path {animation:none;}.hour-card,.detail-card {transition:none;}}
</style>
"""

def install():
    st.markdown(CSS,unsafe_allow_html=True)
