import streamlit as st
import pandas as pd
from model.preprocess import prepare_input
from model.predict import inference, load_model, load_metrics

st.set_page_config(
    page_title="AutoVal AI | Car Price Prediction",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 16px; }
.stApp {
    background: radial-gradient(circle at top right, rgba(14,165,233,0.16), transparent 36%),
                linear-gradient(135deg, #090e1a 0%, #0f172a 55%, #111827 100%);
    color: #f1f5f9;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.1rem; padding-bottom: 3.5rem; max-width: 1460px; }

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
.animate { animation: fadeInUp 0.5s ease-out forwards; }

.hero-box {
    border-radius: 26px;
    overflow: hidden;
    background: linear-gradient(115deg, rgba(9,14,26,0.94), rgba(14,165,233,0.25)),
                url('https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=1600&q=80') center/cover;
    padding: 3.4rem 3rem;
    border: 1px solid rgba(148, 163, 184, 0.22);
    box-shadow: 0 24px 55px rgba(0, 0, 0, 0.5);
    margin-bottom: 1.6rem;
}
.hero-badge {
    display: inline-block;
    padding: 0.4rem 1rem;
    border-radius: 999px;
    background: rgba(14, 165, 233, 0.22);
    border: 1px solid rgba(56, 189, 248, 0.5);
    color: #7dd3fc;
    font-size: 0.88rem;
    font-weight: 700;
    margin-bottom: 0.9rem;
}
.hero-title { font-size: 3.2rem; font-weight: 800; color: #fff; margin: 0 0 0.6rem 0; line-height: 1.1; }
.hero-sub { color: #cbd5e1; font-size: 1.15rem; max-width: 760px; margin: 0; line-height: 1.6; }

.metric-card {
    background: rgba(30, 41, 59, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 20px;
    padding: 1.35rem 1.5rem;
}
.metric-label { font-size: 0.9rem; color: #94a3b8; font-weight: 600; }
.metric-value { font-size: 1.85rem; font-weight: 800; color: #38bdf8; margin-top: 0.2rem; }

.glass-card {
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 24px;
    padding: 1.9rem;
    margin-bottom: 1.3rem;
}
.result-card {
    background: linear-gradient(145deg, rgba(14,165,233,0.22), rgba(15,23,42,0.95));
    border: 1px solid rgba(56, 189, 248, 0.55);
    border-radius: 24px;
    padding: 2.1rem;
    text-align: center;
    animation: fadeInUp 0.45s ease-out;
}
.price-text { font-size: 3.4rem; font-weight: 800; color: #38bdf8; margin: 0.35rem 0; }
.range-pill {
    display: inline-block;
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.3);
    padding: 0.45rem 1.2rem;
    border-radius: 999px;
    color: #e2e8f0;
    font-size: 0.96rem;
}

div[data-testid="stRadio"] > div[role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.6rem;
    background: rgba(15, 23, 42, 0.85);
    padding: 0.5rem;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    margin-bottom: 1.6rem;
}
div[data-testid="stRadio"] label {
    padding: 0.55rem 1.4rem !important;
    border-radius: 999px !important;
    margin: 0 !important;
}
div[data-testid="stRadio"] label > div:first-child { display: none !important; }

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #0284c7, #0ea5e9);
    color: white;
    font-weight: 700;
    font-size: 1.06rem;
    border: none;
    border-radius: 14px;
    padding: 0.85rem 1.4rem;
}
.spec-tag {
    display: inline-block;
    background: rgba(51, 65, 85, 0.8);
    color: #f1f5f9;
    padding: 0.42rem 0.88rem;
    border-radius: 12px;
    font-size: 0.92rem;
    margin: 0.22rem;
}
</style>
""", unsafe_allow_html=True)

BRANDS = ["Toyota", "BMW", "Mercedes-Benz", "Audi", "Hyundai", "Kia", "Honda", "Ford", "Nissan", "Volkswagen"]
EGP_RATE = 50.0  # Display conversion rate for quick local reference

def fmt_price(usd_val, currency):
    if currency == "EGP":
        return f"EGP {usd_val * EGP_RATE:,.0f}"
    return f"${usd_val:,.0f}"

def calc_condition_score(car_age, mileage):
    score = 100 - (car_age * 4.2) - (mileage / 6000)
    return int(max(20, min(99, round(score))))

def calc_confidence(car_age, mileage, brand):
    conf = 94 - max(0, car_age - 12) * 1.2 - max(0, mileage - 180000) / 15000
    if brand in {"Mercedes-Benz", "BMW", "Audi"}:
        conf -= 2.0
    return int(max(68, min(96, round(conf))))

metrics_data = load_metrics()
best_model_name = metrics_data["best_model"] if metrics_data else "Heuristic Fallback"
best_r2 = "N/A"
if metrics_data:
    for m in metrics_data["models"]:
        if m["Model"] == best_model_name:
            best_r2 = f"{m['R2']:.3f}"

st.markdown("""
<div class="hero-box animate">
    <div class="hero-badge">AI/ML FINAL PROJECT • AUTO VALUATION SUITE</div>
    <h1 class="hero-title">AutoVal Car Price Predictor</h1>
    <p class="hero-sub">
        End-to-end vehicle valuation suite with Scikit-learn pipeline deployment,
        multi-model benchmarking, condition scoring, depreciation projections, and currency conversion.
    </p>
</div>
""", unsafe_allow_html=True)

model_status = "Live (.pkl)" if load_model() else "Demo Mode"
top_cols = st.columns([4, 1.2])
with top_cols[1]:
    currency = st.selectbox("Currency", ["USD", "EGP"], label_visibility="collapsed")

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="metric-card animate"><div class="metric-label">Model Status</div><div class="metric-value">{model_status}</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="metric-card animate"><div class="metric-label">Active Pipeline</div><div class="metric-value">{best_model_name.split()[0]}</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="metric-card animate"><div class="metric-label">Test R² Score</div><div class="metric-value">{best_r2}</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown('<div class="metric-card animate"><div class="metric-label">Currency</div><div class="metric-value">' + currency + '</div></div>', unsafe_allow_html=True)

st.write("")
page = st.radio(
    "Navigation",
    ["⚡ Predict Price", "⚖️ Compare Cars", "📊 Data Insights", "🧩 About & Benchmarks"],
    horizontal=True,
    label_visibility="collapsed"
)

if page == "⚡ Predict Price":
    col_in, col_out = st.columns([1.12, 1.08], gap="large")
    with col_in:
        st.markdown('<div class="glass-card animate">', unsafe_allow_html=True)
        st.markdown("## Vehicle Specifications")
        c1, c2 = st.columns(2)
        with c1:
            brand = st.selectbox("Brand", BRANDS)
            year = st.slider("Model Year", 2005, 2026, 2022)
            fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric"])
        with c2:
            transmission = st.selectbox("Transmission", ["Automatic", "Manual"])
            mileage = st.number_input("Mileage (km)", min_value=0, max_value=400000, value=45000, step=2500)
            engine_size = st.slider("Engine Size (L)", 1.0, 5.0, 2.0, 0.1)
        seats = st.select_slider("Number of Seats", options=[2, 4, 5, 7, 8], value=5)
        uploaded_img = st.file_uploader("Upload Car Photo (Optional)", type=["png", "jpg", "jpeg"])
        predict_btn = st.button("Estimate Market Price")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_out:
        if predict_btn:
            df_input, car_age = prepare_input(brand, year, mileage, fuel_type, transmission, engine_size, seats)
            price = inference(df_input)
            score = calc_condition_score(car_age, mileage)
            conf = calc_confidence(car_age, mileage, brand)

            st.markdown(f"""
            <div class="result-card">
                <div style="color:#94a3b8; font-size:0.92rem; font-weight:700; letter-spacing:1px;">ESTIMATED MARKET VALUE</div>
                <div class="price-text">{fmt_price(price, currency)}</div>
                <div class="range-pill">Fair Range: <b>{fmt_price(price*0.92, currency)}</b> — <b>{fmt_price(price*1.08, currency)}</b></div>
                <hr style="border-color:rgba(148,163,184,0.22); margin:1.2rem 0;">
                <div style="text-align:left;">
                    <span class="spec-tag">🏷️ {brand}</span>
                    <span class="spec-tag">📅 {year} ({car_age} yrs)</span>
                    <span class="spec-tag">🛣️ {mileage:,} km</span>
                    <span class="spec-tag">⛽ {fuel_type}</span>
                    <span class="spec-tag">⚙️ {transmission}</span>
                    <span class="spec-tag">🔧 {engine_size}L • {seats} Seats</span>
                    <span class="spec-tag">⭐ Condition: {score}/100</span>
                    <span class="spec-tag">🎯 Confidence: {conf}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")
            p1, p3, p5 = st.columns(3)
            p1.metric("In 1 Year", fmt_price(max(2500, price * 0.90), currency), "-10%")
            p3.metric("In 3 Years", fmt_price(max(2500, price * 0.74), currency), "-26%")
            p5.metric("In 5 Years", fmt_price(max(2500, price * 0.60), currency), "-40%")

            st.markdown("### Estimated Value Drivers (Relative Impact)")
            drivers = pd.DataFrame({
                "Factor": ["Brand Tier", "Car Age", "Mileage", "Powertrain & Gear"],
                "Impact Index": [
                    38 if brand in {"Mercedes-Benz", "BMW", "Audi"} else 24,
                    min(45, car_age * 3 + 10),
                    min(40, int(mileage / 6000) + 8),
                    28 if fuel_type in {"Electric", "Hybrid"} else 16,
                ]
            }).set_index("Factor")
            st.bar_chart(drivers, color="#0ea5e9")

            report_txt = (
                f"AutoVal AI Valuation Report\n"
                f"Model: {best_model_name}\n"
                f"Vehicle: {brand} {year} (Age: {car_age} yrs)\n"
                f"Mileage: {mileage} km | Fuel: {fuel_type} | Transmission: {transmission}\n"
                f"Engine: {engine_size}L | Seats: {seats}\n"
                f"Condition Score: {score}/100 | Confidence: {conf}%\n"
                f"Estimated Value: {fmt_price(price, currency)} "
                f"(Range: {fmt_price(price*0.92, currency)} - {fmt_price(price*1.08, currency)})\n"
            )
            st.download_button("Download Valuation Report (.txt)", report_txt, file_name=f"{brand}_{year}_valuation.txt")

            if uploaded_img is not None:
                st.write("")
                st.image(uploaded_img, caption=f"{brand} {year}", use_container_width=True)
        else:
            st.markdown("""
            <div class="glass-card animate" style="text-align:center; padding:3rem 2rem;">
                <img src="https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?auto=format&fit=crop&w=1200&q=80"
                     style="width:100%; border-radius:18px; margin-bottom:1.3rem; opacity:0.92;">
                <h2 style="margin-bottom:0.5rem;">Ready for Live Valuation</h2>
                <p style="color:#94a3b8; font-size:1.03rem;">
                    Configure vehicle specs on the left and click <b>Estimate Market Price</b> for valuation,
                    condition score, confidence level, depreciation forecast, and report export.
                </p>
            </div>
            """, unsafe_allow_html=True)

elif page == "⚖️ Compare Cars":
    st.markdown('<div class="glass-card animate">', unsafe_allow_html=True)
    st.markdown("## Side-by-Side Vehicle Comparison")
    c_a, c_b = st.columns(2, gap="large")
    with c_a:
        st.markdown("### Car A")
        b_a = st.selectbox("Brand A", BRANDS, index=0)
        y_a = st.slider("Year A", 2005, 2026, 2022, key="ya")
        m_a = st.number_input("Mileage A (km)", 0, 400000, 45000, 5000, key="ma")
        f_a = st.selectbox("Fuel A", ["Petrol", "Diesel", "Hybrid", "Electric"], key="fa")
        t_a = st.selectbox("Transmission A", ["Automatic", "Manual"], key="ta")
        e_a = st.slider("Engine A (L)", 1.0, 5.0, 1.8, 0.1, key="ea")
        s_a = st.select_slider("Seats A", [2, 4, 5, 7, 8], 5, key="sa")
    with c_b:
        st.markdown("### Car B")
        b_b = st.selectbox("Brand B", BRANDS, index=1)
        y_b = st.slider("Year B", 2005, 2026, 2020, key="yb")
        m_b = st.number_input("Mileage B (km)", 0, 400000, 75000, 5000, key="mb")
        f_b = st.selectbox("Fuel B", ["Petrol", "Diesel", "Hybrid", "Electric"], key="fb")
        t_b = st.selectbox("Transmission B", ["Automatic", "Manual"], key="tb")
        e_b = st.slider("Engine B (L)", 1.0, 5.0, 2.0, 0.1, key="eb")
        s_b = st.select_slider("Seats B", [2, 4, 5, 7, 8], 5, key="sb")

    if st.button("Compare Vehicles"):
        df_a, age_a = prepare_input(b_a, y_a, m_a, f_a, t_a, e_a, s_a)
        df_b, age_b = prepare_input(b_b, y_b, m_b, f_b, t_b, e_b, s_b)
        price_a = inference(df_a)
        price_b = inference(df_b)
        diff = abs(price_a - price_b)
        cheaper = "Car A" if price_a < price_b else "Car B"

        r1, r2, r3 = st.columns(3)
        r1.metric(f"Car A ({b_a} {y_a})", fmt_price(price_a, currency), f"Condition {calc_condition_score(age_a, m_a)}/100")
        r2.metric(f"Car B ({b_b} {y_b})", fmt_price(price_b, currency), f"Condition {calc_condition_score(age_b, m_b)}/100")
        r3.metric("Price Difference", fmt_price(diff, currency), f"{cheaper} is lower")
    st.markdown('</div>', unsafe_allow_html=True)

elif page == "📊 Data Insights":
    st.markdown('<div class="glass-card animate">', unsafe_allow_html=True)
    st.markdown("## Market Trends & Reference Benchmarks")
    mult = EGP_RATE if currency == "EGP" else 1.0
    label_c = "EGP" if currency == "EGP" else "$"
    sample_brands = pd.DataFrame({
        "Brand": BRANDS,
        f"Avg Price ({label_c})": [v * mult for v in [20500, 35500, 39200, 33800, 16900, 16200, 19800, 18700, 17600, 21900]]
    }).set_index("Brand")
    age_trend = pd.DataFrame({
        "Car Age (Years)": [1, 2, 3, 5, 7, 10, 12, 15],
        f"Avg Value ({label_c})": [v * mult for v in [31000, 28500, 26000, 21500, 17800, 13200, 10500, 7400]]
    }).set_index("Car Age (Years)")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("### Average Price by Brand")
        st.bar_chart(sample_brands, color="#0ea5e9")
    with g2:
        st.markdown("### Depreciation vs. Car Age")
        st.line_chart(age_trend, color="#38bdf8")

    st.dataframe(sample_brands.reset_index(), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown('<div class="glass-card animate">', unsafe_allow_html=True)
    st.markdown("## Model Benchmarks & Architecture")
    if metrics_data:
        st.success(f"Selected Production Pipeline: **{best_model_name}**")
        st.dataframe(pd.DataFrame(metrics_data["models"]), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python train_model.py` to generate live benchmark metrics.")
    st.markdown("""
    - **Preprocessing:** `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")` and engineered `car_age`.
    - **Deployment:** Serialized Scikit-learn `Pipeline` (`model/car_price_model.pkl`) served via modular `model/preprocess.py` & `model/predict.py`.
    - **Capabilities:** Valuation, confidence & condition scoring, 1/3/5-year depreciation forecast, side-by-side comparison, USD/EGP toggle, and downloadable `.txt` reports.
    """)
    st.markdown('</div>', unsafe_allow_html=True)