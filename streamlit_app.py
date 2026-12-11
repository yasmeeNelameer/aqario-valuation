import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from model_loader import load_model_artifact

BASE_DIR = Path(__file__).resolve().parent
OPTIONS_PATH = BASE_DIR / "options_v2.json"

st.set_page_config(
    page_title="عقاريو — تقييم العقارات | Aqario",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%23231F1D'/><text x='16' y='22' text-anchor='middle' font-size='16' font-family='Georgia,serif' font-weight='700' fill='%23E7D2B8'>A</text></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROPERTY_TYPE_AR = {
    "Apartment": "شقة",
    "Villa": "فيلا",
    "Chalet": "شاليه",
    "Townhouse": "تاون هاوس",
    "Twin House": "توين هاوس",
    "Duplex": "دوبلكس",
    "Penthouse": "بنتهاوس",
    "iVilla": "آي فيلا",
    "Hotel Apartment": "شقة فندقية",
    "Palace": "قصر",
    "Cabin": "كابينة",
    "Roof": "روف",
    "Office Space": "مكتب إداري",
    "Shop": "محل تجاري",
    "Clinic": "عيادة",
    "Retail": "وحدة تجارية",
    "Medical Facility": "مركز طبي",
    "Whole Building": "مبنى كامل",
    "Full Floor": "دور كامل",
    "Half Floor": "نصف دور",
    "Restaurant": "مطعم",
    "Show Room": "معرض",
    "Cafeteria": "كافيتيريا",
    "Co-Working Space": "مساحة عمل مشتركة",
    "Bulk Sale Unit": "وحدات بيع بالجملة",
    "Bulk Rent Unit": "وحدات إيجار بالجملة",
    "Bungalow": "بنغالو",
    "Staff Accommodation": "سكن موظفين",
}

COPY = {
    "ar": {
        "brand_sub": "تقييم عقارات مصر",
        "eyebrow": "مؤشر القيمة السوقية · 27 محافظة + الساحل الشمالي",
        "headline": "اكتشف القيمة السوقية الحقيقية لأي عقار في مصر",
        "subtitle": "تقدير فوري ودقيق لأسعار البيع والإيجار الشهري مبني على بيانات السوق المصري الفعلية، مع سعر المتر والنطاق السعري العادل.",
        "mode_label": "نوع المعاملة",
        "sell": "شراء / بيع",
        "rent": "إيجار شهري",
        "sec_location": "الموقع",
        "sec_specs": "مواصفات العقار",
        "sec_amenities": "المرافق والكماليات",
        "governorate": "المحافظة",
        "city": "المدينة / المركز",
        "district": "الحي / المنطقة",
        "compound": "الكمبوند / المشروع",
        "other_district": "عام / غير محدد",
        "standalone": "عمارة مستقلة (خارج كمبوند)",
        "geo_note": "تقدير استرشادي يعتمد على الموقع الجغرافي والمسافة لعدم توفر إعلانات كافية لهذه المحافظة في قاعدة البيانات.",
        "prop_type": "نوع العقار",
        "size": "المساحة (م²)",
        "bedrooms": "غرف النوم",
        "bathrooms": "الحمامات",
        "furnished": "العقار مفروش",
        "cta": "احسب القيمة السوقية",
        "val_eyebrow": "التقييم السوقي التقديري",
        "val_placeholder_title": "ملخص العقار المختار",
        "val_placeholder_desc": "اختاري مواصفات العقار من النموذج ثم اضغطي على «احسب القيمة السوقية» لعرض التقدير الكامل وسعر المتر والنطاق السعري.",
        "range_label": "النطاق السعري العادل في السوق",
        "range_min": "الحد الأدنى",
        "range_mid": "المتوقع",
        "range_max": "الحد الأعلى",
        "price_sqm": "سعر المتر التقديري",
        "dist_cairo": "المسافة عن وسط القاهرة",
        "amenities_count": "المرافق المختارة",
        "furnished_yes": "مفروش",
        "furnished_no": "غير مفروش",
        "currency": "ج.م",
        "per_month": "شهرياً",
        "sqm_unit": "م²",
        "km_unit": "كم",
        "model_drawer": "منهجية ودقة التقييم",
        "sell_model": "نموذج البيع",
        "rent_model": "نموذج الإيجار الشهري",
        "r2_label": "معامل الدقة (R²)",
        "medape_label": "الخطأ الوسيط",
        "cov_label": "تغطية النطاق السعري",
        "method_note": "يعتمد التقييم على نموذج Gradient Boosting المدرّب على سعر المتر المربع عبر آلاف الإعلانات الموثّقة في السوق المصري.",
        "geo_tag": "تقدير جغرافي",
        "rooms_fmt": "{bed} نوم · {bath} حمام",
    },
    "en": {
        "brand_sub": "Egypt Real Estate Valuation",
        "eyebrow": "MARKET VALUATION INDEX · ALL 27 GOVERNORATES + NORTH COAST",
        "headline": "Discover the true market value of any property in Egypt",
        "subtitle": "Instant, data-backed sale and monthly rent estimates across Egypt, complete with price per m² and fair market range.",
        "mode_label": "Listing Type",
        "sell": "Buy / Sale",
        "rent": "Monthly Rent",
        "sec_location": "Location",
        "sec_specs": "Property Details",
        "sec_amenities": "Amenities & Features",
        "governorate": "Governorate",
        "city": "City",
        "district": "District",
        "compound": "Compound",
        "other_district": "General / Unspecified",
        "standalone": "Standalone Building",
        "geo_note": "Indicative geographic estimate — limited direct listings are available for this governorate in the training dataset.",
        "prop_type": "Property Type",
        "size": "Area (m²)",
        "bedrooms": "Bedrooms",
        "bathrooms": "Bathrooms",
        "furnished": "Furnished",
        "cta": "Estimate Market Value",
        "val_eyebrow": "ESTIMATED MARKET VALUE",
        "val_placeholder_title": "Selected Property Overview",
        "val_placeholder_desc": "Configure the property specifications and click “Estimate Market Value” to view the full valuation, price per m², and market range.",
        "range_label": "Fair Market Price Range",
        "range_min": "Lower bound",
        "range_mid": "Estimated",
        "range_max": "Upper bound",
        "price_sqm": "Estimated Price / m²",
        "dist_cairo": "Distance from Central Cairo",
        "amenities_count": "Selected Amenities",
        "furnished_yes": "Furnished",
        "furnished_no": "Unfurnished",
        "currency": "EGP",
        "per_month": "/ month",
        "sqm_unit": "m²",
        "km_unit": "km",
        "model_drawer": "Valuation Methodology & Accuracy",
        "sell_model": "For Sale Model",
        "rent_model": "Monthly Rent Model",
        "r2_label": "R² Score",
        "medape_label": "Median Error",
        "cov_label": "Range Coverage",
        "method_note": "Powered by a log price-per-m² Gradient Boosting model trained on verified Egyptian property listings with quantile range estimation.",
        "geo_tag": "Geographic est.",
        "rooms_fmt": "{bed} Bed · {bath} Bath",
    },
}


@st.cache_resource
def load_artifacts():
    artifact = load_model_artifact(BASE_DIR)
    options = json.loads(OPTIONS_PATH.read_text(encoding="utf-8"))
    return artifact, options


def format_short_price(val: float, lang: str) -> str:
    if lang == "ar":
        if val >= 1_000_000:
            return f"{val / 1_000_000:.2f} مليون جنيه مصري"
        if val >= 1_000:
            return f"{val / 1_000:,.0f} ألف جنيه مصري"
        return f"{val:,.0f} جنيه مصري"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M EGP"
    if val >= 1_000:
        return f"{val / 1_000:,.0f}K EGP"
    return f"{val:,.0f} EGP"


def predict_price(bundle: dict, row: pd.DataFrame) -> tuple[float, float, float]:
    size = float(row["size"].iloc[0])
    if bundle.get("target_mode") == "log_price_per_sqm":
        point = float(np.exp(bundle["point"].predict(row)[0]) * size)
        low = float(np.exp(bundle["low"].predict(row)[0]) * size)
        high = float(np.exp(bundle["high"].predict(row)[0]) * size)
    else:
        point = float(bundle["point"].predict(row)[0])
        low = float(bundle["low"].predict(row)[0])
        high = float(bundle["high"].predict(row)[0])

    low = max(1.0, min(low, point * 0.94))
    high = max(high, point * 1.06)
    return point, low, high


def inject_styles(lang: str):
    is_rtl = lang == "ar"
    direction = "rtl" if is_rtl else "ltr"
    text_align = "right" if is_rtl else "left"
    body_font = "'Cairo', 'IBM Plex Sans Arabic', sans-serif" if is_rtl else "'Plus Jakarta Sans', -apple-system, sans-serif"
    display_font = "'Cairo', sans-serif" if is_rtl else "'Cormorant Garamond', Georgia, serif"
    headline_size = "2.25rem" if is_rtl else "2.75rem"
    headline_weight = "700" if is_rtl else "600"

    css_raw = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&family=Cormorant+Garamond:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
#MainMenu, footer, header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"] {{
    display: none !important;
    visibility: hidden !important;
}}
html, body, [data-testid="stAppViewContainer"], .stApp {{
    background-color: #FAF8F5 !important;
    color: #1F1D1A !important;
    font-family: {body_font} !important;
    direction: {direction};
}}
.block-container {{
    max-width: 1180px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}}
h1, h2, h3, h4, p, label, span, div {{
    font-family: {body_font};
}}
.stMarkdown, .stSelectbox, .stNumberInput, .stRadio, .stToggle, .stExpander {{
    text-align: {text_align};
}}
.brand-lockup {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    direction: {direction};
}}
.brand-mark {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(145deg, #2B2521 0%, #1C1816 100%);
    border: 1px solid #3D352F;
    color: #E7D2B8;
    font-family: 'Cormorant Garamond', 'Cairo', serif;
    font-size: 1.25rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 6px 14px -8px rgba(31, 29, 26, 0.55);
}}
.brand-name {{
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #1F1D1A;
    line-height: 1.15;
}}
.brand-sub {{
    font-size: 0.76rem;
    color: #7A7167;
    letter-spacing: 0.02em;
}}
.editorial-header {{
    margin-bottom: 1.85rem;
    text-align: {text_align};
    direction: {direction};
}}
.eyebrow {{
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #9A4D38;
    margin-bottom: 0.5rem;
}}
.editorial-title {{
    font-family: {display_font} !important;
    font-size: {headline_size};
    font-weight: {headline_weight};
    color: #1F1D1A;
    line-height: 1.22;
    margin: 0 0 0.65rem 0;
}}
.editorial-sub {{
    font-size: 0.98rem;
    color: #6B635B;
    max-width: 680px;
    line-height: 1.65;
    margin: {"0 0 0 auto" if is_rtl else "0"};
}}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: #FFFFFF !important;
    border: 1px solid #EAE3D9 !important;
    border-radius: 20px !important;
    padding: 1.5rem 1.6rem !important;
    box-shadow: 0 12px 32px -18px rgba(31, 29, 26, 0.12) !important;
}}
.section-heading {{
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #8C7E70;
    margin: 0.2rem 0 0.85rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid #F2ECE4;
    text-align: {text_align};
    direction: {direction};
}}
.section-spacer {{
    height: 0.65rem;
}}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {{
    background-color: #FAF7F2 !important;
    border: 1px solid #E4DCD1 !important;
    border-radius: 11px !important;
    min-height: 44px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {{
    border-color: #C7B9A7 !important;
}}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {{
    border-color: #9A4D38 !important;
    box-shadow: 0 0 0 3px rgba(154, 77, 56, 0.12) !important;
}}
div[data-testid="stWidgetLabel"] label p {{
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: #463F39 !important;
    margin-bottom: 0.25rem !important;
}}
button[data-testid="stBaseButton-pills"],
button[data-testid="stBaseButton-segmented_control"] {{
    border-radius: 999px !important;
    border: 1px solid #E3DBD0 !important;
    background-color: #FAF7F2 !important;
    color: #463F39 !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 0.38rem 0.95rem !important;
    transition: all 0.18s ease !important;
}}
button[data-testid="stBaseButton-pills"]:hover,
button[data-testid="stBaseButton-segmented_control"]:hover {{
    border-color: #C7B9A7 !important;
    background-color: #F3EDE4 !important;
}}
button[data-testid="stBaseButton-pillsActive"],
button[data-testid="stBaseButton-segmented_controlActive"] {{
    border-radius: 999px !important;
    border: 1px solid #231F1D !important;
    background-color: #231F1D !important;
    color: #FAF8F5 !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    padding: 0.38rem 0.95rem !important;
}}
/* Sleek minimal Language Switcher button */
button[data-testid="stBaseButton-secondary"] {{
    border-radius: 999px !important;
    border: 1px solid #DDD3C6 !important;
    background-color: #FFFFFF !important;
    color: #2B2521 !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    padding: 0.42rem 1.05rem !important;
    min-height: 36px !important;
    box-shadow: 0 4px 12px -8px rgba(31, 29, 26, 0.25) !important;
    transition: all 0.18s ease !important;
}}
button[data-testid="stBaseButton-secondary"]:hover {{
    border-color: #9A4D38 !important;
    color: #9A4D38 !important;
    background-color: #FCF9F5 !important;
}}
/* Primary CTA Button */
button[data-testid="stBaseButton-primary"] {{
    background: linear-gradient(135deg, #9A4D38 0%, #7F3B29 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.8rem 1.5rem !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 10px 24px -10px rgba(154, 77, 56, 0.55) !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease !important;
    margin-top: 0.5rem !important;
}}
button[data-testid="stBaseButton-primary"]:hover {{
    transform: translateY(-1px) !important;
    box-shadow: 0 14px 28px -10px rgba(154, 77, 56, 0.65) !important;
}}
.val-card {{
    background: linear-gradient(180deg, #231F1D 0%, #2F2823 100%);
    color: #FAF8F5;
    border-radius: 20px;
    padding: 1.85rem 1.75rem;
    box-shadow: 0 22px 45px -20px rgba(31, 29, 26, 0.45);
    position: relative;
    overflow: hidden;
    text-align: {text_align};
    direction: {direction};
}}
.val-card::after {{
    content: "";
    position: absolute;
    top: -60px;
    {"left" if is_rtl else "right"}: -60px;
    width: 190px;
    height: 190px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(196, 154, 114, 0.24) 0%, rgba(196, 154, 114, 0) 70%);
    pointer-events: none;
}}
.val-eyebrow {{
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #D5B594;
    margin-bottom: 0.65rem;
}}
.val-price {{
    font-size: 2.3rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.15;
    margin: 0;
    letter-spacing: -0.01em;
}}
.val-unit {{
    font-size: 1rem;
    font-weight: 500;
    color: #D5B594;
}}
.val-short {{
    font-size: 0.95rem;
    color: #CFC6BC;
    margin-top: 0.4rem;
    margin-bottom: 1.35rem;
}}
.range-box {{
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    margin-bottom: 1.15rem;
}}
.range-title {{
    font-size: 0.8rem;
    color: #CFC6BC;
    margin-bottom: 0.7rem;
}}
.range-track {{
    position: relative;
    height: 7px;
    background: rgba(255, 255, 255, 0.15);
    border-radius: 999px;
    margin: 0.45rem 0 0.85rem 0;
}}
.range-fill {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 0;
    right: 0;
    background: linear-gradient(90deg, #B58A63 0%, #E7C8A6 50%, #B58A63 100%);
    border-radius: 999px;
    opacity: 0.88;
}}
.range-dot {{
    position: absolute;
    top: 50%;
    width: 15px;
    height: 15px;
    background: #FFFFFF;
    border: 3px solid #9A4D38;
    border-radius: 50%;
    box-shadow: 0 2px 8px rgba(0,0,0,0.35);
}}
.range-nums {{
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.82rem;
}}
.range-col-lbl {{
    font-size: 0.72rem;
    color: #A99E93;
}}
.range-col-val {{
    font-weight: 700;
    color: #FAF8F5;
}}
.val-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
}}
.val-stat {{
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
}}
.val-stat-lbl {{
    font-size: 0.74rem;
    color: #B7ACA0;
    margin-bottom: 0.25rem;
}}
.val-stat-num {{
    font-size: 1.05rem;
    font-weight: 700;
    color: #FFFFFF;
}}
.prop-summary-card {{
    background: #FFFFFF;
    border: 1px solid #EAE3D9;
    border-radius: 18px;
    padding: 1.3rem 1.45rem;
    margin-top: 1rem;
    text-align: {text_align};
    direction: {direction};
    box-shadow: 0 10px 26px -18px rgba(31, 29, 26, 0.12);
}}
.summary-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.52rem 0;
    border-bottom: 1px solid #F3EDE5;
    font-size: 0.88rem;
}}
.summary-row:last-child {{
    border-bottom: none;
    padding-bottom: 0;
}}
.summary-k {{
    color: #7D746A;
}}
.summary-v {{
    color: #1F1D1A;
    font-weight: 600;
}}
.soft-note {{
    background: #FBF5EE;
    border: 1px solid #EAD8C3;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    font-size: 0.82rem;
    color: #7D5333;
    margin: 0.5rem 0 0.75rem 0;
    line-height: 1.55;
    text-align: {text_align};
    direction: {direction};
}}
details[data-testid="stExpander"] {{
    background: #FFFFFF !important;
    border: 1px solid #EAE3D9 !important;
    border-radius: 14px !important;
    margin-top: 1rem !important;
}}
</style>
"""
    st.html(css_raw)


artifact, opt = load_artifacts()

# Language state
if "lang" not in st.session_state:
    st.session_state["lang"] = "ar"

# Top bar: Brand + sleek single-pill Language switcher
nav_c1, nav_c2 = st.columns([5.2, 1.0], vertical_alignment="center")
with nav_c2:
    next_lang_label = "EN · English" if st.session_state["lang"] == "ar" else "العربية"
    if st.button(next_lang_label, type="secondary", use_container_width=True, key="lang_switch_btn"):
        st.session_state["lang"] = "en" if st.session_state["lang"] == "ar" else "ar"
        st.rerun()

lang = st.session_state["lang"]
t = COPY[lang]
inject_styles(lang)

with nav_c1:
    st.html(
        f"""
        <div class="brand-lockup">
            <div class="brand-mark">{"ع" if lang == "ar" else "A"}</div>
            <div>
                <div class="brand-name">{"عقاريو · AQARIO" if lang == "ar" else "AQARIO"}</div>
                <div class="brand-sub">{t['brand_sub']}</div>
            </div>
        </div>
        """
    )

st.html('<div style="border-bottom:1px solid #EAE3D9; margin: 0.15rem 0 1.4rem 0;"></div>')

# Editorial Intro
st.html(
    f"""
    <div class="editorial-header">
        <div class="eyebrow">{t['eyebrow']}</div>
        <h1 class="editorial-title">{t['headline']}</h1>
        <p class="editorial-sub">{t['subtitle']}</p>
    </div>
    """
)

# Main Two-Column Asymmetric Layout
col_form, col_result = st.columns([1.35, 1.0], gap="large")

with col_form:
    with st.container(border=True):
        # Listing Type Segmented Toggle
        mode_val = st.segmented_control(
            t["mode_label"],
            options=["sell", "rent"],
            default="sell",
            format_func=lambda x: t["sell"] if x == "sell" else t["rent"],
            key="listing_mode",
        )
        mode_label = mode_val if mode_val else "sell"

        st.html(f'<div class="section-spacer"></div><div class="section-heading">{t["sec_location"]}</div>')

        region_order = opt["region_order"]
        regions_map = opt["regions"]
        default_reg_idx = region_order.index("Cairo") if "Cairo" in region_order else 0

        loc_r1_c1, loc_r1_c2 = st.columns(2, gap="medium")
        with loc_r1_c1:
            region = st.selectbox(
                t["governorate"],
                options=region_order,
                index=default_reg_idx,
                format_func=lambda r: (
                    f"{regions_map[r]['ar']}" + ("" if regions_map[r]["in_dataset"] else f" ({t['geo_tag']})")
                    if lang == "ar"
                    else f"{r}" + ("" if regions_map[r]["in_dataset"] else f" ({t['geo_tag']})")
                ),
            )
        reg_info = regions_map[region]
        cities_map = reg_info["cities"]
        city_options = list(cities_map.keys())
        default_city_idx = city_options.index("New Cairo City") if "New Cairo City" in city_options else 0

        with loc_r1_c2:
            city = st.selectbox(t["city"], options=city_options, index=default_city_idx)
        city_info = cities_map[city]

        districts_map = city_info["districts"]
        district_options = list(districts_map.keys())

        loc_r2_c1, loc_r2_c2 = st.columns(2, gap="medium")
        with loc_r2_c1:
            district = st.selectbox(
                t["district"],
                options=district_options,
                index=0,
                format_func=lambda d: t["other_district"] if d == "Other" else d,
            )
        dist_info = districts_map[district]
        compound_options = dist_info["compounds"]

        with loc_r2_c2:
            compound = st.selectbox(
                t["compound"],
                options=compound_options,
                index=0,
                format_func=lambda c: t["standalone"] if c == "Standalone" else c,
            )

        if not reg_info["in_dataset"]:
            st.html(f'<div class="soft-note">{t["geo_note"]}</div>')

        st.html(f'<div class="section-spacer"></div><div class="section-heading">{t["sec_specs"]}</div>')

        prop_types = opt["property_types"]
        default_pt_idx = prop_types.index("Apartment") if "Apartment" in prop_types else 0

        sp_r1_c1, sp_r1_c2 = st.columns(2, gap="medium")
        with sp_r1_c1:
            property_type = st.selectbox(
                t["prop_type"],
                options=prop_types,
                index=default_pt_idx,
                format_func=lambda p: PROPERTY_TYPE_AR.get(p, p) if lang == "ar" else p,
            )
        market_sector = opt["property_type_sector"].get(property_type, "Residential")

        with sp_r1_c2:
            size = st.number_input(t["size"], min_value=15, max_value=3000, value=150, step=5)

        sp_r2_c1, sp_r2_c2, sp_r2_c3 = st.columns([1, 1, 1], gap="medium")
        with sp_r2_c1:
            bedrooms = st.number_input(t["bedrooms"], min_value=0, max_value=12, value=3, step=1)
        with sp_r2_c2:
            bathrooms = st.number_input(t["bathrooms"], min_value=1, max_value=12, value=2, step=1)
        with sp_r2_c3:
            st.html('<div style="height: 1.55rem;"></div>')
            is_furnished = st.toggle(t["furnished"], value=(mode_label == "rent"))

        st.html(f'<div class="section-spacer"></div><div class="section-heading">{t["sec_amenities"]}</div>')

        amenity_keys = opt["top_amenity_keys"]
        amenities_meta = opt["amenities"]
        default_amenities = ["AC", "BA", "CP", "SE"]

        selected_amenity_list = st.pills(
            t["sec_amenities"],
            options=amenity_keys,
            default=default_amenities,
            selection_mode="multi",
            format_func=lambda code: amenities_meta[code]["ar"] if lang == "ar" else amenities_meta[code]["en"],
            label_visibility="collapsed",
        )
        selected_set = set(selected_amenity_list or [])
        amenity_rank = len(selected_set)

        st.html('<div style="height: 0.35rem;"></div>')
        predict_clicked = st.button(t["cta"], type="primary", use_container_width=True)

# Always compute prediction live on first load or click for a seamless, responsive PropertyFinder feel!
lat = dist_info["lat"]
lon = dist_info["lon"]
dist_km = dist_info["distance_km"]

row_dict = {
    "property_type": property_type,
    "market_sector": market_sector,
    "region": region,
    "city": city,
    "district": district,
    "compound": compound,
    "size": float(size),
    "bedrooms": int(bedrooms),
    "bathrooms": int(bathrooms),
    "latitude": float(lat),
    "longitude": float(lon),
    "distance_to_center_km": float(dist_km),
    "amenity_rank": int(amenity_rank),
    "is_furnished": int(is_furnished),
    "is_compound": int(compound != "Standalone"),
    "rooms_total": int(bedrooms + bathrooms),
    "size_per_room": float(size) / (bedrooms + 1.0),
    "bath_bed_ratio": float(bathrooms) / (bedrooms + 1.0),
}
for code in amenity_keys:
    row_dict[f"am_{code}"] = int(code in selected_set)

row_df = pd.DataFrame([row_dict])[artifact["feature_cols"]]
bundle = artifact[mode_label]
point, low, high = predict_price(bundle, row_df)
price_per_sqm = point / max(float(size), 1.0)

# Marker position inside [low, high]
span = max(high - low, 1.0)
pct_pos = min(max((point - low) / span * 100.0, 12.0), 88.0)
if lang == "ar":
    dot_style = f"right: {pct_pos:.1f}%; transform: translate(50%, -50%);"
else:
    dot_style = f"left: {pct_pos:.1f}%; transform: translate(-50%, -50%);"

reg_display = reg_info["ar"] if lang == "ar" else region
pt_display = PROPERTY_TYPE_AR.get(property_type, property_type) if lang == "ar" else property_type
dist_display = t["other_district"] if district == "Other" else district
comp_display = t["standalone"] if compound == "Standalone" else compound
unit_suffix = "" if mode_label == "sell" else f" {t['per_month']}"

with col_result:
    st.html(
        f"""
        <div class="val-card">
            <div class="val-eyebrow">{t['val_eyebrow']}</div>
            <div class="val-price">{point:,.0f} <span class="val-unit">{t['currency']}{unit_suffix}</span></div>
            <div class="val-short">{format_short_price(point, lang)}{unit_suffix}</div>
            <div class="range-box">
                <div class="range-title">{t['range_label']}</div>
                <div class="range-track">
                    <div class="range-fill"></div>
                    <div class="range-dot" style="{dot_style}"></div>
                </div>
                <div class="range-nums">
                    <div>
                        <div class="range-col-lbl">{t['range_min']}</div>
                        <div class="range-col-val">{low:,.0f}</div>
                    </div>
                    <div style="text-align: center;">
                        <div class="range-col-lbl">{t['range_mid']}</div>
                        <div class="range-col-val">{point:,.0f}</div>
                    </div>
                    <div style="text-align: {'left' if lang == 'ar' else 'right'};">
                        <div class="range-col-lbl">{t['range_max']}</div>
                        <div class="range-col-val">{high:,.0f}</div>
                    </div>
                </div>
            </div>
            <div class="val-grid">
                <div class="val-stat">
                    <div class="val-stat-lbl">{t['price_sqm']}</div>
                    <div class="val-stat-num">{price_per_sqm:,.0f} {t['currency']}</div>
                </div>
                <div class="val-stat">
                    <div class="val-stat-lbl">{t['dist_cairo']}</div>
                    <div class="val-stat-num">{dist_km:.1f} {t['km_unit']}</div>
                </div>
            </div>
        </div>
        """
    )

    st.html(
        f"""
        <div class="prop-summary-card">
            <div class="summary-row">
                <span class="summary-k">{t['governorate']}</span>
                <span class="summary-v">{reg_display} — {city}</span>
            </div>
            <div class="summary-row">
                <span class="summary-k">{t['district']}</span>
                <span class="summary-v">{dist_display}</span>
            </div>
            <div class="summary-row">
                <span class="summary-k">{t['compound']}</span>
                <span class="summary-v">{comp_display}</span>
            </div>
            <div class="summary-row">
                <span class="summary-k">{t['prop_type']}</span>
                <span class="summary-v">{pt_display} · {size} {t['sqm_unit']}</span>
            </div>
            <div class="summary-row">
                <span class="summary-k">{t['bedrooms']} / {t['bathrooms']}</span>
                <span class="summary-v">{t['rooms_fmt'].format(bed=bedrooms, bath=bathrooms)}</span>
            </div>
            <div class="summary-row">
                <span class="summary-k">{t['furnished']}</span>
                <span class="summary-v">{t['furnished_yes'] if is_furnished else t['furnished_no']} · {amenity_rank} {t['amenities_count']}</span>
            </div>
        </div>
        """
    )

    with st.expander(t["model_drawer"]):
        m_cur = opt["metrics"][mode_label]
        st.html(
            f"""
            <div style="font-size: 0.86rem; color: #463F39; line-height: 1.75; direction: {'rtl' if lang == 'ar' else 'ltr'}; text-align: {'right' if lang == 'ar' else 'left'};">
                <div><strong>{t['sell_model'] if mode_label == 'sell' else t['rent_model']}</strong></div>
                <div>{t['r2_label']}: <strong>{m_cur['r2']:.3f}</strong></div>
                <div>{t['medape_label']}: <strong>{m_cur['medape_pct']:.1f}%</strong></div>
                <div>{t['cov_label']}: <strong>{m_cur['interval_coverage_pct']:.1f}%</strong></div>
                <div style="margin-top: 0.45rem; color: #7A7167; font-size: 0.8rem;">{t['method_note']}</div>
            </div>
            """
        )
