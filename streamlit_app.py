import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from model_loader import load_model_artifact
from vision_analyzer import FINISHING_LEVELS, analyze_property_images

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

FINISHING_ORDER = ["core_and_shell", "semi_finished", "standard", "super_lux", "ultra_lux"]

COPY = {
    "ar": {
        "brand_sub": "تقييم عقارات مصر",
        "eyebrow": "مؤشر القيمة السوقية · 27 محافظة + الساحل الشمالي",
        "headline": "اكتشف القيمة السوقية الحقيقية لأي عقار في مصر",
        "subtitle": "تقدير فوري ودقيق لأسعار البيع والإيجار الشهري مبني على بيانات السوق المصري الفعلية، مع تحليل بصري للصور وسعر المتر والنطاق السعري العادل.",
        "mode_label": "نوع المعاملة",
        "sell": "شراء / بيع",
        "rent": "إيجار شهري",
        "sec_photos": "تحليل صور العقار (اختياري)",
        "photos_hint": "ارفع صورة أو حتى 3 صور للعقار ليقوم الذكاء الاصطناعي بتحديد مستوى التشطيب والفرش والمرافق وتعديل السعر تلقائياً.",
        "upload_label": "اختر صور العقار (JPG / PNG / WebP)",
        "analyze_btn": "تحليل الصور وتحديث التقييم",
        "clear_btn": "إلغاء تحليل الصور",
        "analyzing": "جاري تحليل الصور وتقييم التشطيب...",
        "key_expander": "إعداد مفتاح التحليل البصري (Gemini API Key)",
        "key_placeholder": "الصق مفتاح Gemini API هنا للتجربة...",
        "key_help": "احصل على مفتاح مجاني بدون كارت من aistudio.google.com/apikey — وعند النشر أضفه في Streamlit Secrets باسم GEMINI_API_KEY.",
        "err_no_key": "لتحليل الصور، أضف مفتاح GEMINI_API_KEY في إعدادات Streamlit Secrets أو في خانة المفتاح أعلاه.",
        "err_not_prop": "الصورة المرفوعة لا تبدو كصورة لعقار — يرجى رفع صورة واضحة للغرف أو الواجهة أو التشطيب.",
        "err_quota": "تم تجاوز الحد المجاني المؤقت لمفتاح Gemini API — حاول بعد دقيقة أو استخدم مفتاحاً آخر.",
        "err_invalid_key": "مفتاح Gemini API غير صالح — تأكد من نسخه بشكل صحيح.",
        "err_generic": "تعذّر تحليل الصورة حالياً — حاول مرة أخرى.",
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
        "finishing": "مستوى التشطيب",
        "size": "المساحة (م²)",
        "bedrooms": "غرف النوم",
        "bathrooms": "الحمامات",
        "furnished": "العقار مفروش",
        "cta": "تحديث التقييم السوقي",
        "val_eyebrow": "التقييم السوقي التقديري",
        "range_label": "النطاق السعري العادل في السوق",
        "range_min": "الحد الأدنى",
        "range_mid": "المتوقع",
        "range_max": "الحد الأعلى",
        "price_sqm": "سعر المتر التقديري",
        "dist_cairo": "المسافة عن وسط القاهرة",
        "vision_badge_title": "تقييم التشطيب من الصور",
        "vision_score_lbl": "درجة التشطيب",
        "base_vs_adj": "السعر الأساسي قبل معامل التشطيب",
        "amenities_count": "مرافق مختارة",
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
        "method_note": "يعتمد التقييم على نموذج Gradient Boosting المدرّب على سعر المتر المربع عبر آلاف الإعلانات في السوق المصري، مع تحليل بصري اختياري للصور لتحديد جودة التشطيب.",
        "geo_tag": "تقدير جغرافي",
        "rooms_fmt": "{bed} نوم · {bath} حمام",
    },
    "en": {
        "brand_sub": "Egypt Real Estate Valuation",
        "eyebrow": "MARKET VALUATION INDEX · ALL 27 GOVERNORATES + NORTH COAST",
        "headline": "Discover the true market value of any property in Egypt",
        "subtitle": "Instant, data-backed sale and monthly rent estimates across Egypt, with optional AI photo finishing analysis, price per m², and fair market range.",
        "mode_label": "Listing Type",
        "sell": "Buy / Sale",
        "rent": "Monthly Rent",
        "sec_photos": "Property Photo Analysis (Optional)",
        "photos_hint": "Upload 1–3 photos of the property so AI detects finishing level, furnishing, and visible amenities to refine your valuation.",
        "upload_label": "Upload property photos (JPG / PNG / WebP)",
        "analyze_btn": "Analyze Photos & Refine Valuation",
        "clear_btn": "Clear Photo Analysis",
        "analyzing": "Inspecting photos and evaluating finishing...",
        "key_expander": "Configure Vision API Key (Gemini)",
        "key_placeholder": "Paste your Gemini API key here...",
        "key_help": "Get a free key (no card required) at aistudio.google.com/apikey — for deployment, add GEMINI_API_KEY in Streamlit Secrets.",
        "err_no_key": "To analyze photos, configure GEMINI_API_KEY in Streamlit Secrets or enter your key above.",
        "err_not_prop": "The uploaded image does not appear to be a property photo — please upload a clear interior or exterior view.",
        "err_quota": "Gemini API free quota temporarily exceeded — please retry shortly or use another key.",
        "err_invalid_key": "Invalid Gemini API key — please verify the key and try again.",
        "err_generic": "Could not analyze the photo right now — please try again.",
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
        "finishing": "Finishing Level",
        "size": "Area (m²)",
        "bedrooms": "Bedrooms",
        "bathrooms": "Bathrooms",
        "furnished": "Furnished",
        "cta": "Update Market Valuation",
        "val_eyebrow": "ESTIMATED MARKET VALUE",
        "range_label": "Fair Market Price Range",
        "range_min": "Lower bound",
        "range_mid": "Estimated",
        "range_max": "Upper bound",
        "price_sqm": "Estimated Price / m²",
        "dist_cairo": "Distance from Central Cairo",
        "vision_badge_title": "Visual Finishing Assessment",
        "vision_score_lbl": "Finishing Score",
        "base_vs_adj": "Base market value before finishing adjustment",
        "amenities_count": "amenities",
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
        "method_note": "Powered by a log price-per-m² Gradient Boosting model trained on verified Egyptian property listings, optionally refined by Vision AI finishing analysis.",
        "geo_tag": "Geographic est.",
        "rooms_fmt": "{bed} Bed · {bath} Bath",
    },
}


@st.cache_resource
def load_artifacts():
    artifact = load_model_artifact(BASE_DIR)
    options = json.loads(OPTIONS_PATH.read_text(encoding="utf-8"))
    return artifact, options


def resolve_gemini_key() -> str:
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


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


def predict_price(bundle: dict, row: pd.DataFrame, finishing_multiplier: float = 1.0) -> tuple[float, float, float, float]:
    size = float(row["size"].iloc[0])
    if bundle.get("target_mode") == "log_price_per_sqm":
        base_point = float(np.exp(bundle["point"].predict(row)[0]) * size)
        base_low = float(np.exp(bundle["low"].predict(row)[0]) * size)
        base_high = float(np.exp(bundle["high"].predict(row)[0]) * size)
    else:
        base_point = float(bundle["point"].predict(row)[0])
        base_low = float(bundle["low"].predict(row)[0])
        base_high = float(bundle["high"].predict(row)[0])

    point = base_point * finishing_multiplier
    low = max(1.0, min(base_low * finishing_multiplier, point * 0.94))
    high = max(base_high * finishing_multiplier, point * 1.06)
    return point, low, high, base_point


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
<link href="https://fonts.googleapis.com/css2?family=Cairo:wght@500;600;700;800&family=Cormorant+Garamond:wght@600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap" rel="stylesheet">
<style>
@keyframes fadeSlideUp {{
    0% {{
        opacity: 0;
        transform: translateY(18px);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0);
    }}
}}
@keyframes cardEntrance {{
    0% {{
        opacity: 0;
        transform: translateY(22px) scale(0.985);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0) scale(1);
    }}
}}
@keyframes ambientGlow {{
    0% {{
        opacity: 0.7;
        transform: scale(1) translate(0, 0);
    }}
    100% {{
        opacity: 1;
        transform: scale(1.18) translate(10px, 12px);
    }}
}}
@keyframes barGrow {{
    0% {{
        transform: scaleX(0.15);
        opacity: 0.35;
    }}
    100% {{
        transform: scaleX(1);
        opacity: 0.92;
    }}
}}
@keyframes dotHalo {{
    0%, 100% {{
        box-shadow: 0 0 0 0 rgba(231, 200, 166, 0.55), 0 2px 8px rgba(0, 0, 0, 0.35);
    }}
    50% {{
        box-shadow: 0 0 0 7px rgba(231, 200, 166, 0), 0 2px 10px rgba(0, 0, 0, 0.45);
    }}
}}
@keyframes priceReveal {{
    0% {{
        opacity: 0;
        transform: translateY(8px);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0);
    }}
}}
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }}
}}
#MainMenu, footer, header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"] {{
    display: none !important;
    visibility: hidden !important;
}}
html, body, [data-testid="stAppViewContainer"], .stApp {{
    background-color: #FAF8F5 !important;
    color: #1F1D1A !important;
    font-family: {body_font} !important;
    font-weight: {600 if is_rtl else 500};
    direction: {direction};
}}
.block-container {{
    max-width: 1180px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}}
h1, h2, h3, h4, p, label, span, div, button, input {{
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
    animation: fadeSlideUp 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.brand-mark {{
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: linear-gradient(145deg, #2B2521 0%, #1C1816 100%);
    border: 1px solid #3D352F;
    color: #E7D2B8;
    font-family: 'Cormorant Garamond', 'Cairo', serif;
    font-size: 1.3rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 6px 14px -8px rgba(31, 29, 26, 0.55);
    transition: transform 0.25s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.25s ease;
}}
.brand-mark:hover {{
    transform: translateY(-2px) rotate(-2deg);
    box-shadow: 0 10px 20px -8px rgba(31, 29, 26, 0.65);
}}
.brand-name {{
    font-size: 1.2rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    color: #1F1D1A;
    line-height: 1.15;
}}
.brand-sub {{
    font-size: 0.84rem;
    font-weight: 600;
    color: #524A42;
    letter-spacing: 0.01em;
}}
.editorial-header {{
    margin-bottom: 1.85rem;
    text-align: {text_align};
    direction: {direction};
    animation: fadeSlideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) 0.06s both;
}}
.eyebrow {{
    font-size: 0.86rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #9A4D38;
    margin-bottom: 0.5rem;
}}
.editorial-title {{
    font-family: {display_font} !important;
    font-size: {headline_size};
    font-weight: 800;
    color: #1F1D1A;
    line-height: 1.24;
    margin: 0 0 0.65rem 0;
}}
.editorial-sub {{
    font-size: 1.05rem;
    font-weight: 600;
    color: #433C35;
    max-width: 720px;
    line-height: 1.7;
    margin: {"0 0 0 auto" if is_rtl else "0"};
}}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: #FFFFFF !important;
    border: 1px solid #E5DDD2 !important;
    border-radius: 20px !important;
    padding: 1.55rem 1.65rem !important;
    box-shadow: 0 12px 32px -18px rgba(31, 29, 26, 0.14) !important;
    animation: cardEntrance 0.65s cubic-bezier(0.16, 1, 0.3, 1) 0.12s both;
    transition: box-shadow 0.3s ease, border-color 0.3s ease;
}}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    box-shadow: 0 18px 40px -20px rgba(31, 29, 26, 0.2) !important;
    border-color: #DCD1C3 !important;
}}
.section-heading {{
    font-size: 0.94rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    color: #4E453D;
    margin: 0.25rem 0 0.9rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1.5px solid #EFE8DF;
    text-align: {text_align};
    direction: {direction};
}}
.section-spacer {{
    height: 0.7rem;
}}
.mode-label-title {{
    font-size: 0.94rem;
    font-weight: 800;
    color: #2B2521;
    margin-bottom: 0.55rem;
    text-align: {text_align};
    direction: {direction};
}}
.photo-hint {{
    font-size: 0.94rem;
    font-weight: 600;
    color: #3F3831;
    margin: -0.25rem 0 0.75rem 0;
    line-height: 1.65;
    text-align: {text_align};
    direction: {direction};
}}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {{
    background-color: #FAF7F2 !important;
    border: 1.5px solid #DFD5C8 !important;
    border-radius: 11px !important;
    min-height: 46px !important;
    font-weight: 600 !important;
    color: #1F1D1A !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
div[data-baseweb="select"] span,
div[data-baseweb="input"] input {{
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    color: #1F1D1A !important;
}}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {{
    border-color: #BFB09D !important;
}}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {{
    border-color: #9A4D38 !important;
    box-shadow: 0 0 0 3px rgba(154, 77, 56, 0.14) !important;
}}
section[data-testid="stFileUploaderDropzone"] {{
    background-color: #FAF7F2 !important;
    border: 1.5px dashed #CBBBA6 !important;
    border-radius: 14px !important;
    padding: 0.95rem 1.05rem !important;
    transition: border-color 0.25s ease, background-color 0.25s ease, transform 0.2s ease;
}}
section[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: #9A4D38 !important;
    background-color: #FCF9F4 !important;
    transform: translateY(-1px);
}}
section[data-testid="stFileUploaderDropzone"] span,
section[data-testid="stFileUploaderDropzone"] small {{
    font-weight: 600 !important;
    color: #3E3730 !important;
}}
div[data-testid="stWidgetLabel"] label p {{
    font-size: 0.93rem !important;
    font-weight: 700 !important;
    color: #26211D !important;
    margin-bottom: 0.3rem !important;
}}
button[data-testid="stBaseButton-pills"] {{
    border-radius: 999px !important;
    border: 1.5px solid #DDD3C5 !important;
    background-color: #FAF7F2 !important;
    color: #2B2521 !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    padding: 0.42rem 1rem !important;
    transition: all 0.18s ease !important;
}}
button[data-testid="stBaseButton-pills"]:hover {{
    border-color: #B5A490 !important;
    background-color: #F2ECE3 !important;
    transform: translateY(-1.5px) !important;
}}
button[data-testid="stBaseButton-pillsActive"] {{
    border-radius: 999px !important;
    border: 1.5px solid #231F1D !important;
    background-color: #231F1D !important;
    color: #FAF8F5 !important;
    font-size: 0.88rem !important;
    font-weight: 700 !important;
    padding: 0.42rem 1rem !important;
}}
button[data-testid="stBaseButton-secondary"] {{
    border-radius: 12px !important;
    border: 1.5px solid #D9CEC0 !important;
    background-color: #FAF7F2 !important;
    color: #2B2521 !important;
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    padding: 0.55rem 1.1rem !important;
    min-height: 44px !important;
    transition: all 0.18s ease !important;
}}
button[data-testid="stBaseButton-secondary"]:hover {{
    border-color: #9A4D38 !important;
    color: #9A4D38 !important;
    background-color: #FFFFFF !important;
    transform: translateY(-1.5px) !important;
}}
button[data-testid="stBaseButton-secondary"]:active,
button[data-testid="stBaseButton-primary"]:active {{
    transform: scale(0.985) !important;
}}
/* Active Buy/Rent & Primary CTA Button */
button[data-testid="stBaseButton-primary"] {{
    background: linear-gradient(135deg, #2B2521 0%, #1F1B18 100%) !important;
    color: #FAF8F5 !important;
    border: 1.5px solid #2B2521 !important;
    border-radius: 12px !important;
    padding: 0.65rem 1.35rem !important;
    min-height: 44px !important;
    font-size: 0.96rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 8px 20px -10px rgba(31, 29, 26, 0.5) !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease !important;
}}
button[data-testid="stBaseButton-primary"]:hover {{
    transform: translateY(-1px) !important;
    background: linear-gradient(135deg, #9A4D38 0%, #7F3B29 100%) !important;
    border-color: #9A4D38 !important;
    box-shadow: 0 12px 24px -10px rgba(154, 77, 56, 0.6) !important;
}}
/* Keep language toggle sleek rounded pill */
div.st-key-lang_switch_btn button {{
    border-radius: 999px !important;
    background-color: #FFFFFF !important;
    min-height: 38px !important;
    padding: 0.42rem 1.1rem !important;
    font-size: 0.86rem !important;
    box-shadow: 0 4px 12px -8px rgba(31, 29, 26, 0.25) !important;
}}
/* Terracotta accent on main submit & analyze CTAs */
div.st-key-main_cta_btn button,
div.st-key-analyze_photos_btn button {{
    background: linear-gradient(135deg, #9A4D38 0%, #7F3B29 100%) !important;
    border-color: #9A4D38 !important;
    padding: 0.82rem 1.5rem !important;
    font-size: 1.02rem !important;
    box-shadow: 0 10px 24px -10px rgba(154, 77, 56, 0.55) !important;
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
    animation: cardEntrance 0.72s cubic-bezier(0.16, 1, 0.3, 1) 0.16s both;
    transition: transform 0.3s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.3s ease;
}}
.val-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 28px 55px -22px rgba(31, 29, 26, 0.55);
}}
.val-card::after {{
    content: "";
    position: absolute;
    top: -60px;
    {"left" if is_rtl else "right"}: -60px;
    width: 195px;
    height: 195px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(196, 154, 114, 0.28) 0%, rgba(196, 154, 114, 0) 70%);
    pointer-events: none;
    animation: ambientGlow 6.5s ease-in-out infinite alternate;
}}
.val-eyebrow {{
    font-size: 0.84rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #E3C3A1;
    margin-bottom: 0.65rem;
}}
.val-price {{
    font-size: 2.35rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.15;
    margin: 0;
    letter-spacing: -0.01em;
    animation: priceReveal 0.55s cubic-bezier(0.16, 1, 0.3, 1) 0.2s both;
}}
.val-unit {{
    font-size: 1.05rem;
    font-weight: 700;
    color: #E3C3A1;
}}
.val-short {{
    font-size: 1rem;
    font-weight: 600;
    color: #E4DDD4;
    margin-top: 0.4rem;
    margin-bottom: 1.25rem;
}}
.vision-box {{
    background: rgba(213, 181, 148, 0.14);
    border: 1px solid rgba(213, 181, 148, 0.34);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    margin-bottom: 1.1rem;
}}
.vision-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}}
.vision-title {{
    font-size: 0.84rem;
    font-weight: 700;
    color: #F0D4B4;
}}
.vision-pill {{
    background: rgba(255, 255, 255, 0.16);
    color: #FFFFFF;
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
    font-size: 0.8rem;
    font-weight: 700;
}}
.vision-summary {{
    font-size: 0.9rem;
    font-weight: 600;
    color: #F5F0EA;
    line-height: 1.65;
    margin-bottom: 0.55rem;
}}
.vision-tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}}
.vision-tag {{
    background: rgba(255, 255, 255, 0.11);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 999px;
    padding: 0.22rem 0.68rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: #EFE8DF;
}}
.base-note {{
    font-size: 0.82rem;
    font-weight: 600;
    color: #D7CEC3;
    margin-top: 0.5rem;
}}
.range-box {{
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    margin-bottom: 1.15rem;
}}
.range-title {{
    font-size: 0.88rem;
    font-weight: 700;
    color: #EAE3DA;
    margin-bottom: 0.7rem;
}}
.range-track {{
    position: relative;
    height: 7px;
    background: rgba(255, 255, 255, 0.18);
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
    opacity: 0.92;
    transform-origin: {"right" if is_rtl else "left"} center;
    animation: barGrow 0.9s cubic-bezier(0.22, 1, 0.36, 1) 0.25s both;
}}
.range-dot {{
    position: absolute;
    top: 50%;
    width: 16px;
    height: 16px;
    background: #FFFFFF;
    border: 3px solid #9A4D38;
    border-radius: 50%;
    animation: dotHalo 2.8s ease-in-out infinite;
    transition: left 0.45s cubic-bezier(0.22, 1, 0.36, 1), right 0.45s cubic-bezier(0.22, 1, 0.36, 1);
}}
.range-nums {{
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.88rem;
}}
.range-col-lbl {{
    font-size: 0.78rem;
    font-weight: 600;
    color: #CFC6BC;
}}
.range-col-val {{
    font-weight: 800;
    color: #FFFFFF;
}}
.val-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
}}
.val-stat {{
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.13);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    transition: background-color 0.22s ease, transform 0.22s ease, border-color 0.22s ease;
}}
.val-stat:hover {{
    background: rgba(255, 255, 255, 0.11);
    border-color: rgba(231, 200, 166, 0.35);
    transform: translateY(-2px);
}}
.val-stat-lbl {{
    font-size: 0.82rem;
    font-weight: 600;
    color: #D7CFC5;
    margin-bottom: 0.25rem;
}}
.val-stat-num {{
    font-size: 1.12rem;
    font-weight: 800;
    color: #FFFFFF;
}}
.prop-summary-card {{
    background: #FFFFFF;
    border: 1px solid #E5DDD2;
    border-radius: 18px;
    padding: 1.35rem 1.5rem;
    margin-top: 1rem;
    text-align: {text_align};
    direction: {direction};
    box-shadow: 0 10px 26px -18px rgba(31, 29, 26, 0.12);
    animation: cardEntrance 0.78s cubic-bezier(0.16, 1, 0.3, 1) 0.26s both;
    transition: transform 0.28s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.28s ease, border-color 0.28s ease;
}}
.prop-summary-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 16px 34px -20px rgba(31, 29, 26, 0.18);
    border-color: #D8CBB9;
}}
.summary-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.56rem 0.35rem;
    border-bottom: 1px solid #F1EAE1;
    border-radius: 8px;
    font-size: 0.94rem;
    transition: background-color 0.18s ease;
}}
.summary-row:hover {{
    background-color: #FAF7F2;
}}
.summary-row:last-child {{
    border-bottom: none;
    padding-bottom: 0;
}}
.summary-k {{
    color: #544C44;
    font-weight: 700;
}}
.summary-v {{
    color: #1F1D1A;
    font-weight: 700;
}}
.soft-note {{
    background: #FBF5EE;
    border: 1.5px solid #E3CCA9;
    border-radius: 12px;
    padding: 0.8rem 1.05rem;
    font-size: 0.88rem;
    font-weight: 600;
    color: #6B4423;
    margin: 0.5rem 0 0.75rem 0;
    line-height: 1.6;
    text-align: {text_align};
    direction: {direction};
}}
details[data-testid="stExpander"] {{
    background: #FFFFFF !important;
    border: 1px solid #E5DDD2 !important;
    border-radius: 14px !important;
    margin-top: 0.85rem !important;
}}
details[data-testid="stExpander"] summary p {{
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    color: #2B2521 !important;
}}
</style>
"""
    st.html(css_raw)


artifact, opt = load_artifacts()

# Session state defaults
if "lang" not in st.session_state:
    st.session_state["lang"] = "ar"
if "listing_mode_val" not in st.session_state:
    st.session_state["listing_mode_val"] = "sell"
if "finishing_level" not in st.session_state:
    st.session_state["finishing_level"] = "standard"
if "selected_amenities" not in st.session_state:
    st.session_state["selected_amenities"] = ["AC", "BA", "CP", "SE"]
if "is_furnished_val" not in st.session_state:
    st.session_state["is_furnished_val"] = False
if "vision_result" not in st.session_state:
    st.session_state["vision_result"] = None
if "manual_gemini_key" not in st.session_state:
    st.session_state["manual_gemini_key"] = ""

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

# Main Two-Column Asymmetric Layout — vertically centered so valuation & summary cards balance the form
col_form, col_result = st.columns([1.35, 1.0], gap="large", vertical_alignment="center")

with col_form:
    with st.container(border=True):
        # Clean symmetrical Buy / Monthly Rent toggle buttons (fixes RTL segmented border glitch)
        st.html(f'<div class="mode-label-title">{t["mode_label"]}</div>')
        mode_c1, mode_c2 = st.columns(2, gap="small")
        cur_mode = st.session_state["listing_mode_val"]
        with mode_c1:
            if st.button(
                t["sell"],
                type="primary" if cur_mode == "sell" else "secondary",
                use_container_width=True,
                key="mode_sell_btn",
            ):
                if cur_mode != "sell":
                    st.session_state["listing_mode_val"] = "sell"
                    st.rerun()
        with mode_c2:
            if st.button(
                t["rent"],
                type="primary" if cur_mode == "rent" else "secondary",
                use_container_width=True,
                key="mode_rent_btn",
            ):
                if cur_mode != "rent":
                    st.session_state["listing_mode_val"] = "rent"
                    st.rerun()
        mode_label = st.session_state["listing_mode_val"]

        # Optional Property Photo Vision Analysis
        st.html(f'<div class="section-spacer"></div><div class="section-heading">{t["sec_photos"]}</div>')
        st.html(f'<div class="photo-hint">{t["photos_hint"]}</div>')

        uploaded_files = st.file_uploader(
            t["upload_label"],
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        env_or_secret_key = resolve_gemini_key()
        active_key = env_or_secret_key or st.session_state["manual_gemini_key"].strip()

        if uploaded_files:
            thumbs = st.columns(min(len(uploaded_files), 3))
            for idx, uf in enumerate(uploaded_files[:3]):
                with thumbs[idx]:
                    st.image(uf, use_container_width=True)

            if not env_or_secret_key:
                with st.expander(t["key_expander"], expanded=(not bool(active_key))):
                    manual_key = st.text_input(
                        "Gemini API Key",
                        value=st.session_state["manual_gemini_key"],
                        type="password",
                        placeholder=t["key_placeholder"],
                        label_visibility="collapsed",
                    )
                    st.session_state["manual_gemini_key"] = manual_key
                    active_key = manual_key.strip()
                    st.caption(t["key_help"])

            btn_c1, btn_c2 = st.columns([2, 1]) if st.session_state["vision_result"] else (st.container(), None)
            with btn_c1:
                if st.button(t["analyze_btn"], type="primary", use_container_width=True, key="analyze_photos_btn"):
                    if not active_key:
                        st.warning(t["err_no_key"])
                    else:
                        with st.spinner(t["analyzing"]):
                            try:
                                img_payload = [(f.name, f.getvalue()) for f in uploaded_files[:3]]
                                res = analyze_property_images(img_payload, api_key=active_key)
                                if not res["is_property_photo"]:
                                    st.warning(t["err_not_prop"])
                                else:
                                    st.session_state["vision_result"] = res
                                    st.session_state["finishing_level"] = res["finishing_level"]
                                    st.session_state["is_furnished_val"] = res["is_furnished"]
                                    merged_am = sorted(set(st.session_state["selected_amenities"]) | set(res["detected_amenities"]))
                                    st.session_state["selected_amenities"] = merged_am
                                    st.rerun()
                            except RuntimeError as exc:
                                msg = str(exc)
                                if "QUOTA_EXCEEDED" in msg:
                                    st.error(t["err_quota"])
                                elif "INVALID_API_KEY" in msg:
                                    st.error(t["err_invalid_key"])
                                else:
                                    st.error(t["err_generic"])
                            except Exception:
                                st.error(t["err_generic"])
            if btn_c2 is not None:
                with btn_c2:
                    if st.button(t["clear_btn"], type="secondary", use_container_width=True, key="clear_vision_btn"):
                        st.session_state["vision_result"] = None
                        st.session_state["finishing_level"] = "standard"
                        st.rerun()
        elif st.session_state["vision_result"] is not None:
            if st.button(t["clear_btn"], type="secondary", key="clear_vision_only_btn"):
                st.session_state["vision_result"] = None
                st.session_state["finishing_level"] = "standard"
                st.rerun()

        # Location Section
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

        # Property Specs Section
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
            finishing_level = st.selectbox(
                t["finishing"],
                options=FINISHING_ORDER,
                index=FINISHING_ORDER.index(st.session_state["finishing_level"]),
                format_func=lambda f: f"{FINISHING_LEVELS[f][lang]} ({FINISHING_LEVELS[f]['delta_label']})",
                key="finishing_select",
            )
            st.session_state["finishing_level"] = finishing_level

        sp_r2_c1, sp_r2_c2, sp_r2_c3 = st.columns(3, gap="medium")
        with sp_r2_c1:
            size = st.number_input(t["size"], min_value=15, max_value=3000, value=150, step=5)
        with sp_r2_c2:
            bedrooms = st.number_input(t["bedrooms"], min_value=0, max_value=12, value=3, step=1)
        with sp_r2_c3:
            bathrooms = st.number_input(t["bathrooms"], min_value=1, max_value=12, value=2, step=1)

        is_furnished = st.toggle(t["furnished"], key="is_furnished_val")

        # Amenities Section
        st.html(f'<div class="section-spacer"></div><div class="section-heading">{t["sec_amenities"]}</div>')

        amenity_keys = opt["top_amenity_keys"]
        amenities_meta = opt["amenities"]

        selected_amenity_list = st.pills(
            t["sec_amenities"],
            options=amenity_keys,
            selection_mode="multi",
            format_func=lambda code: amenities_meta[code]["ar"] if lang == "ar" else amenities_meta[code]["en"],
            label_visibility="collapsed",
            key="selected_amenities",
        )
        selected_set = set(selected_amenity_list or [])
        amenity_rank = len(selected_set)

        st.html('<div style="height: 0.35rem;"></div>')
        st.button(t["cta"], type="primary", use_container_width=True, key="main_cta_btn")

# Live Valuation Calculation
lat = dist_info["lat"]
lon = dist_info["lon"]
dist_km = dist_info["distance_km"]
finishing_meta = FINISHING_LEVELS[finishing_level]
finishing_multiplier = float(finishing_meta["multiplier"])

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
point, low, high, base_point = predict_price(bundle, row_df, finishing_multiplier=finishing_multiplier)
price_per_sqm = point / max(float(size), 1.0)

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

# Build optional Vision Assessment block inside the Valuation Card
vision_html = ""
vres = st.session_state.get("vision_result")
if vres:
    v_summary = vres["summary_ar"] if lang == "ar" else vres["summary_en"]
    v_highlights = vres["highlights_ar"] if lang == "ar" else vres["highlights_en"]
    tags_html = "".join(f'<span class="vision-tag">{h}</span>' for h in v_highlights)
    base_line = (
        f'<div class="base-note">{t["base_vs_adj"]}: {base_point:,.0f} {t["currency"]}</div>'
        if finishing_multiplier != 1.0
        else ""
    )
    vision_html = f"""
    <div class="vision-box">
        <div class="vision-top">
            <span class="vision-title">{t['vision_badge_title']} · {finishing_meta[lang]} ({finishing_meta['delta_label']})</span>
            <span class="vision-pill">{vres['finishing_score']}/10</span>
        </div>
        <div class="vision-summary">{v_summary}</div>
        <div class="vision-tags">{tags_html}</div>
        {base_line}
    </div>
    """
elif finishing_multiplier != 1.0:
    vision_html = f"""
    <div class="vision-box">
        <div class="vision-top">
            <span class="vision-title">{t['finishing']}: {finishing_meta[lang]}</span>
            <span class="vision-pill">{finishing_meta['delta_label']}</span>
        </div>
        <div class="base-note" style="margin-top:0;">{t['base_vs_adj']}: {base_point:,.0f} {t['currency']}</div>
    </div>
    """

with col_result:
    st.html(
        f"""
        <div class="val-card">
            <div class="val-eyebrow">{t['val_eyebrow']}</div>
            <div class="val-price">{point:,.0f} <span class="val-unit">{t['currency']}{unit_suffix}</span></div>
            <div class="val-short">{format_short_price(point, lang)}{unit_suffix}</div>
            {vision_html}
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
                <span class="summary-k">{t['finishing']}</span>
                <span class="summary-v">{finishing_meta[lang]} ({finishing_meta['delta_label']})</span>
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
