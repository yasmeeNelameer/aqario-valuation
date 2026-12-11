# عقاريو · AQARIO — Egypt Real Estate Valuation (UI + API)

نظام تقييم عقاري ذكي لموقع **عقاريو (Aqario)** لتقدير أسعار البيع والإيجار الشهري في **جميع محافظات مصر (27 محافظة + الساحل الشمالي)**، جاهز بطريقين:
1. **واجهة تفاعلية (Streamlit)** جاهزة للتضمين (`<iframe>`) مباشرة داخل موقع عقاريو.
2. **واجهة برمجية (FastAPI)** جاهزة للربط مع أي Frontend (React / Next.js / HTML / Flutter).

---

## التشغيل محلياً (Local)

- **تشغيل واجهة Streamlit:**
  ```powershell
  .venv\Scripts\streamlit.exe run streamlit_app.py --server.port 8501
  ```
- **تشغيل FastAPI (مع صفحة التوثيق `/docs`):**
  ```powershell
  .venv\Scripts\uvicorn.exe api:app --reload --port 8000
  ```

---

## الطريق الأول: رفع الواجهة على Streamlit Cloud وتضمينها في عقاريو

1. ارفعي المشروع على **GitHub Repository** (الـ Repository جاهز للـ push).
2. ادخلي على https://share.streamlit.io وسجّلي بحساب GitHub.
3. اضغطي **Create app** ← اختاري المشروع والفرع `main` ← ملف التشغيل `streamlit_app.py`.
4. من **Advanced settings** اختاري **Python 3.12** ثم **Deploy**.
5. بعد ما يطلعلك الرابط (مثلاً `https://aqario-valuation.streamlit.app`) حطيه في صفحة **"قيّم عقارك"** في موقع عقاريو بالكود ده:
   ```html
   <iframe
     src="https://aqario-valuation.streamlit.app/?embed=true"
     style="width: 100%; height: 920px; border: none; border-radius: 16px;"
     title="تقييم عقارات مصر - عقاريو"
   ></iframe>
   ```

---

## الطريق الثاني: رفع الـ FastAPI على Render وربطه بـ Frontend عقاريو

1. ادخلي على https://render.com وسجّلي بحساب GitHub.
2. اضغطي **New +** ← **Blueprint** (أو **Web Service**) واختاري نفس الـ GitHub Repository.
3. Render هيقرأ ملف `render.yaml` تلقائياً (Python 3.12 + `uvicorn api:app`)، اضغطي **Apply / Create Web Service**.
4. بعد ما يشتغل هيطلعلك رابط زي `https://aqario-valuation-api.onrender.com` (وتقدري تجربي الـ API على `/docs`).
5. كود الربط من JavaScript / React داخل موقع عقاريو:
   ```javascript
   const res = await fetch("https://aqario-valuation-api.onrender.com/predict", {
     method: "POST",
     headers: { "Content-Type": "application/json" },
     body: JSON.stringify({
       listing_type: "sell", // أو "rent"
       property_type: "Apartment",
       region: "Cairo",
       city: "New Cairo City",
       district: "The 5th Settlement",
       compound: "Mivida",
       size: 150,
       bedrooms: 3,
       bathrooms: 2,
       is_furnished: false,
       amenities: ["AC", "BA", "CP", "SE"]
     })
   });
   const data = await res.json();
   console.log(data.estimated_price_egp, data.min_price_egp, data.max_price_egp, data.price_per_sqm_egp);
   ```
