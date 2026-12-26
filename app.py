"""Dashboard: python -m streamlit run app.py"""
import pandas as pd
import plotly.express as px
import streamlit as st

from train import ALL, CATEGORY, TARGET, category_from_hpv, evaluate, load_data

st.set_page_config(page_title="Ekspresi Cyclin D1 pada Kanker Serviks", layout="wide")


@st.cache_resource(show_spinner="Melatih dan menguji model...")
def build():
    df = load_data()
    return df, evaluate(df)


df, r = build()
st.title("Prediksi ekspresi Cyclin D1 pada kanker serviks")
st.caption("Proyek pembelajaran dengan 31 sampel. Bukan alat diagnosis medis.")
predict, data_tab, model_tab = st.tabs(["Prediksi", "Analisis data", "Performa model"])

with predict:
    a, b, c = st.columns(3)
    hpv = a.slider("HPV positif (%)", 0, 100, 45)
    mutasi = b.radio("Status onkogen", ["Wild", "Mutation"], horizontal=True)
    onkogen = c.selectbox("Jenis mutasi", ["Tidak ada", "E6", "E7"],
                          disabled=mutasi == "Wild")
    kategori = category_from_hpv(hpv)
    st.caption(f"Kategori dihitung otomatis dari persentase HPV: "
               f"{list(CATEGORY)[kategori]} (batas perkiraan dari data: 10% dan 50%).")
    row = pd.DataFrame([{"HPV": hpv, "Kategori": kategori, "Mutasi": int(mutasi == "Mutation"),
                         "Onkogen": onkogen if mutasi == "Mutation" else "Tidak ada"}])[ALL]
    p = float(r["model"].predict_proba(row)[0, 1])
    x, y_ = st.columns(2)
    x.metric("Skor model: ekspresi kuat", f"{p:.0%}")
    y_.metric("Skor model: ekspresi lemah", f"{1 - p:.0%}")
    kuat = p >= 0.5
    (st.warning if kuat else st.success)(
        f"Kesimpulan: pola data ini lebih mirip ekspresi Cyclin D1 "
        f"**{'kuat' if kuat else 'lemah'}** (skor {max(p, 1 - p):.0%}). "
        "Ini hubungan pola pada 31 sampel, bukan diagnosis.")
    if not 35 <= hpv <= 70 and hpv >= 10:
        st.caption("Persentase HPV ini di luar rentang yang ada di data untuk kelompok '+' dan '++'.")

with data_tab:
    label = df[TARGET].map({0: "Lemah (IRS 1)", 1: "Kuat (IRS 2)"})
    st.dataframe(label.value_counts().rename("Jumlah sampel"))
    fig = px.strip(df.assign(Ekspresi=label), x="HPV", y="Ekspresi", color="Ekspresi",
                   title="Persentase HPV dan ekspresi Cyclin D1", labels={"HPV": "HPV positif (%)"})
    fig.add_vline(x=50, line_dash="dash", annotation_text="50%")
    st.plotly_chart(fig)
    cat = pd.crosstab(df.Kategori.map({v: k for k, v in CATEGORY.items()}), label)
    st.write("Kategori dan ekspresi (kategori diturunkan dari persentase HPV):")
    st.dataframe(cat)
    mut = pd.crosstab(df.Onkogen, label)
    st.write("Jenis mutasi dan ekspresi:")
    st.dataframe(mut)

with model_tab:
    st.metric("Akurasi leave-one-out (model dipakai)", f"{r['loo_accuracy']:.1%}")
    st.info("Kesimpulan: dengan 31 sampel, angka ini punya ketidakpastian besar (satu sampel "
            "salah mengubah akurasi sekitar 3 poin). Hampir semua informasi berasal dari "
            "persentase HPV, bukan dari status mutasi.")
    st.subheader("Perbandingan model: 5-fold diulang 20 kali")
    st.dataframe(r["table"].round(3), hide_index=True)
    cm = r["loo_confusion"]
    st.plotly_chart(px.imshow(cm, x=["Lemah", "Kuat"], y=["Lemah", "Kuat"], text_auto=True,
                              color_continuous_scale="Blues", title="Confusion matrix (leave-one-out)",
                              labels={"x": "Prediksi", "y": "Aktual"}))
    coef = r["coef"]
    st.plotly_chart(px.bar(x=coef.values, y=coef.index, orientation="h",
                           title="Koefisien Logistic Regression (fitur terstandar)",
                           labels={"x": "Koefisien", "y": "Fitur"}))
