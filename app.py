"""
Dashboard Business Intelligence
Karakteristik Konsumsi Pangan Kabupaten/Kota dan Klasifikasi Kerentanan Pangan
dengan Decision Tree (data Bapanas 2021-2025)

Dashboard hanya MERANGKUM hasil eksperimen. Semua angka dibaca dari folder
dashboard_data (hasil export_dashboard_data.py), tidak ada analisis baru.

Jalankan:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).parent / "dashboard_data"
WARNA = {"Rentan": "#D64545", "Sedang": "#E8A838", "Aman": "#3C9D5D"}
URUTAN = ["Rentan", "Sedang", "Aman"]

st.set_page_config(page_title="Dashboard BI Konsumsi Pangan", page_icon="🌾", layout="wide")


@st.cache_data
def muat_data():
    df = pd.read_csv(DATA_DIR / "observasi.csv")
    df["Prediksi"] = df["Prediksi"].fillna("")
    imp = pd.read_csv(DATA_DIR / "feature_importance.csv")
    with open(DATA_DIR / "metrik.json", encoding="utf-8") as f:
        metrik = json.load(f)
    aturan = (DATA_DIR / "aturan_pohon.txt").read_text(encoding="utf-8")
    return df, imp, metrik, aturan


try:
    df, imp, M, aturan = muat_data()
except FileNotFoundError:
    st.error("Folder 'dashboard_data' tidak ditemukan. Jalankan export_dashboard_data.py "
             "di Colab, lalu ekstrak dashboard_data.zip di folder yang sama dengan app.py.")
    st.stop()

PROP_COLS = [c for c in df.columns if c.startswith("Prop_")]
NAMA = {c: c.replace("Prop_", "") for c in PROP_COLS}


def pct(x, d=2):
    return f"{x * 100:.{d}f}%".replace(".", ",")


def angka(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


# ---------------------------- Sidebar (filter) -------------------------------
st.sidebar.header("Filter")
tahun_all = sorted(df["Tahun"].unique())
pilih_tahun = st.sidebar.multiselect("Tahun", tahun_all, default=tahun_all)
prov_all = sorted(df["Provinsi"].dropna().unique())
pilih_prov = st.sidebar.multiselect("Provinsi", prov_all, default=prov_all)
st.sidebar.caption("Filter berlaku untuk tab Karakteristik Konsumsi dan Klasifikasi. "
                   "Metrik model dihitung pada data uji dan tidak berubah oleh filter.")

dff = df[df["Tahun"].isin(pilih_tahun) & df["Provinsi"].isin(pilih_prov)]

# ---------------------------- Header -----------------------------------------
st.title("Dashboard Konsumsi Pangan dan Klasifikasi Kerentanan Pangan")
st.caption("Kabupaten/kota di Indonesia, 2021-2025 | Sumber data: Badan Pangan Nasional | "
           "Algoritma: Decision Tree | Kategori Rentan, Sedang, dan Aman adalah kategori operasional "
           "berdasarkan Indeks Keragaman Konsumsi Pangan, bukan status kerentanan pangan resmi.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Ringkasan", "Karakteristik Konsumsi", "Klasifikasi Kerentanan", "Kinerja Model"])

# ---------------------------- Tab 1: Ringkasan -------------------------------
with tab1:
    c = st.columns(6)
    c[0].metric("Observasi", f"{M['n_observasi']:,}".replace(",", "."))
    c[1].metric("Kabupaten/Kota", M["n_kabupaten_kota"])
    c[2].metric("Kelompok Pangan", M["n_kelompok_pangan"])
    c[3].metric("Accuracy (uji)", pct(M["uji"]["accuracy"]))
    c[4].metric("Macro F1 (uji)", pct(M["uji"]["macro_f1"]))
    c[5].metric("Aturan Klasifikasi", M["n_aturan"])

    kiri, kanan = st.columns(2)
    with kiri:
        rata = df[PROP_COLS].mean().rename(index=NAMA).sort_values()
        fig = px.bar(rata, orientation="h", labels={"value": "Rata-rata proporsi", "index": ""},
                     title="Rata-rata Proporsi Kelompok Pangan")
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, width="stretch")
    with kanan:
        dist = df["Kategori"].value_counts().reindex(URUTAN).reset_index()
        dist.columns = ["Kategori", "Jumlah"]
        fig = px.pie(dist, names="Kategori", values="Jumlah", hole=0.5,
                     color="Kategori", color_discrete_map=WARNA,
                     title="Sebaran Kategori Seluruh Observasi")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")

    st.info(
        f"Padi-Padian menjadi pemisah pertama pada simpul akar dengan batas proporsi "
        f"{angka(M['ambang_akar'], 3)}. Batas kuantil data latih: Q33 = {angka(M['q33'], 3)} "
        f"dan Q66 = {angka(M['q66'], 3)}." if M["variabel_akar"] == "Padi-Padian" else
        f"Pemisah pertama pada simpul akar: {M['variabel_akar']} (batas {angka(M['ambang_akar'], 3)}). "
        f"Batas kuantil data latih: Q33 = {angka(M['q33'], 3)} dan Q66 = {angka(M['q66'], 3)}.")

# ---------------------------- Tab 2: Karakteristik ---------------------------
with tab2:
    st.subheader("Karakteristik konsumsi pangan")
    if dff.empty:
        st.warning("Tidak ada data untuk filter yang dipilih.")
    else:
        kiri, kanan = st.columns(2)
        with kiri:
            r = dff[PROP_COLS].mean().rename(index=NAMA).sort_values()
            fig = px.bar(r, orientation="h", labels={"value": "Rata-rata proporsi", "index": ""},
                         title="Rata-rata Proporsi per Kelompok Pangan")
            fig.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig, width="stretch")
        with kanan:
            t = dff.groupby("Tahun")["Indeks_Keragaman"].mean().reset_index()
            fig = px.line(t, x="Tahun", y="Indeks_Keragaman", markers=True,
                          title="Rata-rata Indeks Keragaman per Tahun")
            fig.update_xaxes(dtick=1)
            fig.update_layout(height=400)
            st.plotly_chart(fig, width="stretch")

        pt = dff.groupby("Tahun")[PROP_COLS].mean().rename(columns=NAMA).reset_index()
        pt = pt.melt(id_vars="Tahun", var_name="Kelompok", value_name="Proporsi")
        fig = px.bar(pt, x="Tahun", y="Proporsi", color="Kelompok",
                     title="Komposisi Rata-rata Proporsi Kelompok Pangan per Tahun")
        fig.update_xaxes(dtick=1)
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")

        pv = dff.groupby("Provinsi")["Indeks_Keragaman"].mean().sort_values()
        fig = px.bar(pv, orientation="h", labels={"value": "Rata-rata Indeks Keragaman", "Provinsi": ""},
                     title="Rata-rata Indeks Keragaman per Provinsi")
        fig.update_layout(showlegend=False, height=max(400, 22 * len(pv)))
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Kabupaten/kota dengan konsumsi tertinggi dan terendah**")
        pilihan = {"Total Konsumsi": "Total_Konsumsi", "Indeks Keragaman": "Indeks_Keragaman",
                   **{f"Proporsi {NAMA[c]}": c for c in PROP_COLS}}
        k1, k2 = st.columns([2, 1])
        nama_ukuran = k1.selectbox("Ukuran", list(pilihan.keys()))
        top_n = k2.slider("Jumlah baris", 5, 20, 10)
        kolom = pilihan[nama_ukuran]

        rk = (dff.groupby(["Kabupaten_Kota", "Provinsi"], as_index=False)[kolom].mean()
              .rename(columns={kolom: nama_ukuran}))

        def tabel_peringkat(data):
            data = data.reset_index(drop=True)
            data.insert(0, "Peringkat", data.index + 1)
            return data.round(4)

        t1, t2 = st.columns(2)
        with t1:
            st.markdown(f"Tertinggi ({top_n})")
            st.dataframe(tabel_peringkat(rk.sort_values(nama_ukuran, ascending=False).head(top_n)),
                         width="stretch", hide_index=True)
        with t2:
            st.markdown(f"Terendah ({top_n})")
            st.dataframe(tabel_peringkat(rk.sort_values(nama_ukuran, ascending=True).head(top_n)),
                         width="stretch", hide_index=True)
        st.caption("Nilai adalah rata-rata pada tahun yang dipilih di sidebar. "
                   "Jika semua tahun dipilih, nilainya adalah rata-rata 2021-2025.")

        with st.expander("Statistik deskriptif proporsi dan indeks"):
            ds = dff[PROP_COLS + ["Indeks_Keragaman"]].rename(columns=NAMA).describe().T
            st.dataframe(ds.round(4), width="stretch")

# ---------------------------- Tab 3: Klasifikasi -----------------------------
with tab3:
    st.subheader("Sebaran kategori Rentan, Sedang, dan Aman")
    if dff.empty:
        st.warning("Tidak ada data untuk filter yang dipilih.")
    else:
        kiri, kanan = st.columns(2)
        with kiri:
            d = dff["Kategori"].value_counts().reindex(URUTAN).fillna(0).reset_index()
            d.columns = ["Kategori", "Jumlah"]
            fig = px.pie(d, names="Kategori", values="Jumlah", hole=0.5,
                         color="Kategori", color_discrete_map=WARNA, title="Proporsi Kategori")
            fig.update_layout(height=380)
            st.plotly_chart(fig, width="stretch")
        with kanan:
            dt = dff.groupby(["Tahun", "Kategori"]).size().reset_index(name="Jumlah")
            fig = px.bar(dt, x="Tahun", y="Jumlah", color="Kategori",
                         color_discrete_map=WARNA, category_orders={"Kategori": URUTAN},
                         title="Jumlah Observasi per Kategori dan Tahun")
            fig.update_xaxes(dtick=1)
            fig.update_layout(height=380)
            st.plotly_chart(fig, width="stretch")

        dp = dff.groupby(["Provinsi", "Kategori"]).size().reset_index(name="Jumlah")
        urut = dff.groupby("Provinsi").size().sort_values().index.tolist()
        fig = px.bar(dp, y="Provinsi", x="Jumlah", color="Kategori", orientation="h",
                     color_discrete_map=WARNA, category_orders={"Kategori": URUTAN, "Provinsi": urut},
                     title="Kategori per Provinsi")
        fig.update_layout(height=max(400, 22 * len(urut)))
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Data kabupaten/kota**")
        cari = st.text_input("Cari kabupaten/kota")
        tabel = dff[["Tahun", "Provinsi", "Kabupaten_Kota", "Indeks_Keragaman", "Kategori"]]
        if cari:
            tabel = tabel[tabel["Kabupaten_Kota"].str.contains(cari, case=False, na=False)]
        st.dataframe(tabel.sort_values(["Kabupaten_Kota", "Tahun"]).round(4),
                     width="stretch", hide_index=True)

# ---------------------------- Tab 4: Kinerja model ---------------------------
with tab4:
    st.subheader("Kinerja algoritma Decision Tree")
    p = M["parameter"]
    st.caption(f"Kriteria: {p['criterion']} | max_depth: {p['max_depth']} | "
               f"min_samples_split: {p['min_samples_split']} | Data latih: {M['n_latih']} | "
               f"Data uji: {M['n_uji']}")

    c = st.columns(4)
    c[0].metric("Accuracy", pct(M["uji"]["accuracy"]))
    c[1].metric("Macro Precision", pct(M["uji"]["macro_precision"]))
    c[2].metric("Macro Recall", pct(M["uji"]["macro_recall"]))
    c[3].metric("Macro F1-Score", pct(M["uji"]["macro_f1"]))

    pembanding = pd.DataFrame({
        "Skenario": ["Data uji", "Validasi silang (5-fold)", "Baseline kelas mayoritas"],
        "Accuracy": [M["uji"]["accuracy"], M["cv"]["accuracy"], M["baseline"]["accuracy"]],
        "Macro F1": [M["uji"]["macro_f1"], M["cv"]["macro_f1"], M["baseline"]["macro_f1"]],
    }).melt(id_vars="Skenario", var_name="Metrik", value_name="Nilai")
    fig = px.bar(pembanding, x="Skenario", y="Nilai", color="Metrik", barmode="group",
                 text=pembanding["Nilai"].map(lambda v: pct(v)),
                 title="Accuracy dan Macro F1-Score per Skenario")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_layout(height=400)
    st.plotly_chart(fig, width="stretch")

    kiri, kanan = st.columns(2)
    with kiri:
        cm = pd.DataFrame(M["confusion_matrix"], index=M["labels"], columns=M["labels"])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                        title="Confusion Matrix (Data Uji)")
        fig.update_layout(height=400)
        st.plotly_chart(fig, width="stretch")
    with kanan:
        pk = pd.DataFrame(M["per_kelas"]).T.loc[URUTAN].reset_index()
        pk = pk.rename(columns={"index": "Kategori", "precision": "Precision",
                                "recall": "Recall", "f1": "F1-Score"})
        pkm = pk.melt(id_vars="Kategori", value_vars=["Precision", "Recall", "F1-Score"],
                      var_name="Metrik", value_name="Nilai")
        fig = px.bar(pkm, x="Kategori", y="Nilai", color="Metrik", barmode="group",
                     category_orders={"Kategori": URUTAN}, title="Metrik per Kategori")
        fig.update_yaxes(range=[0, 1])
        fig.update_layout(height=400)
        st.plotly_chart(fig, width="stretch")

    fi = imp.sort_values("Importance")
    fig = px.bar(fi, x="Importance", y="Kelompok", orientation="h",
                 title="Feature Importance Kelompok Pangan")
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

    gambar = DATA_DIR / "Pohon_Keputusan.png"
    if gambar.exists():
        with st.expander("Pohon keputusan"):
            st.image(str(gambar), width="stretch")
    with st.expander(f"Aturan klasifikasi ({M['n_aturan']} aturan)"):
        st.code(aturan, language="text")

    st.warning(
        "Label target dibentuk dari Indeks Keragaman yang dihitung dari delapan proporsi kelompok "
        "pangan yang sama dengan fitur model, sehingga hasil dibaca sebagai kemampuan model "
        "mengenali kembali kategori keragaman konsumsi, bukan penetapan status kerentanan pangan resmi.")
