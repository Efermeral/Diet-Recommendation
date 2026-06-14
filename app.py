import streamlit as st
import pandas as pd
import numpy as np

# IMPORT BACKEND
from backend.preprocessing import normalize_data
from backend.clustering import perform_kmeans
from backend.evaluation import evaluate_clustering

st.set_page_config(page_title="Diet Recommendation System", layout="wide", page_icon="🥗")

# =========================
# UI STYLE
# =========================
st.markdown("""
<style>
.main-title {font-size:38px; font-weight:800; color:#2c3e50; margin-bottom: 0px;}
.sub-title {font-size:18px; color:#7f8c8d; margin-bottom: 30px;}
.rekomendasi-card {
    background-color: #f8f9fa;
    padding: 20px;
    border-radius: 12px;
    border-left: 6px solid #22a6b3;
    margin-bottom: 15px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
}
.rekomendasi-highlight {
    background-color: #fff8e1;
    padding: 20px;
    border-radius: 12px;
    border-left: 6px solid #ffc107;
    margin-bottom: 15px;
    color: #856404;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
}
.info-text { font-size: 15px; color: #555; }
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown('<div class="main-title">🥗 Diet Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Temukan kombinasi makanan terbaik sesuai dengan tujuan kesehatan Anda!</div>', unsafe_allow_html=True)

# =========================
# SIDEBAR (PENGATURAN)
# =========================
st.sidebar.header("⚙️ Mulai Di Sini")
st.sidebar.write("Silakan masukkan data dan pilih tujuan Anda.")

file = st.sidebar.file_uploader("1. Upload Data Makanan (CSV)", type=["csv"])

diet_goals = st.sidebar.multiselect(
    "2. Apa Tujuan Diet Anda?",
    ["Kalori Rendah", "Tinggi Protein", "Rendah Lemak", "Rendah Karbohidrat"],
    placeholder="Pilih satu atau lebih..."
)

with st.sidebar.expander("Pengaturan Lanjutan (Opsional)"):
    k = st.slider("Jumlah Variasi Kelompok Makanan", 2, 8, 3, help="Sistem akan membagi makanan ke dalam jumlah kelompok ini.")

run = st.sidebar.button("🚀 Cari Rekomendasi Saya", use_container_width=True, type="primary")

# ---------------------------------------------------------
# PENAMBAHAN LINK GITHUB DI SIDEBAR DENGAN MARKDOWN & BADGE
# ---------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ Contoh Data")
st.sidebar.info("Download data di bawah ini jika belum memiliki file CSV.")
st.sidebar.link_button("Klik untuk melihat data", "https://github.com/Efermeral/Nutritional-Data.git")

# =========================
# MAIN APP
# =========================
if not file:
    # Tampilan selamat datang jika belum ada file
    st.info("👋 Selamat datang! Silakan upload file data makanan Anda di menu sebelah kiri untuk memulai.")
    st.image("https://www.ekahospital.com/storage/gallery/1675131939-Diet-seimbang-(2)-(2).jpg", use_container_width=True)

if file and run:
    with st.spinner('Menganalisis kandungan gizi makanan Anda...'):
        try:
            # 1. Mencoba membaca data CSV
            df = pd.read_csv(file)
            
            # Validasi 1: Memastikan file tidak kosong
            if df.empty:
                st.error("❌ Gagal memproses: File CSV yang Anda unggah kosong.")
                st.stop() # Menghentikan eksekusi kode di bawahnya
                
            # Validasi 2: Memastikan jumlah kolom tepat 5
            if 2 > len(df.columns) <= 5:
                st.error("❌ Format file tidak sesuai!.\n\nPastikan data yang Anda masukkan memiliki urutan kolom berikut:\n1. **Nama Makanan**, 2. **Kalori**, 3. **Protein**, 4. **Lemak**, 5. **Karbohidrat**")
                st.stop()
                
            name_column = df.columns[0]
            feature_columns = df.columns[1:]
            selected_features = list(feature_columns)
            
            # Validasi 3: Memastikan kolom fitur nutrisi hanya berisi angka
            try:
                df[selected_features] = df[selected_features].apply(pd.to_numeric)
            except ValueError:
                st.error("❌ Tipe data salah: Kolom nutrisi (Kalori, Protein, Lemak, Karbohidrat) harus berisi angka. Pastikan tidak ada teks/huruf pada data tersebut.")
                st.stop()

            # Membersihkan index jika data sudah valid
            df.index = np.arange(1, len(df) + 1)
            
            # PROSES BACKEND
            df_norm, X_scaled = normalize_data(df, selected_features)
            labels = perform_kmeans(X_scaled, k)
            
            # Menambahkan hasil cluster ke dataframe utama
            df["Kelompok"] = np.array(labels) + 1
            df_norm["Kelompok"] = np.array(labels) + 1
            
            # Perhitungan ringkasan rata-rata gizi per kelompok
            cluster_summary = df.groupby("Kelompok")[selected_features].mean()
            global_mean = df[selected_features].mean()

        except pd.errors.EmptyDataError:
            st.error("❌ File CSV yang diunggah tidak memiliki data atau rusak. Silakan periksa kembali file Anda.")
            st.stop()
        except pd.errors.ParserError:
            st.error("❌ Gagal membaca CSV. Pastikan file Anda menggunakan format CSV yang benar (dipisahkan dengan koma).")
            st.stop()
        except Exception as e:
            st.error(f"❌ Terjadi kesalahan yang tidak terduga: {e}")
            st.stop()

    # =========================
    # HASIL DENGAN SISTEM TAB
    # =========================
    st.success("Analisis selesai! Berikut adalah hasil yang dirancang khusus untuk Anda.")
    
    # Membuat 4 Tab
    tab1, tab2, tab3, tab4 = st.tabs([
        "💡 Main Recommendations", 
        "🍱 Menu Selection List", 
        "📊 Nutritional Comparison", 
        "⚙️ Evaluations"
    ])

    # ---------------- TAB 1: Main Recommendations ----------------
    with tab1:
        st.subheader("🎯 Makanan Terbaik Untuk Tujuan Anda")
        
        if not diet_goals:
            st.warning("Anda belum memilih tujuan diet. Silakan pilih di menu samping agar kami bisa memberikan rekomendasi yang spesifik!")
        else:
            cols_lower = {col.lower(): col for col in cluster_summary.columns}
            
            for goal in diet_goals:
                best_cluster = None
                val = 0
                
                # Logika pencarian nilai terbaik
                if goal == "Kalori Rendah" and "kalori" in cols_lower:
                    col_name = cols_lower["kalori"]
                    best_cluster = cluster_summary[col_name].idxmin()
                    val = cluster_summary[col_name].min()
                elif goal == "Tinggi Protein" and "protein" in cols_lower:
                    col_name = cols_lower["protein"]
                    best_cluster = cluster_summary[col_name].idxmax()
                    val = cluster_summary[col_name].max()
                elif goal == "Rendah Lemak" and "lemak" in cols_lower:
                    col_name = cols_lower["lemak"]
                    best_cluster = cluster_summary[col_name].idxmin()
                    val = cluster_summary[col_name].min()
                elif goal == "Rendah Karbohidrat" and "karbohidrat" in cols_lower:
                    col_name = cols_lower["karbohidrat"]
                    best_cluster = cluster_summary[col_name].idxmin()
                    val = cluster_summary[col_name].min()
                
                if best_cluster is not None:
                    st.markdown(f"""
                    <div class="rekomendasi-highlight">
                        <h4 style="margin-top:0px;">Untuk: {goal}</h4>
                        <p class="info-text">Kami sangat menyarankan Anda untuk memilih makanan dari <b>Kelompok {best_cluster}</b>.<br>
                        <i>Alasan: Kelompok ini memiliki kandungan {col_name} paling optimal (Rata-rata: {val:.1f} per porsi).</i></p>
                    </div>
                    """, unsafe_allow_html=True)
                    
        st.write("---")
        st.subheader("💡 Ringkasan Semua Kelompok Makanan")
        for c in cluster_summary.index:
            row = cluster_summary.loc[c]
            dominant = [col for col in selected_features if row[col] > global_mean[col]]
            
            if dominant:
                karakteristik = "Kaya akan: <b>" + ", ".join(dominant) + "</b>"
            else:
                karakteristik = "<b>Gizi Seimbang / Cocok untuk diet ringan</b>"
                
            st.markdown(f"""
            <div class="rekomendasi-card">
                <b>Kelompok {c}</b><br>
                {karakteristik}
            </div>
            """, unsafe_allow_html=True)

    # ---------------- TAB 2: Menu List ----------------
    with tab2:
        st.subheader("Pilih Kelompok untuk Melihat Menu")
        st.write("Klik pada salah satu kelompok di bawah ini untuk melihat daftar makanan apa saja yang ada di dalamnya.")
        
        for c in sorted(df["Kelompok"].unique()):
            with st.expander(f"🛒 Buka Daftar Makanan di Kelompok {c}"):
                makanan = df[df["Kelompok"] == c][name_column]
                # Menampilkan makanan dalam bentuk grid/kolom agar lebih rapi
                cols = st.columns(3)
                for i, m in enumerate(makanan):
                    cols[i % 3].write(f"• {m}")

    # ---------------- TAB 3: Nutritional Comparison ----------------
    with tab3:
        st.subheader("Perbandingan Kandungan Gizi antar Kelompok")
        st.write("Grafik di bawah ini menunjukkan perbandingan rata-rata nutrisi untuk setiap kelompok makanan.")
        st.bar_chart(cluster_summary)

    # ---------------- TAB 4: Evaluations ----------------
    with tab4:
        st.subheader("Area Data Scientist 🧑‍💻")
        
        col1, col2 = st.columns(2)
        silhouette, dbi = evaluate_clustering(X_scaled, labels)
        
        col1.metric("Silhouette Score (Makin mendekati 1 makin baik)", round(silhouette, 3))
        col2.metric("Davies-Bouldin Index (Makin mendekati 0 makin baik)", round(dbi, 3))
        
        st.write("**Data Makanan Asli dengan Hasil Clustering:**")
        st.dataframe(df, use_container_width=True)
        
        st.write("**Data Setelah Normalisasi (Skala 0-1):**")
        st.dataframe(df_norm, use_container_width=True)