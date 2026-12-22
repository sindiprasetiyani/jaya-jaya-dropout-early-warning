# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan

## Business Understanding

Jaya Jaya Institut merupakan perguruan tinggi yang berdiri sejak tahun 2000 dan telah menghasilkan banyak lulusan bereputasi baik. Namun, tingginya jumlah mahasiswa yang tidak menyelesaikan pendidikan (_dropout_) menjadi ancaman serius bagi keberlanjutan institusi, sehingga diperlukan pendekatan berbasis data untuk memantau performa akademik dan mendeteksi risiko _dropout_ sejak dini.

### Permasalahan Bisnis

Jaya Jaya Institut saat ini menghadapi tiga permasalahan bisnis utama yang mendesak untuk segera diselesaikan:

1. **Tingginya Tingkat Dropout yang Mengancam Kinerja dan Pendapatan Institusi:** Dari total 4.424 mahasiswa, sebanyak **1.421 mahasiswa (32,1%)** berhenti sebelum lulus (_dropout_) — atau mencapai **39,1%** jika dihitung pada populasi dengan status akhir (`Dropout` dan `Graduate`, n = 3.630). Jika dibiarkan, kondisi ini berdampak langsung pada penurunan angka kelulusan tepat waktu, hilangnya potensi pendapatan SPP berkelanjutan dari mahasiswa yang keluar di tahun pertama/kedua, serta risiko penurunan reputasi akademik dan peringkat akreditasi kampus.
2. **Ketidakefektifan Deteksi Dini & Alokasi Intervensi Mahasiswa:** Pihak kampus belum memiliki pemetaan yang terukur mengenai faktor akademik, finansial, dan demografis yang paling kuat memicu _dropout_. Akibatnya, intervensi konseling maupun bantuan biaya sering kali terlambat dilakukan — baru terjadi setelah mahasiswa tidak aktif atau memutuskan keluar — sehingga biaya dan waktu pembinaan menjadi tidak tepat sasaran.
3. **Ketiadaan Sistem Pemantauan & Prediksi Risiko bagi Mahasiswa Aktif (`Enrolled`):** Saat ini terdapat **794 mahasiswa aktif (`Enrolled`)** yang belum memiliki skor risiko _dropout_ objektif. Tanpa _business dashboard_ dan sistem prediksi dini yang terintegrasi dengan data akademik-keuangan riil, manajemen dan dosen wali tidak dapat menentukan siapa yang harus diprioritaskan untuk menerima bimbingan intensif sebelum terlambat.

### Cakupan Proyek

1. Memahami data 4.424 mahasiswa dan memeriksa kualitasnya.
2. Menganalisis faktor akademik, finansial, dan demografis yang berkaitan dengan _dropout_.
3. Menyiapkan data dan fitur turunan.
4. Membandingkan 4 algoritma klasifikasi, melakukan _tuning_, dan mengevaluasi model.
5. Menghitung skor risiko mahasiswa `Enrolled`.
6. Membuat _business dashboard_ di Looker Studio.
7. Membuat prototipe Streamlit dan men-_deploy_-nya ke Streamlit Community Cloud.

### Persiapan

**Sumber data:**

- Tautan GitHub resmi Dicoding: `https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/data.csv`

**Setup environment:**

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

```bash
jupyter notebook notebook.ipynb
```

## Business Dashboard

Dashboard bisnis dibuat di **Looker Studio** menggunakan file **`data/students_dashboard_ready.csv`** (4.424 mahasiswa dengan label mudah dibaca seperti `Course_Name`, `Tuition_Status_Label`, `Age_Group`, dan rasio kelulusan mata kuliah).

**KPI dan Visualisasi Utama:**

- **Scorecard KPI:** Total Mahasiswa (4.424), Dropout (1.421 / 32,1%), Graduate (2.209 / 49,9%), Enrolled (794 / 17,9%).
- **Distribusi Status Mahasiswa** (_donut chart_).
- **Status Pembayaran SPP & Tunggakan vs Status Mahasiswa** (_stacked bar chart_).
- **Perbandingan Rata-rata MK Lulus Semester 1 & 2** antar status mahasiswa.
- **Tingkat Dropout per Program Studi** (_horizontal bar chart_ terurut).
- **Tingkat Dropout berdasarkan Kelompok Usia, Gender, dan Jadwal Kuliah (Siang vs Malam)**.

**Akses Dashboard:**

- Link Dashboard (Looker Studio): https://datastudio.google.com/reporting/5d3ab24d-7812-4def-afde-facf0d0ddd4b
- Screenshot Dashboard: `sindiprasetiyani_dicoding-dashboard.png`

## Menjalankan Sistem Machine Learning

**Menjalankan Secara Lokal:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Link Prototype Streamlit Community Cloud:**
https://submissionakhirdicoding.streamlit.app/

### Ringkasan Performa Model Final

Berdasarkan eksperimen 5-Fold Stratified Cross-Validation pada 4 algoritma (`Logistic Regression`, `Random Forest`, `Gradient Boosting`, dan `HistGradientBoosting`), **Random Forest** terpilih sebagai model terbaik setelah _hyperparameter tuning_ (`n_estimators=400`, `max_depth=14`, `min_samples_leaf=2`, `class_weight="balanced"`):

| Konfigurasi Evaluasi (Test Set, n = 726) | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score | F2-Score |
| :--------------------------------------- | :-----: | :----: | :------: | :-------: | :----: | :------: | :------: |
| Threshold Default (0.50)                 | 0.9705  | 0.9701 |  0.9256  |  0.8938   | 0.9190 |  0.9062  |  0.9139  |
| Threshold Optimal F2 (0.26)              | 0.9705  | 0.9701 |  0.8691  |  0.7662   | 0.9577 |  0.8513  |  0.9121  |

Hasil skoring pada **794 mahasiswa aktif (`Enrolled`)**:

- **Risiko Tinggi (≥ 0.65):** 339 mahasiswa (42,7%)
- **Risiko Sedang (0.26 – 0.64):** 252 mahasiswa (31,7%)
- **Risiko Rendah (< 0.26):** 203 mahasiswa (25,6%)

## Conclusion

1. **Besaran & Urgensi Risiko Institusi:** Dari 4.424 mahasiswa, **1.421 (32,1%)** mengalami `Dropout`, **2.209 (49,9%)** `Graduate`, dan **794 (17,9%)** masih `Enrolled`. Pada kelompok dengan status akhir (n = 3.630), rasio _dropout_ mencapai **39,1%**. Angka ini menunjukkan bahwa retensi mahasiswa — bukan semata rekrutmen mahasiswa baru — merupakan tantangan strategis utama bagi stabilitas pendapatan dan reputasi akademik Jaya Jaya Institut.
2. **Akar Penyebab & Mengapa Dropout Terjadi:** Temuan data mengungkap bahwa _dropout_ terutama didorong oleh interaksi antara **tekanan finansial** dan **kehilangan momentum akademik pada dua semester pertama**:
   - **Finansial sebagai pemicu kritis:** Mahasiswa dengan **SPP menunggak** mengalami _dropout_ **94,0%** (457/486) dibanding **30,7%** pada SPP lancar, dan mahasiswa dengan **hutang/tunggakan (`Debtor`)** mengalami _dropout_ **75,5%** (312/413). Sebaliknya, **penerima beasiswa** hanya mengalami _dropout_ **13,8%** (134/969) dibanding **48,4%** non-beasiswa — membuktikan bahwa jaring pengaman finansial sangat efektif mencegah putus studi.
   - **Batas kritis performa akademik semester 1 & 2:** Mahasiswa yang hanya lulus **≤ 3 MK pada semester 1** berakhir _dropout_ **88,3%** (914/1.035), sedangkan yang lulus **≥ 5 MK** mencapai tingkat kelulusan **84,9%**. Di semester 2, **≤ 3 MK lulus** berujung _dropout_ **90,3%** (1.056/1.170) dan **rasio kelulusan < 60%** berujung _dropout_ **90,7%**, sedangkan **≥ 5 MK lulus** menghasilkan kelulusan **88,5%**. Selain itu, **nilai rata-rata semester 1 < 11,0** (skala 0–20) memiliki tingkat _dropout_ **83,0%**.
   - **Kombinasi paling rentan:** Mahasiswa dengan **SPP menunggak sekaligus MK lulus semester 1 ≤ 3** mengalami tingkat _dropout_ ekstrem sebesar **99,1%** (318 dari 321 mahasiswa). Hal ini terjadi karena mahasiswa yang mengalami tekanan biaya cenderung kesulitan fokus mengikuti perkuliahan dan evaluasi, sehingga penurunan akademik mempercepat keputusan berhenti kuliah.
3. **Kemampuan Model:** Model **Random Forest** dengan 20 fitur input dan 8 fitur turunan mencapai **ROC-AUC 0,9705** pada data uji. Pada threshold 0,50, **accuracy 92,56%** dan **F1 90,62%**. Pada threshold 0,26, **recall 95,77%** dengan **precision 76,62%**, sehingga lebih banyak mahasiswa berisiko terjaring untuk pendampingan.

### Rekomendasi Action Items (Berbasis Data & Prioritas Dampak)

1. **[PRIORITAS 1 — Dampak Sangat Tinggi] Intervensi Terpadu Finansial & Akademik Dini**
   - **Dasar Data:** Mahasiswa dengan **SPP menunggak** memiliki tingkat _dropout_ **94,0%**, dan jika digabung dengan **MK lulus semester 1 ≤ 3**, probabilitas _dropout_ mencapai **99,1%** (318/321). Penerima beasiswa memiliki tingkat _dropout_ jauh lebih rendah (**13,8%** vs **48,4%** non-beasiswa).
   - **Implementasi Praktis:** Setiap **pekan ke-10 semester 1** dan **pekan ke-2 semester 2**, Bagian Keuangan bersama Kemahasiswaan mengekstrak daftar mahasiswa dengan `Tuition_fees_up_to_date = 0` atau `Debtor = 1` sekaligus MK lulus ≤ 3. Kelompok ini diprioritaskan menerima penawaran **skema cicilan SPP fleksibel**, penundaan jatuh tempo tanpa denda, serta kuota **beasiswa darurat retensi**.
2. **[PRIORITAS 1 — Dampak Sangat Tinggi] Program _Early Alert_ Akademik Semester 1 → Semester 2**
   - **Dasar Data:** Batas pembeda tegas antara lulus dan _dropout_ berada di **≥ 5 MK lulus** (kelulusan **84,9%** sem 1; **88,5%** sem 2) dibanding **≤ 3 MK lulus** (_dropout_ **88,3%** sem 1; **90,3%** sem 2). Rasio kelulusan sem 2 `< 60%` memiliki tingkat _dropout_ **90,7%**, dan nilai rata-rata sem 1 `< 11,0` memiliki _dropout_ **83,0%**.
   - **Implementasi Praktis:** Tetapkan kebijakan wajib di seluruh Program Studi: mahasiswa yang lulus **≤ 3 MK**, memiliki **rasio kelulusan < 60%**, atau **nilai rata-rata < 11,0** wajib mengikuti _peer tutoring_ / klinik mata kuliah dasar serta konsultasi pengurangan SKS bersama dosen wali sebelum KRS semester 2 disetujui.
3. **[PRIORITAS 2 — Dampak Tinggi] Audit & Pendampingan Khusus Program Studi Berisiko Tinggi**
   - **Dasar Data:** Pada jurusan dengan sampel memadai (n ≥ 100), tingkat _dropout_ tertinggi jauh melampaui rata-rata kampus (39,1%), yaitu **Informatics Engineering (86,8%; 92/106)**, **Equinculture (65,0%; 78/120)**, **Management Evening (63,6%; 136/214)**, dan **Basic Education (59,9%; 85/142)**. Sebaliknya, **Nursing** mencatat _dropout_ terendah (**17,7%; 118/666**).
   - **Implementasi Praktis:** Wakil Rektor Bidang Akademik mengevaluasi kurikulum, beban tugas, serta mata kuliah dengan tingkat ketidaklulusan tertinggi di keempat jurusan tersebut setiap akhir semester, sekaligus mengadopsi praktik baik bimbingan akademik dari program studi _Nursing_.
4. **[PRIORITAS 2 — Dampak Menengah-Tinggi] Skema Belajar Fleksibel bagi Mahasiswa Usia ≥ 26 Tahun & Kelas Malam**
   - **Dasar Data:** Mahasiswa **usia ≥ 26 tahun** mengalami _dropout_ **64,6%** (vs **30,7%** untuk usia < 26 tahun), **kelas malam** sebesar **50,7%** (vs **37,7%** kelas siang), dan **laki-laki** **56,1%** (vs **30,2%** perempuan).
   - **Implementasi Praktis:** Sediakan slot konsultasi dosen wali di luar jam kerja (sore/akhir pekan), rekaman perkuliahan daring, serta kelompok _mentoring_ khusus untuk mahasiswa kelas malam dan pekerja dewasa agar lebih mampu menyeimbangkan kuliah dengan pekerjaan.
5. **[PRIORITAS 3 — Operasional Berkelanjutan] Pembaruan Watchlist Mahasiswa Aktif Setiap Akhir Semester**
   - **Dasar Data:** Hasil skoring model pada **794 mahasiswa aktif (`Enrolled`)** mengidentifikasi **339 mahasiswa Risiko Tinggi (≥ 0,65)** dan **252 Risiko Sedang (0,26–0,64)**.
   - **Implementasi Praktis:** Tim Data Akademik menjalankan fitur **Batch Scoring & Watchlist** di aplikasi Streamlit setiap akhir semester untuk memperbarui daftar prioritas, mendistribusikannya ke dosen wali per jurusan, dan menetapkan KPI penurunan angka _dropout_ semesteran sebagai indikator keberhasilan program.
