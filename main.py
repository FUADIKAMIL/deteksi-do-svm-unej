import pandas as pd
import numpy as np
import joblib
import os
import time
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

MODEL_FILE = "mesin_svm_unej.pkl"
SCALER_FILE = "pengukur_skala.pkl"
DATASET_FILE = "rekap_akademik_dummy.csv"
KOLOM_INPUT = ['Skor_IPK', 'SKS_Ditempuh', 'Semester_Aktif']

def generate_data_akademik():
    """Membuat dataset buatan jika CSV belum tersedia di folder."""
    if not os.path.exists(DATASET_FILE):
        print("[SISTEM] Menyiapkan dataset akademik buatan...")
        time.sleep(1) 
        np.random.seed(99)
        total_mhs = 350
        

        tabel = {
            'Skor_IPK': np.random.uniform(1.0, 4.0, total_mhs),
            'SKS_Ditempuh': np.random.randint(15, 144, total_mhs),
            'Semester_Aktif': np.random.randint(1, 15, total_mhs) 
        }
        df_akademik = pd.DataFrame(tabel)
        

        aturan_kritis = (df_akademik['Skor_IPK'] < 2.0) | ((df_akademik['Semester_Aktif'] >= 8) & (df_akademik['SKS_Ditempuh'] < 80))
        df_akademik['Status_DO'] = np.where(aturan_kritis, 1, 0)
        

        anomali = np.random.choice([0, 1], size=total_mhs, p=[0.85, 0.15])
        df_akademik['Status_DO'] = np.abs(df_akademik['Status_DO'] - anomali)
        
        df_akademik.to_csv(DATASET_FILE, index=False)
        print("[SISTEM] Dataset berhasil digenerate dan disimpan!\n")

def rincian_akademik(ipk, sks, semester):
    """Menyusun kesimpulan singkat dari inputan user"""
    catatan = []
    catatan.append(f"IPK {ipk}")
    catatan.append(f"Total {sks} SKS")
    catatan.append(f"Semester {semester}")
    return " | ".join(catatan)

def latih_mesin_svm():
    generate_data_akademik()
    
    print("[SISTEM] Membaca data dari CSV...")
    df = pd.read_csv(DATASET_FILE)

    fitur_x = df[KOLOM_INPUT]
    label_y = df['Status_DO']


    x_latih, x_uji, y_latih, y_uji = train_test_split(
        fitur_x, label_y, test_size=0.25, random_state=101
    )


    alat_ukur = StandardScaler()
    x_latih_std = alat_ukur.fit_transform(x_latih)
    x_uji_std = alat_ukur.transform(x_uji)

    print("[SISTEM] Memulai proses training Support Vector Machine...")
    time.sleep(1.5) 
    

    mesin_klasifikasi = SVC(kernel='linear', probability=True, random_state=101)
    mesin_klasifikasi.fit(x_latih_std, y_latih)

    prediksi = mesin_klasifikasi.predict(x_uji_std)
    skor_akurasi = accuracy_score(y_uji, prediksi)
    print(f"[INFO] Training selesai. Tingkat Akurasi: {skor_akurasi*100:.1f}%\n")
    

    joblib.dump(mesin_klasifikasi, MODEL_FILE)
    joblib.dump(alat_ukur, SCALER_FILE)
    
    return mesin_klasifikasi, alat_ukur

def prediksi_status_mahasiswa(identitas, nilai_ipk, total_sks, nilai_semester, mesin, pengukur):
    print(f"\n>> Menganalisis jejak akademik mahasiswa: {identitas.upper()}...")
    time.sleep(1) 


    data_masuk = pd.DataFrame([[
        nilai_ipk, total_sks, nilai_semester
    ]], columns=KOLOM_INPUT)


    data_masuk_std = pengukur.transform(data_masuk)
    

    hasil = mesin.predict(data_masuk_std)[0]
    probabilitas = mesin.predict_proba(data_masuk_std)[0] 

    persen_bahaya = probabilitas[1] * 100

    if hasil == 1:
        vonis = "TERINDIKASI DROP OUT (DO)"
        peringatan = "⚠️ "
    else:
        vonis = "STATUS AMAN"
        peringatan = "✅ "

    ringkasan = rincian_akademik(nilai_ipk, total_sks, nilai_semester)

    print("\n" + "+" * 55)
    print("               LAPORAN PREDIKSI AKADEMIK               ")
    print("+" * 55)
    print(f" Nama Mahasiswa   : {identitas}")
    print(f" Keputusan Sistem : {peringatan} | {vonis}")
    print(f" Tingkat Risiko   : {persen_bahaya:.1f}%")
    print(f" Resume Data      : {ringkasan}")
    print("+" * 55)

def main():
    print("+" * 55)
    print("  [ NIVRA ENVIRONMENT ] - SVM DROPOUT PREDICTION v1.1  ")
    print("+" * 55)

    if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
        print("[SISTEM] Menemukan file model. Memuat ingatan mesin...")
        mesin_svm = joblib.load(MODEL_FILE)
        scaler_svm = joblib.load(SCALER_FILE)
    else:
        print("[SISTEM] File model kosong. Memulai dari awal...")
        mesin_svm, scaler_svm = latih_mesin_svm()

    print("\n--- FORM INPUT DATA MAHASISWA ---")
    try:
        input_nama = input(" >> Nama Lengkap         : ").strip()
        if not input_nama: raise ValueError("Nama wajib diisi bos!")

        input_ipk = float(input(" >> IPK Kumulatif (0-4.0): ").strip())
        input_sks = int(input(" >> Jumlah SKS Lulus     : ").strip())
        

        input_semester = int(input(" >> Semester Saat Ini    : ").strip())

        prediksi_status_mahasiswa(input_nama, input_ipk, input_sks, input_semester, mesin_svm, scaler_svm)

    except ValueError as e:
        print(f"\n[X] ERROR INPUT: {e} Cek lagi tipe datanya.")
    except Exception as e:
        print(f"\n[X] ERROR SISTEM FATAL: {e}")

if __name__ == "__main__":
    main()
