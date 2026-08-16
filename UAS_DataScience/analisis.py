import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, confusion_matrix, accuracy_score
)


sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


file_path = 'Dataset_Helpdesk_SetjenDPD_2025.xlsx'
df = pd.read_excel(file_path, sheet_name='Dataset')

print("="*60)
print(f"Dataset berhasil dimuat! Dimensi: {df.shape[0]} baris, {df.shape[1]} kolom")
print("="*60)



print("\n>>> [1] ANALISIS POLA TEMPORAL TIKET")


hourly_tickets = df['Jam_Dibuat'].value_counts().sort_index()


hari_urutan = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
daily_tickets = df['Hari_dalam_Minggu'].value_counts().reindex(hari_urutan).fillna(0)


monthly_tickets = df['Nama_Bulan'].value_counts()

print("\n--- Volume Tiket Berdasarkan Jam Masuk (Top 5 Puncak Jam Kerja) ---")
print(hourly_tickets.sort_values(ascending=False).head(5))

print("\n--- Volume Tiket Berdasarkan Hari Kerja ---")
print(daily_tickets)


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(x=hourly_tickets.index, y=hourly_tickets.values, ax=axes[0], palette="Blues_d")
axes[0].set_title('Distribusi Tiket Berdasarkan Jam Dibuat')
axes[0].set_xlabel('Jam (0 - 23)')
axes[0].set_ylabel('Jumlah Tiket')

sns.barplot(x=daily_tickets.index, y=daily_tickets.values, ax=axes[1], palette="Purples_d")
axes[1].set_title('Distribusi Tiket Berdasarkan Hari')
axes[1].set_xlabel('Hari')
axes[1].set_ylabel('Jumlah Tiket')
plt.tight_layout()
plt.show()



print("\n>>> [2] ANALISIS KORELASI")


num_cols = ['Rating', 'Durasi_Penyelesaian_Hari', 'Bulan', 'Minggu_ke_Bulan', 'Jam_Dibuat']
corr_matrix_pearson = df[num_cols].corr(method='pearson')
corr_matrix_spearman = df[num_cols].corr(method='spearman')

print("\n--- Pearson Correlation Matrix ---")
print(corr_matrix_pearson.round(3))


plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix_pearson, annot=True, cmap='coolwarm', fmt=".3f", vmin=-1, vmax=1)
plt.title('Matriks Korelasi Pearson Fitur Numerik')
plt.show()



print("\n>>> [3] ANALISIS REGRESI")


df_reg = df.dropna(subset=['Durasi_Penyelesaian_Hari']).copy()


fitur_reg = ['Departemen', 'Prioritas', 'Sumber', 'Jam_Dibuat', 'Bulan', 'Minggu_ke_Bulan']
X_reg = pd.get_dummies(df_reg[fitur_reg], drop_first=True)
y_reg = df_reg['Durasi_Penyelesaian_Hari']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)


rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train_r, y_train_r)
y_pred_r = rf_reg.predict(X_test_r)

mae = mean_absolute_error(y_test_r, y_pred_r)
rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
r2 = r2_score(y_test_r, y_pred_r)

print(f"Hasil Evaluasi Model Regresi (Target: Durasi Penyelesaian Hari):")
print(f"- MAE  (Mean Absolute Error) : {mae:.4f} hari")
print(f"- RMSE (Root Mean Sq Error)  : {rmse:.4f} hari")
print(f"- R-squared (R2 Score)       : {r2:.4f}")



print("\n>>> [4] ANALISIS KLASIFIKASI")


top_departemen = df['Departemen'].value_counts().head(5).index
df_clf = df[df['Departemen'].isin(top_departemen)].copy()

X_clf = df_clf['Subjek']
y_clf = df_clf['Departemen']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)


clf_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=2000, ngram_range=(1, 2))),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

clf_pipeline.fit(X_train_c, y_train_c)
y_pred_c = clf_pipeline.predict(X_test_c)

print(f"Akurasi Model Klasifikasi Teks Subjek -> Departemen: {accuracy_score(y_test_c, y_pred_c):.4f}")
print("\n--- Classification Report ---")
print(classification_report(y_test_c, y_pred_c))



print("\n>>> [5] ANALISIS ASOSIASI")

def hitung_association_rules(data, columns, min_support=0.03, min_confidence=0.5):
    """
    Fungsi Apriori & Association Rule Mining berbasis frekuensi itemset kategorikal
    """
    transactions = data[columns].apply(
        lambda row: [f"{col}={row[col]}" for col in columns if pd.notnull(row[col])], 
        axis=1
    ).tolist()
    n_trans = len(transactions)
    
    
    item_counts = {}
    for t in transactions:
        for item in t:
            item_counts[frozenset([item])] = item_counts.get(frozenset([item]), 0) + 1
            
    freq_itemsets = {k: v / n_trans for k, v in item_counts.items() if (v / n_trans) >= min_support}
    
    
    pair_counts = {}
    for t in transactions:
        for i1, i2 in combinations(set(t), 2):
            pair = frozenset([i1, i2])
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
            
    freq_2 = {k: v / n_trans for k, v in pair_counts.items() if (v / n_trans) >= min_support}
    freq_itemsets.update(freq_2)
    
    
    rules = []
    for itemset, supp_ab in freq_2.items():
        items = list(itemset)
        for a_item, b_item in [(items[0], items[1]), (items[1], items[0])]:
            a, b = frozenset([a_item]), frozenset([b_item])
            if a in freq_itemsets and b in freq_itemsets:
                supp_a = freq_itemsets[a]
                supp_b = freq_itemsets[b]
                conf = supp_ab / supp_a
                lift = conf / supp_b
                if conf >= min_confidence:
                    rules.append({
                        'Antecedent': a_item,
                        'Consequent': b_item,
                        'Support': round(supp_ab, 4),
                        'Confidence': round(conf, 4),
                        'Lift': round(lift, 4)
                    })
                    
    return pd.DataFrame(rules).sort_values(by='Lift', ascending=False).reset_index(drop=True)


rules_df = hitung_association_rules(
    df, 
    columns=['Departemen', 'Prioritas', 'Topik_Bantuan', 'Sudah_Ditutup'], 
    min_support=0.03, 
    min_confidence=0.5
)

print("\n--- Top 10 Aturan Asosiasi (Diurutkan berdasarkan nilai Lift tertinggi) ---")
print(rules_df.head(10).to_string(index=False))