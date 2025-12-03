# -*- coding: utf-8 -*-
# Baseline Favorita: LightGBM com features de tempo, promoções, óleo e feriados

import os
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor

# =========================
# 1) Carregamento de dados
# =========================

DATA_DIR = r"C:\Users\bgiov\Downloads\store-sales-time-series-forecasting"  # ajuste para o diretório dos arquivos

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
stores = pd.read_csv(os.path.join(DATA_DIR, "stores.csv"))
oil = pd.read_csv(os.path.join(DATA_DIR, "oil.csv"))
holidays = pd.read_csv(os.path.join(DATA_DIR, "holidays_events.csv"))
sample_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))

# Garantir tipos/nomes esperados
# Treino e teste devem ter: date, store_nbr, family, onpromotion; treino tem sales
for df in [train, test]:
    df["date"] = pd.to_datetime(df["date"])
    df["family"] = df["family"].astype("category")
    df["store_nbr"] = df["store_nbr"].astype("int32")

train["sales"] = train["sales"].astype("float32")
train["onpromotion"] = train["onpromotion"].fillna(0).astype("float32")
test["onpromotion"] = test["onpromotion"].fillna(0).astype("float32")

# Lojas
stores["store_nbr"] = stores["store_nbr"].astype("int32")
for col in ["city", "state", "type", "cluster"]:
    if col in stores.columns:
        if col == "cluster":
            stores[col] = stores[col].astype("int32")
        else:
            stores[col] = stores[col].astype("category")

# Óleo
oil["date"] = pd.to_datetime(oil["date"])
oil = oil.rename(columns={"dcoilwtico": "oil_price"})
oil = oil.sort_values("date").set_index("date").asfreq("D")
oil["oil_price"] = oil["oil_price"].interpolate(method="time").ffill().bfill()

# =========================
# 2) Processar feriados
# =========================

holidays["date"] = pd.to_datetime(holidays["date"])
# Normalizar colunas relevantes
for c in ["type", "locale", "locale_name", "description"]:
    if c in holidays.columns:
        holidays[c] = holidays[c].astype("category")
holidays["transferred"] = holidays["transferred"].fillna(False).astype(bool)

# Criar um calendário de feriado "efetivamente celebrado":
# - Se transferred == True, o feriado oficial foi movido; o impacto ocorre na linha com type == "Transfered"
#   (no dataset original, feriados transferidos têm uma entrada "Transfered" na data para a qual foi movido).
# Flag simples por dia: feriado_oficial e feriado_efetivo
cal = holidays.copy()
cal_official = cal.groupby("date").size().rename("holiday_official").to_frame()
cal_effective = cal[cal["type"].astype(str).str.lower().str.contains("transfer")]
cal_effective = cal_effective.groupby("date").size().rename("holiday_effective").to_frame()

# Pontes e dias úteis compensados
bridge = cal[cal["type"].astype(str).str.lower().str.contains("bridge")]
bridge = bridge.groupby("date").size().rename("holiday_bridge").to_frame()

work_day = cal[cal["type"].astype(str).str.lower().str.contains("work")]
work_day = work_day.groupby("date").size().rename("holiday_workday").to_frame()

# Unir calendário diário
calendar = pd.DataFrame(index=pd.date_range(train["date"].min(), test["date"].max(), freq="D"))
calendar = calendar.join([cal_official, cal_effective, bridge, work_day], how="left").fillna(0).astype(int)

# Paydays (15 e 30)
calendar["is_payday"] = calendar.index.day.isin([15, 30]).astype(int)

# =========================
# 3) Merge base e features
# =========================

def merge_all(df):
    # Merge com stores
    df = df.merge(stores, on="store_nbr", how="left")
    # Merge com óleo (por date)
    df = df.merge(oil.reset_index(), on="date", how="left")
    # Merge com calendário de feriados
    df = df.merge(calendar.reset_index().rename(columns={"index": "date"}), on="date", how="left")
    return df

train = merge_all(train)
test = merge_all(test)

# Flag de terremoto (16/04/2016) e janelas subsequentes
quake_date = pd.Timestamp("2016-04-16")
def quake_flag(d):
    if d < quake_date:
        return 0
    delta = (d - quake_date).days
    return 1 if 0 <= delta <= 30 else 0  # impacto aproximado por 30 dias

train["quake_30d"] = train["date"].apply(quake_flag).astype(int)
test["quake_30d"] = test["date"].apply(quake_flag).astype(int)

# =========================
# 4) Lags e estatísticas móveis
# =========================

# Para lags/rollings, vamos operar por série (store_nbr, family)
train = train.sort_values(["store_nbr", "family", "date"])
test = test.sort_values(["store_nbr", "family", "date"])

# Concat para facilitar a criação consistente de features (evitar vazamento usando apenas passado)
full = pd.concat([train[["date", "store_nbr", "family", "sales", "onpromotion"]],
                  test[["date", "store_nbr", "family", "onpromotion"]].assign(sales=np.nan)],
                 ignore_index=True).sort_values(["store_nbr", "family", "date"])

# Função para criar lags e rollings por grupo
def add_lag_features(df, group_cols):
    df = df.copy()
    df["sales"] = df["sales"].astype(float)
    # Lista de lags
    lag_list = [1, 2, 3, 7, 14, 21, 28]
    for L in lag_list:
        df[f"lag_{L}"] = df.groupby(group_cols)["sales"].shift(L)
    # Rolling mean/median/std
    df["roll_mean_7"] = df.groupby(group_cols)["sales"].shift(1).rolling(7).mean()
    df["roll_mean_14"] = df.groupby(group_cols)["sales"].shift(1).rolling(14).mean()
    df["roll_median_7"] = df.groupby(group_cols)["sales"].shift(1).rolling(7).median()
    df["roll_std_7"] = df.groupby(group_cols)["sales"].shift(1).rolling(7).std()

    # Lags de promoções (efeito residual e antecipação suave)
    for L in [1, 7, 14]:
        df[f"promo_lag_{L}"] = df.groupby(group_cols)["onpromotion"].shift(L)
    for lead in [1, 7]:
        df[f"promo_lead_{lead}"] = df.groupby(group_cols)["onpromotion"].shift(-lead)

    # Sinais de tempo
    df["dow"] = df["date"].dt.weekday  # 0=Mon
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)

    return df

full_feat = add_lag_features(full, ["store_nbr", "family"])

# Rejuntar com metadados e macro/calendar já presentes em train/test
cols_to_keep = ["date", "store_nbr", "family", "sales", "onpromotion"] + \
               [c for c in full_feat.columns if c.startswith("lag_") or c.startswith("roll_") or c.startswith("promo_") or c in ["dow","weekofyear","month","year","is_weekend"]]

full_feat = full_feat[cols_to_keep]

# Agora voltamos os features para train/test
train = train.merge(full_feat, on=["date", "store_nbr", "family", "sales", "onpromotion"], how="left")
test = test.merge(full_feat.drop(columns=["sales"]), on=["date", "store_nbr", "family", "onpromotion"], how="left")

# =========================
# 5) Preparar conjuntos e validação temporal
# =========================

# Janela de validação: últimos 15 dias do conjunto de treino
last_train_date = train["date"].max()
val_start = last_train_date - pd.Timedelta(days=14)

train_mask = train["date"] < val_start
val_mask = (train["date"] >= val_start) & (train["date"] <= last_train_date)

train_df = train.loc[train_mask].copy()
val_df = train.loc[val_mask].copy()

# Features finais (numéricas/categóricas)
numeric_features = [
    "onpromotion", "oil_price",
    "holiday_official", "holiday_effective", "holiday_bridge", "holiday_workday", "is_payday",
    "quake_30d",
    "dow", "weekofyear", "month", "year", "is_weekend",
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21", "lag_28",
    "roll_mean_7", "roll_mean_14", "roll_median_7", "roll_std_7",
    "promo_lag_1", "promo_lag_7", "promo_lag_14", "promo_lead_1", "promo_lead_7"
]

# Metadados de loja (categóricos)
cat_features = []
for c in ["city", "state", "type", "cluster", "family", "store_nbr"]:
    if c in train_df.columns:
        cat_features.append(c)

# Remover possíveis colunas inexistentes por segurança
numeric_features = [c for c in numeric_features if c in train_df.columns]

# Tratar NaNs: substituir por -1 em numéricos e categoria 'Unknown' em categóricos
#for c in numeric_features:
#    train_df[c] = train_df[c].fillna(-1)
#    val_df[c] = val_df[c].fillna(-1)
#    test[c] = test[c].fillna(-1)

#for c in cat_features:
#    train_df[c] = train_df[c].astype("category")
#    val_df[c] = val_df[c].astype("category")
#    test[c] = test[c].astype("category")

X_train = train_df[numeric_features + cat_features]
y_train = train_df["sales"].astype("float32")

X_val = val_df[numeric_features + cat_features]
y_val = val_df["sales"].astype("float32")

X_test = test[numeric_features + cat_features]

# One-hot para categóricos (LightGBM também aceita categóricos via categoria, mas one-hot é robusto)
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)

preprocess = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", ohe, cat_features)
    ],
    remainder="drop"
)

# Modelo LightGBM
model = LGBMRegressor(
    n_estimators=1500,
    learning_rate=0.05,
    max_depth=-1,
    num_leaves=64,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=0.2,
    random_state=42
)

pipe = Pipeline(steps=[
    ("prep", preprocess),
    ("lgbm", model)
])

# =========================
# 6) Treino e validação
# =========================

pipe.fit(X_train, y_train)
val_pred = pipe.predict(X_val)
mae = mean_absolute_error(y_val, val_pred)
print(f"MAE de validação (últimos 15 dias): {mae:.4f}")

# =========================
# 7) Treinar em todo o treino e prever teste
# =========================

# Opcional: re-treinar com todo o treino para previsão final
pipe.fit(train[numeric_features + cat_features], train["sales"].astype("float32"))
test_pred = pipe.predict(X_test)

# =========================
# 8) Submissão
# =========================

# sample_submission.csv normalmente tem uma coluna 'id' e 'sales'
submission = sample_sub.copy()
submission["sales"] = test_pred.astype("float32")

out_path = os.path.join(DATA_DIR, "submission_lgbm_baseline.csv")
submission.to_csv(out_path, index=False)
print(f"Arquivo de submissão salvo em: {out_path}")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Exemplo 1: evolução das vendas totais ao longo do tempo
sales_by_date = train.groupby("date")["sales"].sum()

plt.figure(figsize=(14,6))
sales_by_date.plot()
plt.title("Vendas totais ao longo do tempo")
plt.xlabel("Data")
plt.ylabel("Vendas")
plt.show()

# Exemplo 2: vendas por família de produto (top 10)
top_families = train.groupby("family")["sales"].sum().nlargest(10).index
sales_family = train[train["family"].isin(top_families)]

plt.figure(figsize=(14,6))
sns.lineplot(data=sales_family, x="date", y="sales", hue="family")
plt.title("Evolução das vendas das 10 famílias mais vendidas")
plt.xlabel("Data")
plt.ylabel("Vendas")
plt.legend(title="Família")
plt.show()

# Exemplo 3: impacto das promoções
promo_sales = train.groupby("onpromotion")["sales"].mean()

plt.figure(figsize=(8,5))
sns.barplot(x=promo_sales.index, y=promo_sales.values)
plt.title("Média de vendas vs. número de itens em promoção")
plt.xlabel("Itens em promoção")
plt.ylabel("Média de vendas")
plt.show()
