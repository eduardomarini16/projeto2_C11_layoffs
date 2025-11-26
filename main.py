import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")


# 1) Carregar dataset

df = pd.read_csv("Layoff_Trend_Analyzed_30_Years_Final.csv")
df["date"] = pd.to_datetime(df["Year"], format="%Y")
df = df.sort_values("date")

# Série temporal anual
ts = df.set_index("date")["Layoffs"].asfreq("YS")


# 2) Gráfico da Série Temporal

plt.figure(figsize=(12,5))
plt.plot(ts, marker='o')
plt.title("Série Temporal – Layoffs por Ano (1995–2024)")
plt.xlabel("Ano")
plt.ylabel("Layoffs")
plt.grid()
plt.show()


# 3) Decomposição da Série

# Período arbitrário (5 anos) apenas para revelar ciclos
result = seasonal_decompose(ts, model="additive", period=5)

result.plot()
plt.suptitle("Decomposição da Série – Tendência, Ciclo e Resíduo")
plt.show()


# 4) Modelo ARIMA

model = ARIMA(ts, order=(1,1,1))
model_fit = model.fit()

print("\n=== Resumo do Modelo ARIMA ===")
print(model_fit.summary())


# 5) Previsão ARIMA

forecast_years = 10
forecast = model_fit.forecast(steps=forecast_years)

print("\n=== Previsão ARIMA ===")
print(forecast)


# 6) Gráfico da Previsão

plt.figure(figsize=(12,5))
plt.plot(ts, label="Histórico", marker='o')
plt.plot(forecast, label="Previsão ARIMA", linestyle="--")
plt.title("Previsão de Layoffs – ARIMA")
plt.xlabel("Ano")
plt.ylabel("Layoffs")
plt.grid()
plt.legend()
plt.show()
