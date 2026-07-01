import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

bs = pd.read_excel('brightstars.xlsx')

x = bs[['Distancia (años luz)']]
y = bs['Magnitud aparente']

X_train, X_test, y_train, y_test = train_test_split(
    x,y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train,y_train)

prediccion = model.predict([[16]])
print('Magnitud:',prediccion)

print('Pendiente(m):',model.coef_)
print('Intercepcion(b):',model.intercept_)

y_pred = model.predict(X_test)
print('MAE:',mean_absolute_error(y_test, y_pred))
print('MSE:',mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²:", r2_score(y_test, y_pred))