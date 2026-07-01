import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

bs = pd.read_excel("brightstars.xlsx")

X = bs[['Distancia', 'Tamaño', 'Tipo de estrella']]
X = pd.get_dummies(X, columns=['Tipo de estrella'], drop_first=True)
y = bs['Magnitud aparente']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Coeficiente:", model.coef_)
print("Intersección:", model.intercept_)

newStar = pd.DataFrame([[16, 0.60, 0, 0, 0]], columns=X.columns)
prediccion = model.predict(newStar)
print("Magnitud:", prediccion)

y_pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²:", r2_score(y_test, y_pred))
