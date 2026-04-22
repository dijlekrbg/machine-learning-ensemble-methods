from sklearn.linear_model import LinearRegression
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


data = fetch_california_housing()

X =data.data
y= data.target

X_train,X_test, y_train,y_test =train_test_split(X,y,test_size=0.3,random_state=42)

# modelleri tanimla
model1 = LinearRegression()
model2= DecisionTreeRegressor(max_depth=8)
model3 = SVR(kernel="rbf",C=100)

# modellerin eğitimi
model1.fit(X_train, y_train)
model2.fit(X_train, y_train)
model3.fit(X_train, y_train)

#↨ prediction

y_pred1 = model1.predict(X_test)
y_pred2 = model2.predict(X_test)
y_pred3 = model3.predict(X_test)

y_pred1_weight = 0.33
y_pred2_weight = 0.33
y_pred3_weight = 0.33


# sonuclarin ortalamsini alalım
y_pred_avg = (y_pred1_weight*y_pred1 + y_pred2_weight*y_pred2 + y_pred3_weight*y_pred3)

rmse = np.sqrt(mean_squared_error(y_test, y_pred_avg))
print(f"RMSE : {rmse}")













