from xgboost import XGBRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt


# load dataset house price dataset
data = fetch_california_housing()

X = data.data
y = data.target


# train test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.1,random_state=42)


# XGBoost Regressor
xgb_reg = XGBRegressor(
    n_estimators = 200,  # agac sayisi
    learning_rate=0.05, # öğrenme oranı 
    max_depth = 6, # max derinlik 
    subsample =0.8, # agaclara verilen verinin oranı
    colsample_bytree = 0.8, # agaclara verilen verinin featurelarinin orani 
    early_stopping_rounds = 10, # erken durdurma
    eval_metric = "rmse", # degerlendirme metrigi
    random_state = 42,    
    )

# training 

xgb_reg.fit(X_train,y_train, eval_set= [(X_test, y_test)], verbose = True )


# prediction

y_pred = xgb_reg.predict(X_test)

# evaluation
mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)


# gercek ve tahmin

plt.figure()
plt.scatter ( y_test, y_pred, alpha =0.5) # alpha değeri opasity ayarlar 
plt.plot([0,5],[0,5] , color = "red")
plt.xlabel("gerçek")
plt.ylabel("tahmin")
plt.title("XGBOOST REGRESSOR TAHMİN VS GERÇEK")
plt.grid(True)
plt.show()