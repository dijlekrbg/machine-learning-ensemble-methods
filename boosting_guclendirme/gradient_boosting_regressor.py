from sklearn.ensemble import GradientBoostingRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error , r2_score
import matplotlib.pyplot as plt
import numpy as np 

# diabetes data set

diabetes = load_diabetes()

X = diabetes.data
y = diabetes.target

# train test split

X_train,X_test, y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)


# gradient boosting regressor model
gb_reg = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate= 0.01,
    max_depth= 5,
    subsample=0.8,
    min_samples_split = 5,
    min_samples_leaf=4,
    validation_fraction=0.1, #erken durdurma için 
    n_iter_no_change= 5, # 5 iterasyonda iyileşme yoksa durdur 
    random_state= 42
    )

# training 
gb_reg.fit(X_train,y_train)

# testing
y_pred = gb_reg.predict(X_test)

# evaluation mse, r2_score
print(f"GBR RMSE: {np.sqrt(mean_squared_error(y_test,y_pred))}")
print(f"GBR R2 SCORE : {r2_score(y_test,y_pred)}")

# residuals

residuals = y_test- y_pred
plt.scatter(y_pred , residuals, alpha =0.6)
plt.axhline(0, color = "red")
plt.title ("GB - Hata Dagilimi")
plt.xlabel("Tahmin edilen degerler")
plt.ylabel("Hata")
plt.show()