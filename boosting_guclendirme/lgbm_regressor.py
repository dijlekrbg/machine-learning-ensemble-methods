import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt


file_path = "energy_efficiency.csv"
data = pd.read_csv(file_path)

# preprocessing
X = data.drop (columns= ['X2','X6','Y1','Y2'])
y = data['X2'] #target variable

X_train,X_test,y_train, y_test = train_test_split(X,y,test_size=0.3, random_state=42)

# define LGBM Regressor

lgbm_reg = LGBMRegressor(
    n_estimators=500,
    learning_rate=0.01,
    max_depth = 6,
    num_leaves= 30,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=20,
    reg_alpha = 0.1,
    reg_lambda= 0.2,
    random_state = 42
    
    )

lgbm_reg.fit(X_train,y_train, eval_set =  [(X_test, y_test)])

y_pred =  lgbm_reg.predict(X_test)

rmse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test,y_pred)

print(f"RMSE : {rmse}")
print(f"r2 : {r2}")

plt.figure()
plt.scatter(y_test,y_pred, alpha =0.7)
plt.plot([y_test.min(),y_test.max()],[ y_test.min(), y_test.max()],color= "black")



plt.xlabel("gerçek")
plt.ylabel("tahmini")
plt.title("enerji verimliiğği")








,




