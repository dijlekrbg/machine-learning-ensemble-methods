import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
import matplotlib.pyplot as plt
import numpy as np

# load data : diamond price prediction
url = "https://gist.githubusercontent.com/sarchak/b87ad2be315ce05f7a047550646f3c41/raw/0c7d83608111f74f212398fc0d2a704e4f8dc499/diamonds.csv"
diamonds = pd.read_csv(url)


X = diamonds.drop(columns = ["price"])
y= diamonds["price"]

# train test split 

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size =0.3,random_state=42)

# cat boost regressor modeli tanimla
cat_reg = CatBoostRegressor(
    iterations= 500,
    learning_rate= 0.04,
    depth =8,
    l2_leaf_reg= 4, 
    loss_function= "RMSE",
    cat_features=['cut','color','clarity'],
    random_state=42,
    verbose = 100,
    early_stopping_rounds=50
    )

# training 
cat_reg.fit(X_train,y_train ,eval_set= (X_test,y_test))


# testing 

y_pred = cat_reg.predict(X_test)

# evaluation

rmse = np.sqrt(mean_squared_error(y_test,y_pred))
r2= r2_score(y_test,y_pred)

print(f"RMSE: {rmse}")
print(f"r2: {r2}")

plt.figure()
plt.scatter(y_test,y_pred,alpha =0.3)
plt.plot([0,20000],[0,20000],color="red")
plt.xlabel("Tahmin")
plt.ylabel("gerçek")
plt.show()





















