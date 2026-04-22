from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error,r2_score


# load data
data = fetch_california_housing()
X = data.data
y = data.target

# train test split

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.1,random_state=42)

# base models

base_models=[
    ("dtr" , DecisionTreeRegressor(max_depth=5, random_state=42)),
    ("svr",  SVR(kernel = "rbf", C= 100))
    
    ]

# meta model
meta_model= Ridge(alpha=1)

# stacking regressor
stacking_reg = StackingRegressor(
    estimators=base_models,
    final_estimator=meta_model,
    cv= 5
    )

#training testing
stacking_reg.fit(X_train,y_train)
y_pred = stacking_reg.predict(X_test)

# evaluation

rmse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"RMSE : {rmse}")
print(f"R2: {r2}")












