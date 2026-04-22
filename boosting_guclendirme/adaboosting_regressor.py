# import libraries
from sklearn.ensemble import AdaBoostRegressor
from sklearn.datasets import fetch_california_housing  #regressor için kullanılır
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score



# load dataset : house price prediction

data = fetch_california_housing(as_frame= True)

X = data.data[["MedInc","AveRooms","HouseAge"]]  #sadece bazı özellikler seçildi.
y = data.target #hedef değişken  = ev fiyatı


# split dataset train-test

X_train,X_test,y_train, y_test = train_test_split(X,y,test_size= 0.3, random_state=42)

# define adaboost regresoor
ada_reg = AdaBoostRegressor(
    n_estimators=150, # weak learner sayisi decision tree
    learning_rate= 1.0 ,# öğrenme orani
    random_state = 42
    
    )

# model training
ada_reg.fit (X_train ,y_train)

# testing

y_pred = ada_reg.predict(X_test)
# performance evulation rmse,r2_score
print(f"Adaboost regression RMSE : {mean_squared_error(y_test, y_pred,)}")
print(f"Adaboost regression R2 : {r2_score(y_test, y_pred)}")



"""
Adaboost regression RMSE : 0.6938730047196126
Adaboost regression R2 : 0.4713510081796194
"""
