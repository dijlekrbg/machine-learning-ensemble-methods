from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import  train_test_split,GridSearchCV
from sklearn.metrics import accuracy_score

# veri seti yukle : gogüs kanseri
data = load_breast_cancer()
X = data.data
y = data.target

# train test split
X_train, X_test,y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42)

#define adaboost model

base_model= DecisionTreeClassifier(max_depth=1)

ada = AdaBoostClassifier(estimator=base_model,random_state=42)

# hyperparameter tuning: grid search validation 

param_grid = {
    "n_estimators": [50,100,200],
    "learning_rate" : [0.01,0.1,1],
    "estimator__max_depth": [1,2,3]
    }

grid_search=GridSearchCV(
    estimator = ada,
    param_grid= param_grid,
    cv=5, # 5 fold cross validation
    scoring = "accuracy" , #değerlendirme metriği
    verbose =1,
    n_jobs = -1
    
    )

# trainig
grid_search.fit(X_train,y_train)


# best parameters
print(f"En iyi parametreler: {grid_search.best_params_}")

# testing with test data

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print(f"Adaboost Grid Searh Accuracy: {accuracy_score(y_test,y_pred)}")

 

 