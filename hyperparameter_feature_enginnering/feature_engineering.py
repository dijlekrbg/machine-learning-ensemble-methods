from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score

data = load_breast_cancer()
X = data.data
y= data.target

# train test split
X_train, X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

# define adaboost model

ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1), # base(weak) learner
    n_estimators=100, # agac sayisi
    learning_rate=0.5, #oğrenme orani
    random_state=42
    
    )

# training
ada.fit(X_train,y_train)

y_pred = ada.predict(X_test)

print(f"AdaBoost Test Acc : {accuracy_score(y_test,y_pred)}")

#feature engineering : feature importance
importance = ada.feature_importances_
selector = SelectFromModel(ada,threshold="mean", prefit = True)
X_train_selected = selector.transform(X_train)
X_test_selected = selector.transform(X_test)

# secilen özniteliklere göre yeni model egitimi, testi evaluation

ada_selected = AdaBoostClassifier(
    estimator= DecisionTreeClassifier(max_depth = 1),
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
    )

ada_selected.fit(X_train_selected,y_train)

y_pred_selected = ada_selected.predict(X_test_selected)

print(f"AdaBoost Feature Selection Test Acc : {accuracy_score(y_test,y_pred_selected)}")

