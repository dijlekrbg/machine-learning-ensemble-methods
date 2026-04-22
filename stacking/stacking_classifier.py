from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import numpy as np
from sklearn.ensemble import StackingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report



data = load_breast_cancer()

X  = data.data
y = data.target

X_train, X_test,y_train, y_test = train_test_split(X,y,test_size= 0.3 , random_state=42)


# define base model : DT, SVM
base_models = [
    ("dt", DecisionTreeClassifier(max_depth=5, random_state=42)),
     ("svc", SVC(probability=True, kernel ="rbf", C=1 , random_state=42))
     
  ]
     

# Define Meta Model : Logistic Regression
# tahminlerin de tahminlerini yapmak gerekir

meta_model = LogisticRegression()

# define Stacking Classifier 

stacking_clf = StackingClassifier(
    estimators= base_models, # base models : dt, svc
    final_estimator= meta_model, # meta model : logistic regression 
    cv =5 , # K fold cross validation
    stack_method= "predict_proba" # tahmin olasılıklarına göre bir sonuç üret
    
    )

# model training and testing
stacking_clf.fit(X_train,y_train)
y_pred = stacking_clf.predict(X_test)

# evaluation : accuracy score ,  classification report

print(f"Stacking Classifier Acc : {accuracy_score(y_test,y_pred)}")
print(f"Classification report\ n : {classification_report(y_test,y_pred)} ")
























