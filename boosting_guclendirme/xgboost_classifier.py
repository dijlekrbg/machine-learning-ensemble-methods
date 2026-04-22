from xgboost import XGBClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# rakamlar veri setini yükle 
digits= load_digits()
X = digits.data
y = digits.target

# örnek görselleştirme

fig, axes = plt.subplots(1,2,figsize= (8,4))

for i, ax in enumerate(axes):
    ax.imshow(digits.images[i], cmap ="gray")
    ax.set_title(f"LABEL: {digits.target[i]}")
    ax.axis("off")
    
# veriyi böl : train test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size =0.3,random_state=42)

# XGBoost modeli tanımlma

xgb_clf = XGBClassifier(
    n_estimators =150,
    learning_rate=0.05,
    max_depth = 1, # ağaçları çok derin yapmak weak learner'ı olumsuz etkiler
    subsample= 0.8, #he ragac icin kullanilan veri orani 
    colsample_bytree = 0.5, # ozelliklerin %50 'si kullanilacak
    min_child_weight = 3, # yapraktaki min örnek sayisi
    gamma = 0, # min kayip iyilesmesi 
    early_stopping_rounds =5, # erken durdurma 
    eval_metric ="mlogloss", # değerlendirme metrigi çok sınıflı log loss 
    random_state =42,

    )

# training 

xgb_clf.fit(X_train,y_train,eval_set=[(X_test, y_test)], verbose =True)

#prediction

y_pred = xgb_clf.predict(X_test)

# evaluation : accuracy , classification report

print(f"XGBoost Classifier Accuracy: {accuracy_score(y_test, y_pred)}")
print(f"XGBoost Classifier classification_report : \n {classification_report(y_test,y_pred)}")

