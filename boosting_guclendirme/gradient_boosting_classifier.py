from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt


# veri seti yükle : digits

digits = load_digits()
X = digits.data
y = digits.target

# veri seti görselleştir
fig, axes = plt.subplots(1,2,figsize =(8,4))

for i , ax in enumerate(axes):
    ax.imshow(digits.images[i], cmap = "gray")
    ax.set_title(f"label : {digits.target[i]}")
    ax.axis("off")

#train test split 

X_train, X_test,y_train, y_test= train_test_split(X,y,test_size=0.3,random_state=42)


# model tanimla GBC
gb_clf = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate = 0.05, 
    max_depth = 4,
    subsample = 0.8, # her ağacı verinin %80 ' i ile eğit
     
    min_samples_split = 5, # dallanma için ya da bölünme için gereken min sample sayisi

    min_samples_leaf = 3,# yaprakta en az 3 örnek olmalı 
    max_features ="sqrt", # ozelliklerin karekökü kadarini kullan
    validation_fraction= 0.1, #erken durdurma için %10 validation
    n_iter_no_change= 5, # 5 iterasyon boyunca iyileşme yoksa training'i yarıda keselim
    random_state=42
    )


# training and prediction 
gb_clf.fit(X_train,y_train)
y_pred = gb_clf.predict(X_test)

# evaluation 
print(f"GB Accuracy : {accuracy_score(y_test,y_pred)}")
# %%
print(f"GB Classification Report: \n  {classification_report(y_test,y_pred)}")



