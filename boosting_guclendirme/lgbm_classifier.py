from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# veri seti yükleme : breat cancer

data = load_breast_cancer()
X = data.data
y = data.target


# train test split

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3, random_state=42)

# define lgbm Classifer

lgbm_clf = LGBMClassifier(
    n_estimators=200,
    learning_rate= 0.04,
    max_depth =5 ,
    subsample= 0.8, #| her agacı eğitirken kullanilan veri sayisi %80
    colsample_bytree= 0.8, #| her agacı eğitirken kullanilan feature sayisi
    reg_alpha= 0.1, # overfittingini azaltmak için kullanılan parametre L1 
    reg_lambda= 0.2, # L2 regularizasyonu 
    min_child_samples=20, # bir yaprağın bölünebilmesi için gerekli min örnek sayisi 
    min_split_gain= 0.01 , # bir bölünmenin min kazanc esigi 
   
    boosting_type = "gbdt",  # gradient boosting decision tree 
    random_state=42
      )

# trainig

lgbm_clf.fit(X_train,y_train)

# testing 

y_pred = lgbm_clf.predict (X_test)

# evaluation: accuracy, classification report , confusion matrix

print(f"Accuracy: {accuracy_score(y_test,y_pred)}")
print(f"Classification Report : \n {classification_report(y_pred, y_test)}")

cm = confusion_matrix(y_test, y_pred )
plt.figure()
sns.heatmap(cm, annot =True, cmap= "Greens", fmt = "d", xticklabels=data.target_names,
            yticklabels=data.target_names)
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")

