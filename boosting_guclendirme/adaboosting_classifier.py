# import libraries
from sklearn.ensemble import AdaBoostClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix
import seaborn as sns 
import matplotlib.pyplot as plt

# load dataset
iris = load_iris()
X = iris.data
y = iris.target

# split dataset train-test

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size= 0.3,random_state=42)


# create model and traninig 

ada_clf= AdaBoostClassifier(
    n_estimators=50,
    learning_rate=1 ,
     random_state= 42
    )
ada_clf.fit(X_train,y_train)


# prediction
y_pred = ada_clf.predict(X_test)
print(f"Accuracy : {accuracy_score(y_test, y_pred)}")


# evaluation with cm

cm = confusion_matrix(y_test,y_pred)

sns.heatmap(cm, annot= True, fmt ="d", cmap = "Blues", xticklabels =iris.target_names, yticklabels=iris.target_names)

plt.xlabel("Prediction ")
plt.ylabel("Gerçek")
plt.show()
