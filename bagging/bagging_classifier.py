#import libraries

from sklearn.ensemble import BaggingClassifier   # bagging modeli
from sklearn.tree import DecisionTreeClassifier   # bagging içinde kullanılacak olan weak learner
from sklearn.datasets import load_iris   # kullanılacak olan veri seti
from sklearn.model_selection import train_test_split  # train test split fonksiyonu 
from sklearn.metrics import accuracy_score  # metrik doğruluk 



# load dataset -> iris veri seti 

iris = load_iris()

X = iris.data #features
y = iris.target # target variable

# data train and test split

X_train , X_test, y_train , y_test = train_test_split(X, y, test_size=0.3, random_state= 42)

# define base model : decision tree

base_model = DecisionTreeClassifier(random_state=42)

# create bagging model

bagging_model = BaggingClassifier(
    estimator = base_model, #temel model: karar ağacı
    n_estimators= 2,  #kullanılacak model sayısı
    max_samples=0.8, # her modelin kullanacağı ornek oranı
    max_features=0.1, #her modelin kullanacağı özellik oranı
    bootstrap=False, #örneklerin tekrar seçilmesine izin verdim
    random_state= 42
    )


# model training

bagging_model.fit(X_train, y_train)
 
# model testing
y_pred = bagging_model.predict(X_test)


#evulate model accuracy 
accuracy = accuracy_score(y_test, y_pred)
print(f"accuarcy : {accuracy} ")
