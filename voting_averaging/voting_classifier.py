from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train,y_test = train_test_split(X,y,test_size = 0.3, random_state =42)

model1 = LogisticRegression(max_iter =100)
model2= DecisionTreeClassifier(max_depth = 5)
model3 = SVC(probability=True)  

# Voiting classifier

voting_clf = VotingClassifier(
    estimators=[("lr",model1),("dt",model2),("svc",model3)],
    #voting = "hard " # hard and soft
    voting ="soft"
    )

#training
voting_clf.fit(X_train,y_train)

# prediction 
y_pred = voting_clf.predict(X_test)
# evaluation

print(f"Voting Classifier : {accuracy_score(y_test,y_pred)}")
