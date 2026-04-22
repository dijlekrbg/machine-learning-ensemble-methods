import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


# diamond veri setini indir
url = "https://gist.githubusercontent.com/sarchak/b87ad2be315ce05f7a047550646f3c41/raw/0c7d83608111f74f212398fc0d2a704e4f8dc499/diamonds.csv"

diamonds = pd.read_csv(url)

# data preprocessing
diamonds["price_category"] = (diamonds["price"]>3000).astype(int) #.astype  boolean'dan integer'a değer çevirir.
X = diamonds.drop(columns = ["price","price_category"])  # bagimsiz degiskenler
y = diamonds.price_category # bagimli degisken

# tarin ve test split
X_train,  X_test, y_train,y_test = train_test_split(X,y,test_size=0.1,random_state=42)

# define catboost
cat_clf= CatBoostClassifier(
    iterations= 500, #500 itearayon (agac) oluştur
    learning_rate= 0.05, 
    depth=8,
    l2_leaf_reg=5, # yaprak düğümleri için l2 regularizasyonu
    loss_function="Logloss" , # ikili sınflandırma için logloss
    eval_metric = "Accuracy",
    cat_features= ['cut','color','clarity'], # kategorik değiskenler
    random_state = 42,
    verbose = 100, # her 100 iterasyonda bir cıktı ver
    early_stopping_rounds= 30 # iyilesme olmazsa erkenden durdur 
    
    )
# training
cat_clf.fit(X_train, y_train, eval_set=(X_test,y_test))

# prediction
y_pred = cat_clf.predict(X_test)

# evaluation
print(f"Acc : {accuracy_score(y_test,y_pred)}")
print(f"Classification report : \n {classification_report(y_test,y_pred)}")

plt.figure()
sns.heatmap(confusion_matrix (y_test,y_pred),  fmt ="d", cmap ="Blues")
plt.xlabel("Tahmin")
plt.ylabel("gerçek")






