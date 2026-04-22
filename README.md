# Machine Learning Ensemble Methods

Bu depo, makine öğrenmesi topluluk (ensemble) yöntemlerini uygulamalı olarak keşfetmek ve karşılaştırmak amacıyla oluşturulmuştur. Farklı ensemble algoritmalarını (Bagging, Boosting, Stacking, Voting ve Averaging) kullanarak modellerin performansını değerlendirmektedir.

## Özellikler

- **Bagging**: Bagging Classifier, Extra Trees Classifier, Random Forest Classifier ve Regresyon modelleri
- **Boosting**: AdaBoost, Gradient Boosting, XGBoost, LightGBM ve CatBoost sınıflandırıcı ve regresyon modelleri
- **Stacking**: Stacking Classifier ve Regresyon
- **Voting & Averaging**: Voting Classifier ve Averaging yöntemleri
- **Hiperparametre Ayarlama**: Model optimizasyonu için hiperparametre tuning
- **Özellik Mühendisliği**: Veri ön işleme ve özellik mühendisliği teknikleri

## Gereksinimler

- Python 3.7+
- Gerekli kütüphaneler: scikit-learn, xgboost, lightgbm, catboost, pandas, numpy, matplotlib

## Kurulum

1. Depoyu klonlayın:
   ```
   git clone <repo-url>
   cd machine_learning_ensemble_methods
   ```

2. Gerekli bağımlılıkları yükleyin:
   ```
   pip install -r requirements.txt
   ```
   (Eğer requirements.txt yoksa, yukarıdaki kütüphaneleri manuel olarak yükleyin)

## Kullanım

Her klasördeki Python dosyalarını çalıştırarak ilgili modelleri test edebilirsiniz. Örneğin:

- Bagging modelleri için: `python bagging/bagging_classifier.py`
- Boosting modelleri için: `python boosting_guclendirme/adaboosting_classifier.py`
- Stacking için: `python stacking/stacking_classifier.py`

Modeller, `data/energy_efficiency.csv` veri setini kullanarak eğitilir ve performans metrikleri gösterilir.

## Proje Yapısı

```
machine_learning_ensemble_methods/
├── README.md
├── bagging/
│   ├── bagging_classifier.py
│   ├── extratree_classifier.py
│   ├── randomforest_classifier.py
│   └── regression.py
├── boosting_guclendirme/
│   ├── adaboosting_classifier.py
│   ├── adaboosting_regressor.py
│   ├── catboost_classifier.py
│   ├── catboost_regressor.py
│   ├── gradient_boosting_classifier.py
│   ├── gradient_boosting_regressor.py
│   ├── lgbm_classifier.py
│   ├── lgbm_regressor.py
│   ├── xgboost_classifier.py
│   ├── xgboost_regressor.py
│   └── catboost_info/
│       ├── catboost_training.json
│       ├── learn_error.tsv
│       ├── test_error.tsv
│       ├── time_left.tsv
│       ├── learn/
│       └── test/
├── hyperparameter_feature_enginnering/
│   ├── feature_engineering.py
│   └── hyperparameter_tununing.py
├── stacking/
│   ├── stacking_classifier.py
│   └── stacking_regressor.py
├── voting_averaging/
│   ├── averaging.py
│   └── voting_classifier.py
└── data/
    └── energy_efficiency.csv
```

## Veri Seti

Proje, enerji verimliliği veri setini (`data/energy_efficiency.csv`) kullanmaktadır. Bu veri seti, bina özelliklerine göre ısı yükü ve soğutma yükü tahminleri için kullanılır.

## Katkıda Bulunma

Katkılarınızı memnuniyetle karşılıyoruz! Lütfen bir pull request gönderin veya issue açın.

## Lisans

Bu proje MIT Lisansı altında lisanslanmıştır.

