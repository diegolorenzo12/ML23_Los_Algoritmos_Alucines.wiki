# Introducción
En este proyecto se utilizaran 7 diferentes metodos de agrupamiento para resolver el problema de identificar dígitos escritos a mano, para despues analizar y comparar los resultados y precisión de cada metodo en este problema específico. Los metodos utilizados son:
* Regresión Logística
* Random Forest
* SVM
* Árbol de decisiones
* KNN
* GBM
* Bayes Ingenuo

Para el problema se hara uso del Digits Dataset. Tambien se usaran metodos de reduccion de dimensionalidad para visualizar el dataset.

# Análisis de datos
Primeramente, se cargan los datos del dataset para separarlos en entrenamiento y validación. 
```
# Cargamos nuestros datos y los separamos en entrenamiento y validación
data, labels = load_digits(return_X_y=True)
data_train, data_val, target_train, target_val = train_test_split(
    data, 
    labels, 
    test_size=0.25
)
print(f"Imágenes en rango {np.max(data)}, {np.min(data)}")

# Entrenamiento
(n_samples, n_features), n_digits = data_train.shape, np.unique(target_train).size
print(f"# Dígitos: {n_digits}; # Muestras de entrenamiento: {n_samples}; # Variables {n_features}")

# Validación
(n_samples, n_features), n_digits = data_val.shape, np.unique(target_val).size
print(f"# Dígitos: {n_digits}; # Muestras de validación: {n_samples}; # Variables {n_features}")
```
Con esto, podemos notar que cada elemento cuenta con 64 variables (cada uno correspondiendo a un pixel, siendo una imagen de 8x8). 64 variables son demasiadas para visualizar adecuadamente, por lo que se hara uso de metodos de reducción de dimensionalidad.
## Reducción de dimensionalidad
Para comprender las variables de cada elemento, haremos uso de los metodos PCA y TSNE para reducir la dimensionalidad a solo 2 variables.
```
# TSNE
reduced_data_tsne = TSNE(n_components=2).fit_transform(data_val)

# PCA
reduced_data_PCA = PCA(n_components=2).fit_transform(data_val)
```

Despues, utilizando las dos variables reducidas, graficamos ambos metodos para visualizarlos. Se obtuvieron los siguientes resultados:

| ![](https://i.ibb.co/M6LB6GW/dimres.png) |
|:--:|
| En estas gráficas se pueden observar la manera en la que los metodos PCA y TSNE reducen la dimensionalidad a solo 2 variables, donde cada color representa un grupo o clase. En TSNE se pueden observar grupos densos y discernibles, mientras que en PCA son grupos dispersos y ruidosos. |

Con las gráficas, se pueden responder las siguientes preguntas:
* #### **¿Cual método de reducción de dimensionalidad funciona mejor en este caso?**

TSNE.
* ####  **¿Que puedes deducir de esta imagen?**

Se puede observar que TSNE logro agrupar las clases de una manera mas efectiva y facil de visualizar que PCA, ya que PCA tiene grupos que, aunque sean discernibles, se pueden observar varios valores atípicos y grupos menos densos.
* ####  **¿Qué representa cada color en este caso?**

Cada color representa un grupo o clase de elementos dentro del dataset, que en este caso específico representa los números del 0 al 9.

# Implementación
En esta sección, se utilizaran los datos de training asi como sus respectivas etiquetas para entrenar a los distintos modelos. El entrenamiento que se llevara a cabo cuenta con las siguientes características:
### Baja dimensionalidad
* Se decidio utilizar baja dimensionalidad para el entrenamiento de datos ya que no hay muchas variaciones sutiles o detalles finos, por lo que la baja dimensionalidad puede representar los datos de manera adecuada. De esta manera, tambien podemos evitar el sobreajuste, y tener un rendimiento mas alto en los modelos.

### Modelos
Se decidio usar 7 modelos diferentes, los cuales son los siguientes:
* Regresión Logística
* SVM
* Árbol de decisiones
* KNN
* GBM
* Bayes Ingenuo

Mas adelante se explicaran mas a fondo estos modelos, asi como las expectativas de su rendimiento en este caso específico.
### Procesamiento
Se normalizaran los datos para asegurar la precision e integridad de estos.
## Entrenamiento
Primero se necesitan importar las clases requeridas para cada modelo: 
```
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC  
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV
```
Despues, encontramos los valores de normalización.
```
scaler = StandardScaler()
scaler.fit(data_train)
```
Despues, entramos al metodo de train, donde se entrenara cada modelo. Lo primero que hacemos es normalizar los datos:
```
def train(X, label, model_type:str):
      data = scaler.transform(X)
```
Despues, se entrena cada modelo dependiendo del valor de la variabe "model_type", y despues se regresa:
```
if model_type == "logistic_regression":
        estimator = LogisticRegression().fit(data, label)
    elif model_type == "random_forest":
        estimator = RandomForestClassifier().fit(data, label)
    elif model_type == "svm":  
        param_grid = {'C': [0.1, 1, 10, 100], 'kernel': ['linear', 'rbf']} 
        grid_search = GridSearchCV(SVC(), param_grid, cv=5)
        grid_search.fit(data, label)
        estimator = grid_search.best_estimator_
    elif model_type == "decision_tree":
        param_grid = {'max_depth':[5, 10, 15, 20], 'min_samples_split': [2, 5, 10, 20], 'criterion': ['gini', 'entropy']}
        grid_search = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=5)
        grid_search.fit(data, label)
        estimator = grid_search.best_estimator_
    elif model_type == "knn":
        estimator = KNeighborsClassifier().fit(data, label)
    elif model_type == "gbm":
        estimator = GradientBoostingClassifier().fit(data, label)
    elif model_type == "naive_bayes":
        param_grid = {'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]}
        grid_search = GridSearchCV(GaussianNB(), param_grid, cv=5)
        grid_search.fit(data, label)
        estimator = grid_search.best_estimator_
    else:
        raise ValueError("Invalid model_type")
    return estimator
```
Despues, se define el metodo de inference:
