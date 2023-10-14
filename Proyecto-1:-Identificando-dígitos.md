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
* Se decidio utilizar baja dimensionalidad para el entrenamiento de datos ya que no hay muchas variaciones sutiles o detalles finos, por lo que la baja dimensionalidad puede representar los datos de manera adecuada. De esta manera, tambien podemos evitar el sobreajuste, y tener un rendimiento mas alto en los modelos. Se redujo la dimensionalidad con TSNE.

### Modelos
Se decidio usar 7 modelos diferentes, los cuales son los siguientes:
* Regresión Logística
* Random Forest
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
Despues, se define el metodo de inferencia:
```
def inference(trained_model, X_val):
    if X_val.ndim == 1:
        X_val = X_val.reshape(1, -1)

    data = scaler.transform(X_val)
    preds = trained_model.predict(data)

    return preds
```
# Análisis de resultados
Antes de observar los resultados, se puede definir cada metodo, asi como la expectativa general. Cada metodo es de aprendizaje supervisado.
* Regresión Logística
  * Es un modelo simple y eficiente que puede ser adecuado para problemas de clasificación binaria, donde cada dígito se clasifica como "presente" o "ausente".
  * Es rápido de entrenar y puede manejar grandes conjuntos de datos.
  * En este caso, puede capturar fácilmente las relaciones entre los píxeles y realizar predicciones rápidas, ya que se redujo la dimensionalidad, aunque su simplicidad podría significar que no funcione tan bien.
* Random Forest
  * Random Forest es un conjunto de árboles de decisión que se entrenan utilizando el método de "ensamble". Cada árbol se entrena con una muestra aleatoria de datos
  * Aunque Random Forest puede manejar problemas de baja dimensionalidad, este sirve mas para capturar relaciones complejas en los datos, lo cual no puede no ser completamente aprovechado en este caso.
  * De igual manera, es probable que tenga buen rendimiento.
* SVM
  * Encuentra un hiperplano óptimo en el espacio de características que mejor separa las diferentes clases.
  * SVM puede funcionar bien, ya que puede capturar las relaciones importantes sin importar el nivel de la dimensionalidad.
* Árbol de decisiones
  * Los árboles de decisión se basan en un conjunto de reglas de decisión para realizar predicciones.
  * Este puede ser adecuado para el problema porque son faciles de interpretar, y seria efectivo en este tipo de problemas.
* KNN
  * Como el nombre indica, clasifica una instancia basándose en las clases de sus vecinos más cercanos.
  * Ya que los digitos se agrupan bastante cerca, este metodo podria ser muy efectivo, aunque si habria la posibilidad de unos errores.
* GBM
  * GBM es un conjunto de modelos de aprendizaje débil que se combinan para formar un modelo más fuerte. Cada modelo se entrena para corregir los errores del modelo anterior.
  * Podra dar buenos resultados, aunque GBM seria mas adecuado en un problema mas complejo.
* Bayes Ingenuo
  * Es un modelo que se basa en el teorema de Bayes para calcular la probabilidad de que una instancia pertenezca a una clase.
  * Este podria ser efectivo y rapido de entrenar.
## Datos de validación en baja dimensionalidad
Se gráfican los datos:
```
def vis_low_dim(data_val, preds, model_type):
    fig, ax = plt.subplots(1, 1, figsize=(4,4))
    fig.suptitle(f"Puntos clasificados {model_type} (2 dimensiones)")

    # Buscamos la cantidad de grupos que hay en los datos de validación
    groups = np.unique(preds)
    n_groups = len(groups)
    # Graficamos los datos, con un color diferente para cada clase/grupo
    print(f"Datos {data_val.shape}, predicciones {preds.shape}, clases/grupos {n_groups}")

    # TODO: Reduce los datos de VALIDACIÓN data_val a dos dimensiones para poder visualizarlos
    reduced_data = TSNE(n_components=2).fit_transform(data_val)
    for g in groups:
        # TODO: Grafica los datos de VALIDACIÓN reducidos (reduced_data.shape = (N, 2))
        # Tal que grafiques aquellos que correspondan al grupo/clase group
        # Investiga plt.scatter, np.where o cómo filtrar arreglos dada una condición booleana
        plot_data = reduced_data[preds == g]
        ax.scatter(plot_data[:, 0], plot_data[:, 1], label=f"Grupo {g}")
        ...
    fig.show()
    fig.legend()

modelo = trained_models["logistic_regression"]
# Llamamos a inferencia de tu modelo
for model_type, modelo in trained_models.items():
    preds = inference(modelo, data_val)
    vis_low_dim(data_val, preds, model_type)
```
Se obtuvieron las siguientes gráficas:
### Regresión Logística
![](https://i.ibb.co/KNpxDLt/logisticreg.png)
### Random Forest
![](https://i.ibb.co/cQv4DDh/randomforest.png)
### SVM
![](https://i.ibb.co/nsTB8Hp/svm.png)
### Árbol de decisiones
![](https://i.ibb.co/7tdWjDn/decisiontree.png)
### KNN
![](https://i.ibb.co/qFzY5WF/knn.png)
### GBM
![](https://i.ibb.co/DpKJq1y/gbm.png)
### Bayes Ingenuo
![](https://i.ibb.co/LpGKXQP/naivebayes.png)

* **¿Que representa cada color en las imagenes?**

Las clases o grupos, que serian los digitos.
* **Dada la imagen, ¿Parece que el modelo entrenado ha aprendido algo con sentido? Explica tu razonamiento.**

Se podria decir que todos los modelos aprendieron algo con sentido y logico, ya que en cada una de las graficas, se puede inferir como es que cada modelo decidio agrupar las clases, y tambien se puede observar que en para todos el proceso es efectivo de una manera u otra.
## Visualizar imagenes en cada grupo/clase
Utilizando el metodo de inferencia definido anteriormente, se grafican las imagenes con los valores del dataset y se demuestran los resultados obtenidos de cada modelo, "Pred" siendo el resultado del modelo, y "GT" siendo la etiqueta respectiva del dato.
### Regresión Logística
![](https://i.ibb.co/QNHm21p/logisticreg.png)
### Random Forest
![](https://i.ibb.co/nwCBzWX/randomforest.png)
### SVM
![](https://i.ibb.co/JjnN6tV/svm.png)
### Árbol de decisiones
![](https://i.ibb.co/JsX6WTj/decisiontree.png)
### KNN
![](https://i.ibb.co/q5HFMhh/knn.png)
### GBM
![](https://i.ibb.co/nC1k13q/gbm.png)
### Bayes Ingenuo
![](https://i.ibb.co/Tvvp6Rk/naive-bayes.png)

## Comparar rendimento de distintos modelos
En esta seccion se verificara la precisión de cada modelo, utilizando el siguiente código:
```
from sklearn import metrics
from sklearn.metrics import accuracy_score

for name, trained_model in trained_models.items():
    preds = inference(trained_model, data_val)
    score = accuracy_score(target_val, preds)
    print(f"Modelo {name}: {score}")
```
Los resultados obtenidos fueron los siguientes:

![](https://i.ibb.co/jg7Rfjr/prec.png)
* **¿Funcionó mejor entrenar en alta o baja dimensionalidad?**

Baja dimensionalidad, gracias al uso de TSNE.
* **¿Funcionó mejor usar un método de aprendizaje supervisado o no supervisado?**

No se hizo uso de métodos de aprendizaje no supervisado. Sin embargo, ya que el dataset cuenta con etiquetas, se podría decir que es mejor utilizar metodos de aprendizaje supervisado.
* **¿Probaste algún método de preprocesamiento distinto?**

No.
* **¿Funcionó mejor usar imágenes normalizadas o no normalizadas?**

Normalizadas, ya que estandariza la información de manera que los modelos pueden utilizarla mejor.
# Conclusión
Para concluir, se puede decir que el uso de la reducción de dimensionalidad con TSNE fue bastante util para varios de los metodos, ya que estos sirven de manera mas efectiva en datasets que tienen elementos con menos variables. Sin embargo, esto implico sacrificar la complejidad en la que se enfocan algunos otros metodos, por lo que puede ser que estos no hayan sido tan efectivos como hubieran sido en alta dimensionalidad. De igual manera, se puede analizar que los metodos mas complejos, como SVM, Random Forest, y KNN, fueron los que mejor rendimiento tuvieron.