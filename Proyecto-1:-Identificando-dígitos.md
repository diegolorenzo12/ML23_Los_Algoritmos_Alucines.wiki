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

# Sección 1: Análisis de datos
Primeramente, se cargan los datos del dataset para separarlos en entrenamiento y validación. Con esto, podemos notar que cada elemento cuenta con 64 variables (cada uno correspondiendo a un pixel, siendo una imagen de 8x8). 64 variables son demasiadas para visualizar adecuadamente, por lo que se hara uso de metodos de reducción de dimensionalidad.
## Reducción de dimensionalidad
Para comprender las variables de cada elemento, haremos uso de los metodos PCA y TSNE para reducir la dimensionalidad a solo 2 variables.
```
# TSNE
reduced_data_tsne = TSNE(n_components=2).fit_transform(data_val)

# PCA
reduced_data_PCA = PCA(n_components=2).fit_transform(data_val)
```

Despues, utilizando las dos variables reducidas, graficamos ambos metodos para visualizarlos. Se obtuvieron los siguientes resultados:
![Graficas que demuestran la manera en que PCA y TSNE redujeron las variables a 2 dimensiones, donde cada color es un grupo o clase. En TSNE se pueden observar grupos concretos y discernibles, mientras que PCA tiene grupos mas dispersos y ruidosos.](https://i.ibb.co/M6LB6GW/dimres.png)

