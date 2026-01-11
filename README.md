# Clasificación de Niveles de Obesidad mediante Machine Learning

## 📋 Descripción del Proyecto

Este proyecto implementa un sistema de clasificación multiclase para predecir el nivel de obesidad de un individuo basándose en sus hábitos alimentarios, condiciones físicas y factores demográficos. El objetivo es construir modelos de aprendizaje automático que permitan clasificar el estado nutricional de una persona en una de las **7 categorías posibles**, facilitando así intervenciones preventivas en salud pública.

## 🎯 Tipo de Problema

**Clasificación Multiclase Supervisada**: Se trata de un problema de clasificación donde la variable objetivo (`NObeyesdad`) puede tomar **7 valores discretos** que representan diferentes niveles de peso y obesidad. Es supervisado porque el modelo aprende de datos históricos etiquetados.

## 📊 Dataset

### Fuente de Datos
- **Nombre:** Obesity Levels Estimation Dataset
- **Fuente:** Kaggle (disponible a través de [Fatemeh Mehrparvar](https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels))
- **Volumen:** 2,111 instancias y 17 atributos
- **Características:** Combina datos reales de México, Perú y Colombia con datos sintéticos generados mediante SMOTE

### Variables del Dataset

#### Variable Objetivo (Target)
- `NObeyesdad`: Nivel de obesidad con 7 categorías:
  - Insufficient_Weight (Peso Insuficiente)
  - Normal_Weight (Peso Normal)
  - Overweight_Level_I (Sobrepeso Nivel I)
  - Overweight_Level_II (Sobrepeso Nivel II)
  - Obesity_Type_I (Obesidad Tipo I)
  - Obesity_Type_II (Obesidad Tipo II)
  - Obesity_Type_III (Obesidad Tipo III)

#### Variables de Entrada (16 atributos)

**Demográficas y Genéticas:**
- `Age` (Edad): Edad numérica
- `Gender` (Género): Female/Male
- `Height` (Altura): Altura en metros
- `Weight` (Peso): Peso en kilogramos
- `family_history_with_overweight` (Historial familiar): yes/no

**Hábitos Alimenticios:**
- `FAVC` (Alimentos calóricos): Frecuencia de consumo de alimentos altos en calorías (yes/no)
- `FCVC` (Consumo de vegetales): Frecuencia de consumo de vegetales
- `NCP` (Número de comidas): Número de comidas principales al día
- `CAEC` (Comida entre horas): Frecuencia de consumo entre comidas (no/Sometimes/Frequently/Always)
- `CH2O` (Consumo de agua): Cantidad de agua consumida diariamente
- `CALC` (Consumo de alcohol): Frecuencia de consumo de alcohol (no/Sometimes/Frequently/Always)

**Estilo de Vida:**
- `SMOKE` (Fumador): yes/no
- `SCC` (Monitoreo de calorías): Si realiza seguimiento de calorías (yes/no)
- `FAF` (Actividad física): Frecuencia de actividad física semanal
- `TUE` (Tiempo tecnológico): Tiempo de uso de dispositivos tecnológicos
- `MTRANS` (Medio de transporte): Public_Transportation/Walking/Automobile/Motorbike/Bike

## 🔧 Metodología

### 1. Preprocesamiento de Datos
- **Label Encoding**: Para variables binarias (Gender, FAVC, SCC, SMOKE, family_history_with_overweight)
- **Mapeo Ordinal**: Para variables categóricas ordinales (CALC, CAEC)
- **One-Hot Encoding**: Para variables nominales (MTRANS)
- **StandardScaler**: Normalización de variables numéricas
- **Label Encoding**: Para la variable objetivo (NObeyesdad)

### 2. División de Datos
- **80%** para entrenamiento (1,688 instancias)
- **20%** para test (423 instancias)
- División estratificada para mantener proporciones de clases

### 3. Modelos Implementados

#### 🧠 Red Neuronal Artificial (RNA)
- **Arquitectura:**
  - Capa de entrada: 20 características
  - Capa oculta 1: 64 neuronas con activación ReLU
  - Capa oculta 2: 32 neuronas con activación ReLU
  - Capa de salida: 7 neuronas con activación Softmax
- **Optimizador:** Adam
- **Función de pérdida:** Sparse Categorical Crossentropy
- **Épocas:** 50
- **Batch size:** 32
- **Resultado:** 94.80% de precisión en test

#### 🌳 Árbol de Decisión
- **Profundidad máxima:** 10
- **Resultado:** 91.02% de precisión en test

#### 🌲 Random Forest
- **Número de estimadores:** 100 árboles
- **Resultado:** 95.27% de precisión en test

## 📈 Resultados

### Comparativa de Modelos

| Modelo | Precisión (Accuracy) | Observaciones |
|:-------|:--------------------:|:--------------|
| **Random Forest** | **95.27%** | Modelo líder, más robusto |
| **Red Neuronal** | **94.80%** | Excelente rendimiento, ligero sobreajuste |
| **Árbol de Decisión** | 91.02% | Simple e interpretable |

### Hallazgos Principales
1. **Todos los modelos superaron el 90% de precisión**, validando la calidad del preprocesamiento y la relevancia de las variables.
2. **Random Forest** demostró ser el más robusto, especialmente en categorías intermedias (Peso Normal, Sobrepeso).
3. La **Red Neuronal** mostró excelente capacidad de generalización a pesar de un ligero sobreajuste en entrenamiento.
4. Los modelos son **extremadamente fiables** para detectar casos de alto riesgo (Obesity Type II y III) con F1-Score cercano a 1.00.

## 🛠️ Requisitos

### Dependencias Principales
```python
kagglehub
pandas
numpy
matplotlib
seaborn
scikit-learn
tensorflow
```

### Instalación
El notebook incluye instalación automática de dependencias. Alternativamente, puedes instalar manualmente:

```bash
pip install kagglehub pandas numpy matplotlib seaborn scikit-learn tensorflow
```

## 📝 Estructura del Notebook

1. **Instalación de librerías**
2. **Carga y descripción del dataset**
3. **Análisis exploratorio de datos (EDA)**
4. **Caracterización del dataset**
5. **Preprocesamiento y transformaciones**
6. **División train/test**
7. **Arquitectura y entrenamiento de Red Neuronal**
8. **Evaluación de modelos**
9. **Modelos alternativos (Árbol de Decisión, Random Forest)**
10. **Comparativa y conclusiones**
11. **Discusión de resultados y mejoras**

## 🚀 Utilidad de la Solución

Este sistema puede ser utilizado para:

1. **Detección Temprana:** Identificar individuos en riesgo de pasar de sobrepeso a obesidad severa basándose en cambios de hábitos.
2. **Políticas de Salud:** Ayudar a instituciones sanitarias a entender qué factores tienen más peso en el desarrollo de la obesidad.
3. **Personalización de Tratamientos:** Proporcionar un marco objetivo para que profesionales de la salud recomienden cambios específicos según el perfil del paciente.

## 🔮 Posibles Mejoras

### Para la Red Neuronal
- Implementar **Dropout** para reducir sobreajuste
- Optimización de hiperparámetros mediante **Grid Search**
- Experimentar con arquitecturas más profundas (3+ capas ocultas)
- Ajuste fino del **Learning Rate** y tamaño de batch

### Generales
- **Feature Engineering:** Crear variables combinadas (ej: ratio de vegetales/comidas)
- **Validación Cruzada:** Implementar K-Fold para mejor evaluación
- **Análisis de Importancia:** Evaluar qué variables son más influyentes

## 👤 Autor

**Jesús del Moral Gómez**  
Fecha: 05/01/2026

---

## 📚 Referencias

- Dataset: [Kaggle - Obesity Levels Dataset](https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels)
- Universidad: UNIR - Máster en Técnicas de Inteligencia Artificial
- Actividad: Actividad 2. Trabajando con redes neuronales y Deep Learning
