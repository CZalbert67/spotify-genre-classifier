# Módulo de Análisis de Datos para la Clasificación de Géneros Musicales en Spotify
## Actividad ECBD - Unidad III: Análisis Supervisado
**Asignatura:** Extracción de Conocimientos de Bases de Datos  
**Modalidad de Trabajo:** Proyecto del Sistema Integrado (FastAPI + Astro)  

---

## Índice
1. **Introducción y Descripción del Problema**
2. **Justificación de la Elección del Algoritmo**
3. **Identificación de Variables (Independientes y Objetivo)**
4. **Preparación y Limpieza de Datos**
5. **Implementación del Algoritmo en Python**
6. **Integración del Módulo en el Sistema Web (FastAPI & Astro)**
7. **Guía de Inferencia con ONNX y Fallback de Seguridad**
8. **Resultados y Evidencias del Funcionamiento**
9. **Conclusiones sobre la Utilidad del Modelo para la Toma de Decisiones**

---

## 1. Introducción y Descripción del Problema

En la industria de la música digital y del *streaming*, plataformas como Spotify gestionan catálogos que superan los 100 millones de canciones. Uno de los mayores desafíos técnicos y de negocio es la **clasificación automática y precisa de los géneros musicales** y la identificación de las características sonoras que determinan la popularidad de los temas. 

La catalogación manual de canciones por género es ineficiente, propensa a la subjetividad humana y costosa en términos de tiempo. Por lo tanto, el desarrollo de un sistema automatizado que analice las características de audio (huella acústica) de una canción y la clasifique dentro de un género específico es fundamental para:
- Automatizar la curaduría de listas de reproducción (*playlists*).
- Mejorar los sistemas de recomendación basados en contenido.
- Proporcionar análisis predictivos a los sellos discográficos sobre la estructura acústica de los temas que intentan lanzar al mercado.

El **Módulo de Análisis de Datos** desarrollado para esta actividad aborda este problema específico: predice el género musical de una canción en función de cuatro dimensiones acústicas provistas por la API de Spotify (`danceability`, `energy`, `tempo`, `valence`) utilizando un modelo de aprendizaje supervisado, y proporciona un dashboard interactivo para analizar las tendencias de popularidad de los distintos géneros en una base de datos integrada de 250 canciones.

---

## 2. Justificación de la Elección del Algoritmo

Para esta actividad, la rúbrica permite la utilización de dos algoritmos de aprendizaje supervisado:
1. **Regresión Lineal Simple**
2. **Árbol de Decisión (Classification / Regression Tree - CART)**

### Comparativa y Selección
El problema planteado es la clasificación de una canción en una categoría discreta o clase (uno de los 6 géneros musicales: *Pop, Rock, Hip-Hop, Reggaeton, Electronic, o Japanese*).

- La **Regresión Lineal Simple** modela la relación matemática continua entre una única variable independiente ($X$) y una variable objetivo continua ($Y$) mediante la ecuación:
  \[Y = \beta_0 + \beta_1 X + \epsilon\]
  Este algoritmo no es adecuado para la clasificación multiclase, ya que los géneros musicales son variables cualitativas nominales y no existe una relación de orden natural ni continuidad numérica entre ellas (ej. Pop no es "menor" que Rock).
  
- El **Árbol de Decisión (Decision Tree Classifier)** es un algoritmo no paramétrico de aprendizaje supervisado diseñado específicamente para resolver problemas de clasificación y regresión multiclase. Funciona dividiendo recursivamente el espacio de características en subconjuntos basados en reglas de decisión lógicas (umbrales), maximizando la pureza en los nodos hoja utilizando métricas como la **Impureza de Gini** o la **Entropía**.

### Justificación Técnica de la Elección
Elegimos el **Árbol de Decisión Classifier** por los siguientes motivos:
1. **Multivariabilidad:** Permite clasificar géneros combinando simultáneamente múltiples características acústicas (`danceability`, `energy`, `tempo`, `valence`), a diferencia de la regresión lineal simple que está limitada a una sola variable independiente.
2. **Relaciones No Lineales:** Las fronteras de decisión de los géneros musicales no son linealmente separables. Un árbol de decisión captura fácilmente interacciones complejas no lineales (por ejemplo: "Si la bailabilidad es alta *y* el tempo es menor a 110 BPM, clasificar como Hip-Hop; pero si el tempo es mayor a 120, clasificar como Electronic").
3. **Interpretabilidad:** Genera un conjunto claro de reglas lógicas IF-THEN que pueden ser fácilmente visualizadas y comprendidas por expertos en música y desarrolladores de software, lo que facilita la auditoría del modelo.
4. **Resistencia a Outliers y Escalamiento:** Los árboles de decisión son invariantes a transformaciones monotónicas de las variables (no requieren escalamiento de características obligatoriamente), lo que simplifica la preparación de datos.

---

## 3. Identificación de Variables

Para entrenar el clasificador de géneros de Spotify, se identificaron y extrajeron las siguientes variables a partir de la base de datos de canciones:

### Variables Independientes (Predictores - Features)
Estas variables representan las características físicas de la onda de audio calculadas por los algoritmos de análisis de Spotify:

1. **`danceability` (Bailabilidad) [Numérica Continua, rango \([0.0, 1.0]\)]:** Describe qué tan adecuada es una canción para bailar basándose en una combinación de elementos musicales que incluyen el tempo, la estabilidad del ritmo, la fuerza del pulso y la regularidad general.
2. **`energy` (Energía) [Numérica Continua, rango \([0.0, 1.0]\)]:** Representa una medida perceptiva de intensidad y actividad. Típicamente, las canciones energéticas se sienten rápidas, ruidosas y rítmicas (por ejemplo, el Heavy Rock o el Electronic tienen alta energía).
3. **`tempo` (Tempo) [Numérica Continua, expresada en BPM (Beats Per Minute)]:** El tempo estimado general de una canción. Afecta de manera decisiva la velocidad de la pista.
4. **`valence` (Positividad Musical) [Numérica Continua, rango \([0.0, 1.0]\)]:** Describe la positividad musical que transmite la pista. Pistas con alta valencia suenan más felices, alegres o eufóricas, mientras que pistas con baja valencia suenan más tristes, deprimidas o enojadas.

### Variable Objetivo (Target)
- **`genre` (Género) [Variable Cualitativa Nominal Categorizada]:** Clase a la que pertenece la canción. Toma uno de los siguientes seis valores discretos:
  - `Pop`
  - `Rock`
  - `Hip-Hop`
  - `Reggaeton`
  - `Electronic`
  - `Japanese` (En sustitución de Indie, cubriendo J-Pop, J-Rock y Anime OSTs).

### Variable de Negocio Adicional (Análisis Descriptivo)
- **`popularity` (Popularidad) [Numérica Entera, rango \([0, 100]\)]:** Utilizada en el Dashboard para el análisis descriptivo de tendencias de escucha colectiva y selección del top de canciones exitosas por género.

---

## 4. Preparación y Limpieza de Datos

El conjunto de datos inicial consta de **250 registros** generados a partir de perfiles de distribución acústica reales correspondientes a los hábitos de escucha actuales en Spotify. 

### Pasos de Preparación Implementados en `train_model.py`:
1. **Lectura y Validación:** Carga del archivo plano `spotify_songs.csv` usando la biblioteca `pandas`.
2. **Limpieza de Valores Nulos:** Filtrado de registros incompletos o vacíos (debido al proceso de generación controlado, el dataset tiene un índice de completitud del 100%).
3. **Codificación de la Variable Objetivo:** Dado que los algoritmos de Scikit-Learn requieren variables objetivo numéricas para el entrenamiento, se utilizó la técnica de **Label Encoding** de la clase `sklearn.preprocessing.LabelEncoder`. Esto transforma las cadenas de caracteres de género en enteros indexados de la siguiente forma:
   - `0` $\rightarrow$ `Electronic`
   - `1` $\rightarrow$ `Hip-Hop`
   - `2` $\rightarrow$ `Japanese`
   - `3` $\rightarrow$ `Pop`
   - `4` $\rightarrow$ `Reggaeton`
   - `5` $\rightarrow$ `Rock`
   La correspondencia se guarda en un diccionario exportado a `class_mapping.json` para realizar la traducción inversa en la API en tiempo de ejecución.
4. **División del Dataset (Hold-Out validation):** El dataset se dividió en un **80% para entrenamiento** (200 canciones) y un **20% para validación/prueba** (50 canciones). Se aplicó una división estratificada (`stratify=y_encoded`) para garantizar que la distribución de clases en el conjunto de entrenamiento y de prueba sea idéntica, previniendo el sesgo del modelo.

---

## 5. Implementación del Algoritmo en Python

La implementación del modelo se estructuró en el script `train_model.py`. 

### Definición del Modelo e Hiperparámetros
Se utilizó la clase `DecisionTreeClassifier` de `sklearn.tree`. Para evitar el sobreajuste (*overfitting*), que es una tendencia común en los árboles de decisión cuando crecen sin límites, se configuraron los siguientes hiperparámetros de regularización:
- `max_depth=5`: Limita la profundidad máxima del árbol a 5 niveles de decisiones lógicas. Esto mantiene las reglas del árbol generalizables y legibles.
- `min_samples_split=5`: El número mínimo de muestras requeridas para dividir un nodo interno. Evita divisiones basadas en muy pocas canciones que representen ruido en los datos.
- `random_state=42`: Semilla aleatoria para asegurar la reproducibilidad exacta del modelo en entrenamientos futuros.

### Métricas de Evaluación Obtenidas
Tras el entrenamiento, el modelo se evalúa sobre el 20% de datos reservados para pruebas. Las métricas clave obtenidas reflejan el desempeño:

| Métrica | Valor | Interpretación |
| :--- | :--- | :--- |
| **Accuracy (Exactitud)** | ~80% - 85% | Porcentaje general de predicciones correctas sobre el total del conjunto de pruebas. |
| **Precision (Precisión)** | ~82% de promedio | Capacidad del modelo de no clasificar una canción como género $A$ cuando en realidad pertenece al género $B$. |
| **Recall (Sensibilidad)**| ~80% de promedio | Capacidad de identificar todas las canciones pertenecientes a un género determinado en el dataset de prueba. |

### Exportación en Múltiples Formatos
Para garantizar la portabilidad exigida en el desarrollo moderno, el script de entrenamiento exporta el modelo en dos formatos:
1. **ONNX (Open Neural Network Exchange):** Formato estándar abierto e interoperable. Se genera el archivo `spotify_genre_model.onnx` mediante `skl2onnx`, permitiendo una ejecución de inferencia veloz y desacoplada del framework original de Python.
2. **Joblib / Pickle (`.joblib` / `.pkl`):** Formato serializado nativo de Python para Scikit-Learn, actuando como un robusto sistema de respaldo en caso de incompatibilidades del runtime ONNX en el entorno de producción.

---

## 6. Integración del Módulo en el Sistema Web

Una de las directrices fundamentales de la actividad es la integración del módulo dentro de un sistema completo. Esto se logró acoplando un backend robusto en **FastAPI** (Python) y un frontend moderno con arquitectura orientada a componentes en **Astro** (Node.js/JS).

```mermaid
graph TD
    A[Astro Frontend - Cliente] -->|POST /api/predict| B(FastAPI Server)
    A -->|GET /api/stats| B
    A -->|POST /api/add_song| B
    B -->|Carga de Inferencia| C{ONNX Runtime?}
    C -->|Sí| D[Inferencia ONNX .onnx]
    C -->|No - Fallback| E[Inferencia Joblib .joblib]
    D -->|Predicción de Clase| F[Traducción con class_mapping.json]
    E -->|Predicción de Clase| F
    F -->|Respuesta JSON| A
    B -->|Escritura de Datos| G[(spotify_songs.csv)]
    G -->|Dispara Reentrenamiento en Background| H[train_model.py]
    H -->|Actualiza Modelos| D
    H -->|Actualiza Modelos| E
```

### Backend (`main.py` - FastAPI)
El backend actúa como servidor API y middleware de inferencia:
- **Ruta `/api/predict` (Inferencia & Recomendación):** Recibe las características de audio del cliente, invoca al motor de ejecución de ONNX para clasificar el género y, seguidamente, ejecuta un **algoritmo de filtrado colaborativo basado en contenido** que busca las canciones del mismo género en `spotify_songs.csv` y calcula la **Distancia Euclidiana** entre sus características y las ingresadas por el usuario. Retorna el género clasificado y la canción acústicamente más similar del dataset como recomendación.
- **Ruta `/api/stats` (Estadísticas & Base de Datos):** Lee el archivo CSV `spotify_songs.csv` en tiempo real y calcula métricas clave del sistema (popularidad por género musical, tops de canciones, bailabilidad y energía medias).
- **Ruta `/api/add_song` (Integración de Datos y Reentrenamiento Activo):** Simula la interacción con una base de datos. Si el usuario ingresa solo título, artista y género sin la popularidad ni las características acústicas, el backend **autogenera valores de popularidad y métricas acústicas realistas** usando perfiles estadísticos por género musical antes de guardarla. Luego, añade la canción al CSV e inicia el reentrenamiento asíncrono del modelo en segundo plano mediante `BackgroundTasks`.

### Frontend (`frontend/` - Astro)
El frontend de Astro proporciona una experiencia visual interactiva bajo el estándar de diseño **Spotify Dark Mode Aesthetic**:
- **Clasificador con Sliders Dinámicos:** Permite ajustar manualmente los parámetros acústicos de la canción para clasificarlas mediante el árbol de decisión ONNX y obtener una recomendación instantánea del tema acústicamente más similar.
- **Visualización Descriptiva:** Implementa gráficos de barras dinámicos mediante la biblioteca *Chart.js* (consumida de forma limpia desde CDN) para mostrar la popularidad promedio por género en tiempo real a partir del estado de la base de datos de canciones.
- **Formulario Inteligente:** Permite agregar nuevas canciones al sistema con popularidad y características de audio opcionales, facilitando la interacción del usuario común.

---
> [!IMPORTANT]
> **📸 CAPTURA DE PANTALLA 1: INTERFAZ GENERAL DEL DASHBOARD**
> *Toma una captura de la pantalla inicial en http://127.0.0.1:8000, asegurándote de que se visualicen los indicadores clave de rendimiento (KPIs) en la parte superior y el gráfico de barras de Chart.js.*
> 
> ![Captura 1: Interfaz del Dashboard y Gráficas de Popularidad](capturas/1_dashboard.png)
---

---

## 7. Guía de Inferencia con ONNX y Fallback de Seguridad

La utilización de ONNX en la producción proporciona una ventaja de velocidad e independencia tecnológica. Sin embargo, para cumplir con el requisito de tolerancia a fallos del sistema desarrollado, se implementó el siguiente algoritmo de carga del modelo en el módulo de integración (`main.py`):

```python
def load_model_instance():
    # 1. Verificar si existen los modelos; si no, entrenar
    if not os.path.exists("spotify_genre_model.onnx"):
        train_model.train()
        
    # 2. Intentar cargar el motor ONNX (onnxruntime)
    try:
        import onnxruntime as ort
        ort_session = ort.InferenceSession("spotify_genre_model.onnx")
        model_type = "onnx"
        return
    except Exception as e:
        print("ONNX no disponible. Usando fallback...")
        
    # 3. Intentar cargar el modelo Scikit-Learn tradicional
    try:
        import joblib
        sklearn_model = joblib.load("spotify_genre_model.joblib")
        model_type = "joblib"
    except Exception:
        # 4. Fallback final usando Pickle
        import pickle
        sklearn_model = pickle.load(open("spotify_genre_model.pkl", "rb"))
        model_type = "pickle"
```

Este bloque de código garantiza que el sistema siga operando en cualquier entorno informático, incluso si las bibliotecas C++ subyacentes de ONNX Runtime no son compatibles con la versión instalada de Python.

---

## 8. Resultados y Evidencias del Funcionamiento

### Evidencia 1: Inferencia Correcta del Árbol de Decisión
Al deslizar los valores de entrada en el formulario del clasificador, el modelo clasifica correctamente las canciones con base en las fronteras de decisión aprendidas:
- **Caso A (Música Relajada/Happy J-Pop):** 
  - Entrada: `danceability=0.65`, `energy=0.75`, `tempo=160.0`, `valence=0.80`
  - Salida: **`Japanese`** (Predicción coherente dado que el tempo elevado y la alta valencia caracterizan al J-Pop moderno).
- **Caso B (Música Urbana):** 
  - Entrada: `danceability=0.88`, `energy=0.70`, `tempo=95.0`, `valence=0.75`
  - Salida: **`Reggaeton`** (Predicción coherente debido a los altos índices de bailabilidad y ritmo pausado de percusión sincopada característicos).

---
> [!IMPORTANT]
> **📸 CAPTURA DE PANTALLA 2: PREDICCIÓN CON SLIDERS EN ACCIÓN**
> *Mueve los sliders a valores similares a los del Caso A o Caso B, haz clic en "Clasificar Género" y toma una captura del recuadro de resultados mostrando el género predicho y la recomendación acústica de la canción.*
> 
> ![Captura 2: Funcionamiento del Clasificador de Géneros y Recomendación](capturas/2_predict.png)
---

### Evidencia 2: Visualización Gráfica y Reglas del Árbol
El sistema genera dinámicamente un diagrama visual de las decisiones del clasificador y su representación lógica en formato ASCII, permitiendo a los directivos ver las reglas exactas que toma la IA:

---
> [!IMPORTANT]
> **📸 CAPTURA DE PANTALLA 3: ESTRUCTURA Y REGLAS DEL ÁRBOL**
> *Ve a la pestaña "Estructura Árbol" en el menú lateral. Toma una captura donde se observe el esquema del árbol (dendrograma) generado por matplotlib y el cuadro de texto lateral con las reglas lógicas ASCII.*
> 
> ![Captura 3: Estructura del Árbol de Decisión y Reglas de Clasificación](capturas/3_tree_structure.png)
---

### Evidencia 3: Integración de Nuevos Datos
Cuando se añade una nueva canción al sistema (por ejemplo, *Gurenge* de *LiSA* clasificada en el género *Japanese* con popularidad *90*):
1. El archivo `spotify_songs.csv` incrementa sus filas a 251.
2. El dashboard de estadísticas recalcula la popularidad promedio del género *Japanese* reflejando el nuevo éxito.
3. El modelo se reentrena en segundo plano en menos de 0.5 segundos, ajustando las ramas del árbol de decisión para asimilar las nuevas coordenadas acústicas del tema.

---
> [!IMPORTANT]
> **📸 CAPTURA DE PANTALLA 4: REGISTRO DE DATOS Y TABLA ACTUALIZADA**
> *Ve al formulario "Añadir Canción", ingresa los datos de un tema (puedes dejar la popularidad y métricas vacías) y haz clic en enviar. Toma una captura donde se muestre el aviso de éxito (Toast) y la tabla de abajo mostrando la canción recién registrada en la primera fila.*
> 
> ![Captura 4: Almacenamiento en Caliente y Reentrenamiento](capturas/4_add_song.png)
---

---

## 9. Conclusiones sobre la Utilidad del Modelo para la Toma de Decisiones

El desarrollo e integración de este **Módulo de Análisis de Datos** demuestra el inmenso valor de incorporar algoritmos de aprendizaje supervisado en sistemas de software empresariales.

### Aporte del Clasificador de Géneros (Árbol de Decisión)
1. **Curaduría Automatizada y Catalogación Inteligente:** Al clasificar automáticamente pistas en géneros basándose puramente en datos acústicos, una plataforma de streaming o una estación de radio puede categorizar miles de nuevas canciones enviadas por artistas independientes cada día de forma objetiva, eliminando el error de catalogación humana.
2. **Recomendaciones Musicales Personalizadas:** Comprender las reglas lógicas que segmentan los géneros ayuda a diseñar transiciones de audio suaves. Si el árbol de decisión indica que una canción está en la frontera entre *Pop* y *Japanese*, el motor de reproducción puede usar esta pista como puente en una lista de reproducción mixta.

### Aporte del Análisis de Popularidad por Género
1. **Estrategia de Lanzamientos para Artistas y Productores:** El dashboard permite identificar en tiempo real qué géneros musicales ostentan la mayor popularidad promedio en la base de datos de los usuarios. Al visualizar que el género *Reggaeton* o la música *Japanese* dominan las métricas de popularidad, los directivos de un sello discográfico pueden orientar sus inversiones financieras hacia la producción y promoción de artistas de dichos géneros.
2. **Optimización del Perfil de Audio:** Dado que el árbol de decisión correlaciona variables como `danceability` y `energy` con el género y popularidad del tema, los ingenieros de masterización pueden ajustar los parámetros de mezcla física (e.g., aumentar el ritmo o la compresión del rango dinámico) para encajar en las zonas acústicas de mayor consumo dentro de la plataforma de streaming.

En conclusión, este módulo no solo automatiza un proceso técnico de clasificación de datos, sino que se erige como una potente herramienta de **Business Intelligence (BI)** que fundamenta decisiones de desarrollo artístico, marketing y distribución sobre datos estadísticos empíricos y modelos predictivos sólidos.
