# De ruido a una nota

## VAE vs Flow Matching para generar instrumentos, con un juez AST independiente

**Proyecto Final — Inteligencia Artificial II · UNCuyo**  
**Enzo Palau · Legajo 13686**  
**Muestra de avance**

---

> **La idea:**  Generar la representación tiempo-frecuencia (espectograma) de una nota a partir de dos datos —familia de instrumento y altura— y evaluar si un clasificador independiente reconoce la familia en las muestras generadas (vae y fm).



## 1. La idea

Generar audio musical es caro, en lugar de generar la onda, el proyecto genera su **espectrograma mel**: una imagen de 128×128 donde el eje vertical son las bandas de frecuencia, el horizontal el tiempo y el brillo la energía. Es una representación compacta, estable y, sobre todo, evaluable: el juez puede mirar el mel y decidir la familia.

El pipeline es:

```
nota real (.wav)
      │
      ▼
mel 128×128 ──► C-VAE / Flow Matching ──► mel generado
                                                │
                        ┌───────────────────────┴───────────────┐
                        ▼                                       ▼
                   juez AST                              Griffin-Lim
                        │                                       │
                        ▼                                       ▼
                familia predicha                            audio
```

Hay dos condiciones:

- **Familia**: brass, guitar, keyboard o string.
- **Altura**: pitch MIDI. La grilla de generación es 36, 48, 60, 72 y 84.


**¿Por qué un juez y no solo FID?** Las métricas de distribución dicen si el conjunto se parece al real, pero no si la familia pedida está ahí. El juez responde la pregunta del anteproyecto: *dado este mel generado, ¿se reconoce la familia que pedí?* Se entrena solo con notas reales y se congela durante el torneo.

---

## 2. El dataset

Nsynth tiene 305,979 notas de 1,006 instrumentos acústicos y electrónicos. Se filtraron los acústicos y el rango de pitch 36–84, con 4 familias: brass, guitar, keyboard y string.

El problema era que el dataset estaba desbalanceado, para equilibrar se tomó un subconjunto de **4,500 notas por familia** para el train bajandoa la clase minoritaria (keyboard). 

![desbalance](assets/image.png)

Después de filtrar instrumentos acústicos y el rango 36–84 quedan 40,981 notas, desbalanceadas —string 16,140 y keyboard 4,889—, así que se equilibró el train a **4,500 notas por familia**. Quedan **18,000** de train, **2,297** de validación y **771** de test.

Cada nota se lleva a **mel 128×128**, 4 segundos a 16 kHz, normalizado a [-1, 1]. Es el mismo formato para los dos generadores, el baseline y el juez.

![Distribución del dataset](assets/img/01_train_balanceado.png)

*Figura 1. Train balanceado a 4,500 notas por familia; validación (2,297) y test (771) no se balancearon. La separación es por instrumento.*

---

## 3. Escucha I — ¿cuánto se pierde al pasar por el mel?

Antes de entrenar cualquier modelo, hay que hacer la prueba de sanidad: tomar una nota real, calcular su mel 128×128, reconstruirla con Griffin-Lim y escucharla.

| Familia | Original | Mel 128×128 → Griffin-Lim |
|---|---|---|
| **Brass** | <audio controls preload="none" src="assets/audio/01_brass_original.wav"></audio><br><sub>[wav](assets/audio/01_brass_original.wav)</sub> | <audio controls preload="none" src="assets/audio/01_brass_mel_griffinlim.wav"></audio><br><sub>[wav](assets/audio/01_brass_mel_griffinlim.wav)</sub> |
| **Guitar** | <audio controls preload="none" src="assets/audio/01_guitar_original.wav"></audio><br><sub>[wav](assets/audio/01_guitar_original.wav)</sub> | <audio controls preload="none" src="assets/audio/01_guitar_mel_griffinlim.wav"></audio><br><sub>[wav](assets/audio/01_guitar_mel_griffinlim.wav)</sub> |
| **Keyboard** | <audio controls preload="none" src="assets/audio/01_keyboard_original.wav"></audio><br><sub>[wav](assets/audio/01_keyboard_original.wav)</sub> | <audio controls preload="none" src="assets/audio/01_keyboard_mel_griffinlim.wav"></audio><br><sub>[wav](assets/audio/01_keyboard_mel_griffinlim.wav)</sub> |
| **String** | <audio controls preload="none" src="assets/audio/01_string_original.wav"></audio><br><sub>[wav](assets/audio/01_string_original.wav)</sub> | <audio controls preload="none" src="assets/audio/01_string_mel_griffinlim.wav"></audio><br><sub>[wav](assets/audio/01_string_mel_griffinlim.wav)</sub> |



![Mel y reconstrucción](assets/img/01_mel_griffinlim.png)

*Figura 2. Mel 128×128 de un ejemplo por familia y comparación de la forma de onda original vs reconstruida. Los audios de la tabla son de valid, pitch 60; la figura usa un ejemplo distinto por familia (54, 48, 64 y 80) para mostrar variedad.*

---

## 4. El juez

El juez es un clasificador de familia **afinado solo con notas reales**. Se probaron tres candidatos:

| Modelo | Qué es | Accuracy test | F1 macro |
|---|---|---:|---:|
| **CNN-Simple** | CNN desde cero, 15 épocas máx.  | 0.590 | 0.565 |
| **AST-HeadOnly** | AST congelado + cabeza lineal | 0.926 | 0.900 |
| **AST-FullFT** | AST con las últimas 4 capas y la cabeza afinadas| **0.948** | **0.932** |

AST = Audio Spectrogram Transformer, un modelo de *Vision transformer* que se preentrenó en AudioSet  y luego se afinó con las notas reales de este proyecto. La CNN simple, entrenada desde cero, no logra superar 0.59 de accuracy.

El juez FullFT se entrena con tasas de aprendizaje diferenciadas (`lr=4e-5` para el backbone y `head_lr=1e-3` para la cabeza clasificadora), `label_smoothing=0.1`, `batch_size=32`, `warmup_epochs=1`, `epochs=8` y `patience=2` en **FP16**.

La CNN esta formada por **2 bloques** (2 bloques Conv2d + ReLU (MaxPool tras el primero)) con parametros `lr=1e-3`, `batch_size=64`, `epochs=15`, `patience=3`

![Comparativa de jueces](assets/img/02_comparativa_juez.png)

*Figura 3. Los tres jueces en test. La línea roja marca el criterio del anteproyecto (>50%).*

![Matrices de confusión del juez](assets/img/02_matrices_juez.png)

*Figura 4. Matrices de confusión en test. El FullFT confunde sobre todo guitar con keyboard.*

![confusion por familia](assets/image-1.png)

La familia más frágil es **keyboard**: cuando la nota es keyboard, el juez la encuentra casi siempre (recall 97%), pero confunde guitar con keyboard (23 casos), así que su precisión baja a 73%. Esa confusión va a aparecer en el torneo. En el subconjunto de 20 condiciones, keyboard tiene solo 6 muestras reales y precisión 0.60; es una estimación gruesa.

---

## 5. Los dos generadores

### 5.1 C-VAE

El C-VAE comprime el mel en dos latentes: uno **global** de 64 dimensiones (el timbre de la familia) y uno **local** de 2×16×16 (la envolvente y los detalles). El decoder recibe además familia y pitch. Se entrena con reconstrucción + KL, para que el prior sea muestreable.

- **14.25 M** de parámetros, batch 64, `lr=4e-4`, máximo 70 épocas.
- Early stopping en la época 34; mejor checkpoint en la 18 según el score de muestras.
- KL objetivo de 35 nats para z1 y 25 para z2; el mejor modelo quedó en 32.8 y 24.2. Quedaron 47 de 64 unidades activas en z1.
- Reconstrucción L1 **0.064**; en su propia medición, **98.8%** de las muestras cae a ±1 semitono del pitch pedido.
- Diversidad 0.225 ; FID-lite 0.12 (mejor que el baseline 0.28).

![Loss del VAE](assets/img/loss_vae.png)

![Reconstrucción del VAE](assets/img/03_reconstruccion_vae.png)

*Figura 5. Original, reconstruido y diferencia para un ejemplo por familia. La estructura armónica se conserva; los detalles finos se suavizan.*

![Muestras del VAE](assets/img/03_muestras_vae.png)

*Figura 6. Muestras generadas desde el prior para la grilla 4 familias × 5 pitches, con temperatura (0.85, 0.9).*

Lo que se ve: la reconstrucción conserva la estructura armónica; las muestras generadas son plausibles pero suaves. Esa suavidad es la que el juez penaliza.

### 5.2 Flow Matching

En vez de aprender un mapeo directo, el Flow Matching (CFM) aprende un **campo de velocidades** que transporta ruido hacia la nota; se muestrea integrando una ODE con pasos de Euler. La condición (familia, pitch) entra en cada paso.

- **7.20 M** de parámetros; U-Net de 24→192 canales, embedding de tiempo 256.
- Batch 64, `lr=2e-4`, 80 épocas. Mejor `val_loss` **0.135** en la época 79.
- **50 pasos de Euler**; 0.12 s por muestra (9.3 s para las 80).
- Pitch MAE **1.06 st**; 96.2% dentro de ±1 st.
- Diversidad **0.257** ; FID-lite **0.21**.

Es el opuesto al VAE: más nitidez y diversidad, peor fidelidad global y más errores de altura.

![Loss del Flow Matching](assets/img/loss_fm.png)

![Trayectoria de la ODE](assets/img/04_trayectoria_ode.png)

*Figura 7. La idea del Flow Matching en una imagen: en 50 pasos, el ruido se convierte en una nota con armónicos definidos.*

![Muestras del Flow Matching](assets/img/04_muestras_cfm.png)

*Figura 8. Muestras del CFM para la misma grilla 4×5.*

### 5.3 Tabla comparativa en test


| Métrica | **C-VAE** | **Flow Matching** |
|---|---|---|
| Parámetros | 14.25 M | **7.20 M** |
| Épocas | 34 (early stop) | 80 |
| Muestreo | 1 paso desde el prior | ODE, 50 pasos de Euler |
| FID-lite ↓ | **0.12** | 0.21 |
| Pitch MAE ↓ | **0.72 st** | 1.06 st |
| Diversidad ↑ | 0.225 | **0.257** |
| Fortaleza | reconstrucción fiel | nitidez armónica |
| Debilidad | muestras borrosas | altura y duración |

El VAE gana en fidelidad (estadísticas espectrales gruesas); el CFM gana en nitidez,diversidad y reconocibilidad. Esa tensión es la que va a resolver —o no— el juez.

---

## 6. El torneo

### 6.1 Protocolo

El torneo es la parte central. Todos los candidatos pasan por el mismo juez, las mismas **20 condiciones** (4 familias × 5 pitches) y las mismas **4 semillas**: **80 muestras por generador**. Se compara contra el baseline de media y contra la referencia real del mismo subconjunto.

- **Baseline de media**: para cada `(familia, pitch)` se calcula el mel promedio del train y se replica 4 veces. Tiene diversidad cero por construcción.
- **VAE**: 80 muestras del prior, temperatura (0.85, 0.9).
- **CFM**: 80 muestras, 50 pasos de Euler.
- **Referencia real**: 77 muestras de test en las mismas condiciones. Keyboard tiene solo 6; algunas celdas tienen 0.

El juez es el FullFT del notebook 02, congelado. Se entrenó **antes** de que existieran las muestras: no pudo memorizarlas.

### 6.2 La tabla

| Candidato | n | Accuracy | F1 macro | Confianza media |
|---|---:|---:|---:|---:|
| **Real (test, 20 condiciones)** | 77 | 0.922 | 0.895 | 0.898 |
| **Baseline de media** | 80 | 0.650 | 0.571 | 0.896 |
| **C-VAE** | 80 | 0.638 | 0.585 | 0.893 |
| **Flow Matching** | 80 | **1.000** | **1.000** | **0.921** |

El baseline saca **0.650**. No es un detalle: un promedio de mel conserva el espectro armónico medio de la familia y el juez lo reconoce. Eso pone el piso alto. El VAE saca **0.638** y no lo supera. El CFM saca **1.000**.

### 6.3 Qué dicen las matrices

![Matrices del torneo](assets/img/05_matrices_torneo.png)

*Figura 9. Matrices de confusión del juez sobre cada candidato (80 muestras).*

- **CFM**: diagonal perfecta, 20/20 en cada familia.
- **VAE**: confunde string con brass (13 de 20) y keyboard con guitar (10 de 20). Es el generador más borroso y el juez lo castiga.
- **Baseline**: acierta guitar 20/20, pero **nunca predice string**. Su mel promedio de string se parece más a brass/guitar. Eso explica su 0.650: fuerte en guitar, débil en string.
- **Real**: tiene la confusión propia del juez (guitar→keyboard); por eso su techo es 0.922 y no 1.0.

### 6.4 El 100% del CFM: cómo leerlo

El número está bien medido, pero no significa “mejor que una nota real”. El CFM saca **1.000** y la referencia real **0.922** en las mismas condiciones.El juez está premiando el **prototipo de familia**, no el realismo.

Hice tres pruebas para descartar artefactos:

1. **Calibración global.** Se alinean la media y el desvío de cada set generado con los de test. Si la accuracy sube mucho, el juez estaba mirando energía global. El CFM pasa de 1.000 a **0.9875**; el baseline sube de 0.650 a 0.750; el VAE queda igual. No es un artefacto de escala.
2. **Duración.** Se elige, de las 4 semillas, la muestra con duración más cercana a la mediana real (*best-of-4*). El CFM sigue en **1.000** y el VAE en **0.600**. El juez no está mirando la duración.
3. **Métricas sin juez.** El CFM tiene peor FID-lite (0.21 vs 0.12) y peor pitch MAE (1.06 vs 0.72) que el VAE. El 100% no es “más realista”.


**La lectura honesta:** *el CFM gana el juez; el VAE gana el realismo*. La interpretación más consistente es que el juez mide **prototipicidad condicional**: qué tan limpio es el patrón armónico de la familia pedida, no qué tan real suena la nota.

### 6.5 La variable que falta: duración

La duración **no está en la condición**. El modelo recibe familia y pitch, y muestrea libremente si la nota dura 3 segundos o 0.4. En el notebook 04, un string real de 0.34 s se generó como 3.03 s. En el torneo, elegir la mejor de 4 por duración baja el error de **0.20 s a 0.03 s**, pero no cambia la accuracy: el juez no mira la duración; el oyente sí.

| Modelo | 1 de 4 | Mejor de 4 por duración | Error de duración |
|---|---:|---:|---:|
| Flow Matching | 1.000 | 1.000 | 0.203 s → 0.031 s |
| C-VAE | 0.600 | 0.600 | 0.148 s → 0.031 s |

*Medición sobre 20 muestras, una por condición.*

Por eso el próximo paso de modelado es **condicionar la duración/envolvente**. Requiere reentrenar, no se arregla en inferencia.

### 6.6 Dónde falla cada uno

![Accuracy por condición y recall](assets/img/05_por_condicion.png)

*Figura 10. Accuracy por `(familia, pitch)` y recall por familia. El CFM queda todo en 1.00; el VAE se cae en string; el baseline se cae en string y en brass 60.*

El mapa de calor muestra lo mismo que las matrices, con más detalle: el VAE se cae en string (0% en 36, 72 y 84) y en keyboard 36 (0%); el baseline se cae en string y en brass 60; el CFM queda todo en 1.00.

---

## 7. Escucha II — la misma nota por los cuatro caminos

Para cerrar, la comparación más directa: por familia, se elige el pitch con más muestras reales en test (brass/guitar 60, keyboard 48, string 36) y se sintetizan cuatro versiones de esa nota con **el mismo Griffin-Lim**: la real, el baseline, el VAE y el CFM (la elegida por duración).

**Brass · pitch 60**

- **Real (test):** <audio controls preload="none" src="assets/audio/05_brass_p60_real.wav"></audio> <sub>[wav](assets/audio/05_brass_p60_real.wav)</sub>
- **Baseline de media:** <audio controls preload="none" src="assets/audio/05_brass_p60_baseline.wav"></audio> <sub>[wav](assets/audio/05_brass_p60_baseline.wav)</sub>
- **Flow Matching:** <audio controls preload="none" src="assets/audio/05_brass_p60_cfm.wav"></audio> <sub>[wav](assets/audio/05_brass_p60_cfm.wav)</sub>
- **C-VAE:** <audio controls preload="none" src="assets/audio/05_brass_p60_vae.wav"></audio> <sub>[wav](assets/audio/05_brass_p60_vae.wav)</sub>

**Guitar · pitch 60**

- **Real (test):** <audio controls preload="none" src="assets/audio/05_guitar_p60_real.wav"></audio> <sub>[wav](assets/audio/05_guitar_p60_real.wav)</sub>
- **Baseline de media:** <audio controls preload="none" src="assets/audio/05_guitar_p60_baseline.wav"></audio> <sub>[wav](assets/audio/05_guitar_p60_baseline.wav)</sub>
- **Flow Matching:** <audio controls preload="none" src="assets/audio/05_guitar_p60_cfm.wav"></audio> <sub>[wav](assets/audio/05_guitar_p60_cfm.wav)</sub>
- **C-VAE:** <audio controls preload="none" src="assets/audio/05_guitar_p60_vae.wav"></audio> <sub>[wav](assets/audio/05_guitar_p60_vae.wav)</sub>

**Keyboard · pitch 48**

- **Real (test):** <audio controls preload="none" src="assets/audio/05_keyboard_p48_real.wav"></audio> <sub>[wav](assets/audio/05_keyboard_p48_real.wav)</sub>
- **Baseline de media:** <audio controls preload="none" src="assets/audio/05_keyboard_p48_baseline.wav"></audio> <sub>[wav](assets/audio/05_keyboard_p48_baseline.wav)</sub>
- **Flow Matching:** <audio controls preload="none" src="assets/audio/05_keyboard_p48_cfm.wav"></audio> <sub>[wav](assets/audio/05_keyboard_p48_cfm.wav)</sub>
- **C-VAE:** <audio controls preload="none" src="assets/audio/05_keyboard_p48_vae.wav"></audio> <sub>[wav](assets/audio/05_keyboard_p48_vae.wav)</sub>

**String · pitch 36**

- **Real (test):** <audio controls preload="none" src="assets/audio/05_string_p36_real.wav"></audio> <sub>[wav](assets/audio/05_string_p36_real.wav)</sub>
- **Baseline de media:** <audio controls preload="none" src="assets/audio/05_string_p36_baseline.wav"></audio> <sub>[wav](assets/audio/05_string_p36_baseline.wav)</sub>
- **Flow Matching:** <audio controls preload="none" src="assets/audio/05_string_p36_cfm.wav"></audio> <sub>[wav](assets/audio/05_string_p36_cfm.wav)</sub>
- **C-VAE:** <audio controls preload="none" src="assets/audio/05_string_p36_vae.wav"></audio> <sub>[wav](assets/audio/05_string_p36_vae.wav)</sub>

Keyboard p48 tiene solo 2 muestras reales en test: su referencia es la más débil de las cuatro.

**Qué escuchar:**

- **Real**: ataque y decaimiento natural; la nota termina cuando tiene que terminar.
- **Baseline**: el espectro medio está, pero no hay ataque; suena a órgano y siempre igual.
- **VAE**: suave, borroso; a veces estira o acorta la nota.
- **CFM**: armónicos muy limpios; puede sostener de más o elegir otra duración.

![La misma nota por los cuatro caminos](assets/img/05_escucha_mels.png)

*Figura 11. La misma nota por los cuatro caminos, con el mismo vocoder. El baseline es una mancha sin ataque; el VAE suaviza; el CFM dibuja armónicos nítidos.*

La grilla de mels muestra lo mismo que el oído: el baseline es una mancha sin ataque; el VAE suaviza; el CFM dibuja armónicos nítidos. La muestra real tiene más textura y ruido; el CFM es casi un dibujo. Esa nitidez es la que el juez premia, y también la que delata que no es una nota real.

---

## 8. Conclusiones

1. **El pipeline funciona.** Datos → mel → generadores → juez → torneo, todo reproducible y con artefactos guardados.
2. **El juez es confiable.** 0.948 en test, 0.922 en las 20 condiciones del torneo; su error principal es guitar→keyboard.
3. **El CFM gana el torneo.** 1.000 vs 0.650 del baseline y 0.638 del VAE; cumple los dos criterios del anteproyecto (>50% y superar el baseline).
4. **Pero el 100% no es realismo.** El CFM tiene peor FID-lite y peor pitch que el VAE; el juez premia el prototipo de familia. La frase honesta es “CFM gana el juez; VAE gana el realismo”.

---

## 9. Anexo

### 9.1 Los notebooks

| Notebook | Qué hace | Resultado principal |
|---|---|---|
| **01** | EDA, filtrado, mel, control Griffin-Lim | 21,068 notas; reconstrucción fiel |
| **02** | Juez CNN / AST-HeadOnly / AST-FullFT | 0.948 en test |
| **03** | C-VAE jerárquico | 14.25 M; L1 0.064 |
| **04** | Flow Matching condicional | 7.20 M; val 0.135 |
| **05** | Torneo final + escucha | CFM 1.000; VAE 0.638; baseline 0.650 |

### 9.2 Figuras extra

![Curvas del juez](assets/img/02_curvas_juez.png)

*Curvas de aprendizaje de los tres jueces.*

![Latente del VAE](assets/img/03_latente_vae.png)

*PCA del latente z1 del VAE, coloreado por familia y por pitch.*

![Real vs Flow Matching](assets/img/04_real_vs_cfm.png)

*Real vs CFM para un ejemplo por familia en pitch 70. El caso de string (0.34 s real vs 3.03 s generado) es el más claro de la duración no condicionada.*

![Duraciones](assets/img/04_duraciones.png)

*Duración de la nota: real vs generado. La línea roja es el p10 real.*

![Pasos de Euler](assets/img/04_pasos_euler.png)

*Barrido de pasos de Euler: 25 pasos ya alcanza el mejor FID-lite (0.209); 50 se usaron por diversidad.*

![Errores del juez](assets/img/02_errores_juez.png)

*Errores de mayor confianza del juez: guitar predicado como keyboard.*

### 9.3 Si preguntan…

**¿El 100% del CFM es real?**  
Es la accuracy del juez, no una medida de realismo. El juez acierta la familia; el CFM produce espectros muy prototípicos. En FID-lite y pitch el VAE es mejor. Además, el CFM supera la referencia real (0.922), lo que indica saturación de la métrica. El control de calibración (0.988) descarta que sea solo energía global.

**¿Por qué el baseline saca 65%?**  
Porque el mel promedio de cada `(familia, pitch)` conserva el espectro armónico medio de la familia; el juez lo reconoce. Pero no tiene diversidad ni ataque, y nunca predice string. Es un piso alto, no un buen generador.

**¿Por qué el VAE no supera al baseline?**  
Sus muestras del prior son más borrosas; el juez confunde string con brass y keyboard con guitar. Reconstruye bien (L1 0.064), pero generar desde el prior es más difícil que promediar.

**¿Por qué Griffin-Lim y no un vocoder mejor?**  
Es el mismo vocoder para todos, incluida la muestra real; así la comparación es de contenido, no de calidad de vocoder. Es un techo conocido: suena metálico y pierde ataque. Un HiFi-GAN es trabajo futuro.

**¿Por qué 80 muestras?**  
4 familias × 5 pitches × 4 semillas. Es el tamaño que fija el protocolo y el que permite el presupuesto de cómputo; el intervalo de confianza es ±11 pp en el peor caso. Para diferencias grandes (1.00 vs 0.65) alcanza; para 2–3 puntos no.

**¿Por qué no generan audio directamente?**  
El mel es una representación compacta y el juez trabaja en mel; generar la onda directamente es mucho más caro y difícil de evaluar con el juez. El mel permite separar “contenido” de “vocoder”.

**¿La separación train/test es por nota o por instrumento?**  
Por instrumento: el mismo instrumento no aparece en train y test. Eso evita que el juez memorice timbres específicos.

### 9.4 Reproducir

Desde la raíz del proyecto:

```bash
pip install -r requirements.txt
```

Los notebooks se corren en orden **01 → 05**. NB01 se corrió en Colab y NB02–05 en Kaggle; los artefactos se pasan entre notebooks. Quedan en `juez_output/`, `vae_output/`, `cfm_output/` y `torneo_output_AST-FullFT/`.

Las figuras de este documento están en `docs/assets/img/` y los audios en `docs/assets/audio/`.
