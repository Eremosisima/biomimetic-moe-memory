# Publicación Defensiva: Arquitectura Biomimética de Gestión Jerárquica de Memoria y Carga Dinámica de Pesos Atomizados

**Arquitectura Biomimética de Gestión Jerárquica de Memoria y Carga Dinámica de Pesos Atomizados para Inferencia de Redes Neuronales en Hardware Restringido**

**Declaración de Dominio Público (CC0 1.0 Universal):** El autor dedica esta divulgación técnica al dominio público mundial con el propósito de establecer arte previo (prior art) verificable. Cualquier persona o entidad es libre de implementar, modificar, estudiar y distribuir los métodos, topologías y algoritmos aquí descritos sin restricción alguna.

---

## 1. Resumen Técnico

Se describe una arquitectura de inferencia y estructuración de redes neuronales inspirada en la organización funcional del sistema nervioso de *Drosophila melanogaster*, diseñada para ejecutar modelos de lenguaje y razonamiento de gran escala en sistemas con memoria de video (VRAM) limitada y buses de interconexión de ancho de banda restringido (como PCIe 3.0/4.0). La invención combina tres mecanismos acoplados:

1. **Partición anatómica de pesos** en un Sistema Nervioso Periférico residente en VRAM y un Complejo Central almacenado en memoria principal (RAM/NVMe).
2. **Atomización estadística adaptativa**, que fragmenta los bloques neuronales de baja frecuencia de activación en micro-unidades (micro-chunks) de granularidad fina.
3. **Enrutamiento predictivo con inhibición lateral**, que precarga asíncronamente micro-unidades relevantes mientras el sistema periférico emite respuestas reflejas de baja latencia, cancelando transferencias innecesarias cuando la consulta se resuelve localmente.

Un simulador de eventos discretos en Python (CPU, sin GPU) valida la arquitectura con un trabajo de 30 000 tokens pareado: frente a un baseline de expertos monolíticos con LRU, la propuesta eleva la tasa de acierto de caché del **87,9 % al 96,3 %** y reduce el *stall* de transferencia de **1,180 a 0,068 ms/token** (17,4×), con ganancias de throughput de **1,18× a 2,05×** extremo a extremo. El enrutador inspirado en el Cuerpo Fungiforme (realizable, sin acceso al estado latente) alcanza el **96,0 %**, es decir, cerca del 100 % del valor del predictible por el prefetch, y el **70 % del techo de Bayes** alcanzable dado lo observable.

## 2. Problema Técnico a Resolver

En la inferencia de modelos basados en Mixture-of-Experts (MoE) o redes dispersas de gran tamaño sobre hardware de consumo, la transferencia dinámica de bloques de pesos desde la RAM hacia la VRAM a través del bus PCIe introduce una penalización severa de latencia (*memory wall*). Cuando un experto de tamaño uniforme (típicamente de decenas o cientos de megabytes) no se encuentra en la caché de VRAM (*cache miss*), el procesamiento secuencial token por token se detiene por completo hasta finalizar la transferencia, provocando degradación por hiperpaginación (*thrashing*) y subutilización de los núcleos de cómputo.

## 3. Descripción de la Arquitectura Biomimética

### 3.1 Mapeo Topológico (Sistema Periférico vs. Complejo Central)

Inspirado en la segregación funcional entre el Cordón Nervioso Ventral (VNC), los lóbulos aferentes, el Cuerpo Fungiforme (*Mushroom Body*) y el Complejo Central de *Drosophila melanogaster*, los parámetros de la red neuronal \(W\) se dividen en cuatro estratos físicos:

- **Estrato Aferente (Codificadores de Entrada):** Capas de incrustación (*embeddings*) y proyección inicial encargadas de filtrar ruido y extraer representaciones base. Residen de forma permanente en VRAM (`aferent_gb`, 1 GB en la configuración de referencia).
- **Sistema Nervioso Periférico / VNC (Núcleo Caliente Residente):** Sub-red compacta formada por las neuronas y cabezales de atención con mayor frecuencia estadística de activación global (sintaxis base, conectores lógicos, estructuras frecuentes y generación especulativa de primeros tokens). Reside de forma fija y contigua en VRAM (`hot_gb`, 4 GB → 62 expertos de 64 MB en la configuración de referencia).
- **Cuerpo Fungiforme (Enrutador Disperso y Memoria Asociativa):** Módulo de enrutamiento de alta dispersión (activación inferior al 5-10 % simultáneo) encargado de evaluar la novedad semántica de la entrada, detectar el dominio del problema y emitir señales de precarga (*prefetching*) hacia la memoria del sistema. Su implementación realizable se describe en la sección 6.
- **Complejo Central (Almacén Frío Atomizado):** Conjunto de neuronas especializadas y conocimiento de baja frecuencia estadística, alojado en RAM del sistema (o almacenamiento NVMe) y transferidas bajo demanda hacia un *buffer* circular en VRAM (`cache_gb`, 4 GB).

El presupuesto de VRAM satisface `aferent + hot + cache + compute_reserve ≤ vram` (1 + 4 + 4 + 4 ≤ 16 GB); el buffer frío absorbe cualquier exceso solicitado y el valor efectivo se reporta en los resultados.

## 4. Atomización Estadística y Granularidad Adaptativa

A diferencia de los esquemas MoE convencionales donde cada experto posee dimensiones idénticas, esta arquitectura reestructura los pesos mediante un proceso de perfilado post-entrenamiento en cuatro pasos:

1. **Perfilado de Co-activación:** Se ejecuta un conjunto de calibración representativo \(D_{cal}\) sobre la red base, registrando la frecuencia marginal de activación \(f(i)\) de cada unidad neuronal \(i\) y la matriz de co-activación conjunta \(C_{ij} = P(a_i > \tau \land a_j > \tau)\).
2. **Clasificación por Umbrales Estadísticos:**
   - Las unidades con \(f(i) \ge \theta_{hot}\) se agrupan como bloques monolíticos densos y se asignan permanentemente al Sistema Nervioso Periférico (VRAM).
   - Las unidades con \(\theta_{cold} \le f(i) < \theta_{hot}\) se agrupan mediante agrupamiento espectral sobre \(C_{ij}\) en Chunks Intermedios de afinidad temática.
   - Las unidades de cola larga con \(f(i) < \theta_{cold}\) se fragmentan en Micro-chunks Atómicos de ancho reducido (\(d_{atom} \ll d_{expert}\), por ejemplo, bloques de 16 a 64 neuronas).
3. **Cuantización Asimétrica por Temperatura:** Los bloques residentes en VRAM operan en precisión media o cuantización de 4 a 8 bits, mientras que los micro-chunks atómicos en RAM se almacenan comprimidos a baja precisión (1,58 a 3 bits) para minimizar el volumen de bytes transmitidos por el bus PCIe y se descomprimen al vuelo en los registros de cómputo de la GPU.

La sección 7 muestra que la granularidad fina uniforme (4 unidades = 4 MB por transferencia) es óptima en el rango medido: granularidades gruesas degradan el acierto y las muy finas (1 unidad) siguen bajando la latencia pero pierden acierto por mayor overhead de direcciónamiento.

## 5. Flujo de Ejecución, Precarga Predictiva e Inhibición Lateral

Durante la inferencia de una secuencia de entrada \(x_1, \dots, x_t\), el motor de ejecución opera de manera asíncrona en dos hilos coordinados:

1. **Respuesta Refleja y Clasificación Temprana:** El Estrato Aferente y el Sistema Nervioso Periférico procesan los tokens iniciales de forma inmediata en VRAM, generando los primeros tokens estructurales o borradores especulativos sin esperar transferencias por PCIe.
2. **Predicción Multi-paso (Lookahead Prefetching):** Simultáneamente, el módulo del Cuerpo Fungiforme calcula un vector de probabilidad de demanda futura \(\hat{p}_{t+k}\) sobre los micro-chunks del Complejo Central utilizando las representaciones ocultas de capas tempranas \(h^{(l)}\):
   \[\hat{p}_{t+k} = \sigma\left(W_{pred} \cdot h^{(l)} + b_{pred}\right)\]
   Un gestor de acceso directo a memoria (DMA) inicia la transferencia asíncrona desde RAM hacia el buffer circular de VRAM de aquellos micro-chunks cuya probabilidad supere el umbral \(\gamma_{fetch}\) y que no se encuentren en caché.
   **Presupuesto de transferencia:** la emisión se limita además a
   \[B_{prefetch} = \min\left(B_{ventana},\; \lambda \cdot k_{lookahead} \cdot \mathbb{E}[\text{chunks fríos/token}] \cdot d_{atom}\right)\]
   donde \(B_{ventana} = k_{lookahead} \cdot t_{compute} \cdot 0{,}8 \cdot BW_{PCIe}\) es lo transmissible dentro de la ventana de *lookahead* y \(\lambda\) es un margen sobre la demanda esperada (aprendida en línea, estrictamente causal). Este límite es esencial: sin él, un predictor de distribución plana inunda el bus (hasta 89 MB/token frente a 2 MB/token de demanda medida), el veto cancela y reabre el ciclo, y el *thrashing* destruye el acierto.
3. **Circuito de Veto / Inhibición Lateral:** Inspirado en las neuronas inhibitorias GABAérgicas, el sistema evalúa la entropía de salida \(H(y_t \mid \text{VNC})\) del Sistema Nervioso Periférico. Si se cumple que
   \[H(y_t \mid \text{VCD}) < \epsilon_{conf}\]
   el sistema determina que la respuesta refleja es matemáticamente suficiente, emite una señal de veto que aborta las transferencias PCIe pendientes en cola y evita el cómputo del Complejo Central para ese paso. **Rol medido:** el veto es una red de seguridad de ancho de banda: con presupuesto acotado por demanda su efecto es 0 MB (la cola nunca alcanza profundidad), mientras que con presupuesto agresivo aborta decenas de GB de prefetch innecesario (sección 7.9).
4. **Política de Reemplazo de Buffer (LFRU Ponderado):** Cuando el buffer de VRAM alcanza su capacidad máxima \(B_{max}\), los micro-chunks expulsados se seleccionan minimizando la puntuación de utilidad (muestreo de \(k\) candidatos):
   \[U(m) = \alpha \cdot \text{Frecuencia}(m) + \beta \cdot \text{Recencia}(m) - \delta \cdot \text{CostoTransferencia}(m)\]
   La recencia se mide desde el último **uso**, no desde la llegada: un chunk precargado sin usar nace «viejo» (\(\text{last} \leftarrow now - 1{,}5\) s) y es expulsado antes que cualquier chunk realmente utilizado. Sin esta convención, los prefetcheos «frescos» victimizan a chunks usados y el *thrashing* se dispara (medido: 2 255 vs 15 expulsiones a 200 ms en el peor caso).

## 6. Router Realizable del Cuerpo Fungiforme (Modelo Híbrido)

El predictible de la sección 5 usa la probabilidad marginal sobre el tema latente — información no observable en un sistema real — y por eso se reporta solo como **cota superior (oracle)**. El control plane realizable implementa la biología de la MB en cinco componentes (`sim/fly_router.py`):

1. **Kenyon Cells (KC):** proyección aleatoria fija \(h = W x_t\) de la activación *observable* de expertos del token actual (multi-hot sobre 256 expertos), esparcida al top-\(k\) por inhibición lateral: \(k = \lfloor N_{KC} \cdot s \rfloor\) con \(N_{KC} = 2048\) y \(s = 7\,\%\) (< 5-10 % simultáneo).
2. **Banco de memoria de familiaridad:** los últimos 64 códigos KC se conservan; la **novedad** es \(1 - \max Jaccard(c_t, banco)\). La novedad modula el umbral: \(\gamma_{eff} = \gamma_{fetch}(1 - \eta \cdot novelty)\) — entrada novedosa → precarga más amplia, familiar → más selectiva.
3. **MBON *winner-take-all*:** lectura aleatoria fija \(M^\top \cdot sgn\) sobre las KCs activas → estimación de **dominio** (cuantización del manifold de entrada, 2048 dominios).
4. **Conteos condicionales jerárquicos en línea** (sin acceso al futuro ni al tema latente):
   \[p(chunk \mid dominio) = p(experto \mid dominio) \cdot p(chunk \mid experto)\]
   La tabla de expertos (256 columnas) aprende rápido de pocas muestras; el reparto intra-experto se acumula globalmente (el perfil de atomización es independiente del dominio, cf. perfilado \(D_{cal}\) de la sección 4). Solo se pliegan demandas frías observadas del token actual — la persistencia de temas hace de ese pliegue una evidencia válida para el siguiente token.
5. **Lectura asociativa (kernel) alternativa:** banco (código KC → expertos fríos siguientes) tipo Nadaraya-Watson, evaluada y descartada empíricamente: empeora la calidad de ranking frente a los conteos (0,039 vs 0,071 recall@30).

### 6.1 Calidad de ranking (sonda estrictamente causal)

Recall@k de los chunks fríos demandados en el token siguiente, con score calculado en \(t\) (5 000 tokens):

| Predictor | p@10 | p@30 | p@100 |
|---|---|---|---|
| oracle (tema latente, no implementable) | 0,065 | 0,130 | 0,275 |
| **techo de Bayes** dado lo observable (par de expertos) | 0,041 | 0,103 | 0,237 |
| fly (MBON + conteos, realizable) | 0,023 | 0,071 | 0,191 |

El router realizable alcanza ≈ **70 % del techo de Bayes** (lo óptimo alcanzable con la información observable) y ≈ 55 % del oracle. El techo se calcula como \(p(s \mid e_1, e_2) \propto P(e_1 \mid s)P(e_2 \mid s)\) propagado \(k\) pasos y mezclado con \(p(chunk \mid s)\).

## 7. Validación Experimental (Simulador de Eventos Discretos)

### 7.1 Configuración

- **Hardware modelado:** PCIe 3.0 x16 (12,5 GB/s efectivos, copia FIFO con preempción de demanda sobre prefetch), VRAM 16 GB (Arc B50), reserva de cómputo 4 GB, RAM host como almacén frío.
- **Modelo:** 256 expertos × 64 unidades × 1 MB; top-2 expertos/token, 4 unidades activas por experto; enrutamiento Zipf(\(\alpha=1,1\)) y unidades Zipf(1,3); cadena de temas Markov persistente (\(p=0,70\)); muestreo Gumbel-top-k. Trabajo idéntico para todas las políticas (corridas pareadas, 30 000 tokens, semilla 7).
- **Baseline:** expertos monolíticos de 64 MB + LRU exacto, sin prefetch, sin veto.
- **Propuesta:** chunks de 4 unidades + LFRU ponderado (\(\alpha=\beta=\delta=1\), \(k=64\)) + prefetch con \(\gamma_{fetch}=0{,}05\), lookahead 4 + veto \(\epsilon_{conf}=0{,}25\).

### 7.2 Resultado principal (cache 4 GB, PCIe 3.0 x16)

| Política | Acierto residencial | Stall ms/token | tok/s est. | MB demanda/token |
|---|---|---|---|---|
| baseline | 0,879 | 1,180 | 239 | 15,52 |
| propuesta (oracle) | **0,963** | **0,068** | **326** | 1,16 |
| propuesta (fly) | 0,960 | 0,070 | 326 | 1,22 |

Ganancia: **+8,4 puntos de acierto, 17,4× menos stall, 1,36× throughput** con el mismo hardware; el volumen de demanda PCIe cae de 15,52 a 1,16 MB/token (13,4× menos bytes demandados).

### 7.3 Barrido de atomización (E1, cache 4 GB)

| Unidades/chunk | 64 (baseline-like) | 32 | 16 | 8 | **4** | 2 | 1 |
|---|---|---|---|---|---|---|---|
| Acierto | 0,889 | 0,921 | 0,952 | 0,962 | **0,963** | 0,960 | 0,955 |
| Stall ms/tok | 1,093 | 0,583 | 0,282 | 0,135 | 0,068 | 0,036 | **0,019** |

El acierto se satura en 4-8 unidades; la latencia sigue mejorando hasta 1 unidad a costa de −0,8 pp de acierto. **Óptimo práctico: 4 unidades (4 MB).**

### 7.4 Barrido de tamaño de caché (E2)

| Caché VRAM | 1 GB | 2 GB | 4 GB | 7 GB (solicitado 8) |
|---|---|---|---|---|
| baseline | 0,824 | 0,843 | 0,879 | 0,927 |
| propuesta | 0,875 | 0,928 | 0,963 | 0,980 |
| **ganancia** | +5,1 pp | **+8,5 pp** | +8,4 pp | +5,3 pp |

La propuesta domina en todo el rango; la ganancia es mayor justo donde el baseline sufre (caché pequeña). A 1 GB la propuesta iguala al baseline de 4 GB (0,875 vs 0,879): **cuarta parte de VRAM para el mismo rendimiento.**

### 7.5 Ablaciones (E3)

| Configuración (cache 1 / 4 GB) | atom+LFRU | +prefetch | +veto |
|---|---|---|---|
| Acierto 1 GB | 0,873 | 0,875 | 0,875 |
| Acierto 4 GB | 0,959 | 0,963 | 0,963 |

La **atomización + LFRU aporta ~8 pp**; el prefetch con oracle añade +0,4 pp; el veto no cuesta acierto (su papel es de ancho de banda, §7.9).

### 7.6 Robustez

- **\(\gamma_{fetch}\) (E4):** acierto 0,960-0,964 para \(\gamma \in [0{,}01, 0{,}5]\) — insensible al umbral.
- **Ruido del predictor \(\sigma\) (E8):** 0,874-0,877 para \(\sigma \in [0, 4]\) — robusto.
- **Sesgo Zipf (E6):** con distribución plana (\(\alpha=0{,}9\)), el baseline cae a 0,808 y la propuesta mantiene 0,941 → **+13,3 pp**; con \(\alpha=1{,}3\), 0,930 vs 0,978 (+4,8 pp). La ventaja crece donde el baseline es más débil.
- **Lookahead (E5):** plano en 1-8 tokens; 16 empeora (0,150 ms/token, más *thrashing*).
- **Granularidad por capas (E9):** los chunks uniformes finos vencen al esquema estratificado (0,875 vs 0,847-0,850 a 1 GB); el penalizador \(\delta\) no afecta al esquema uniforme (costo constante por chunk) — comportamiento consistente con la fórmula.

### 7.7 Sensibilidad al bus y al cómputo

| PCIe (GB/s) | 7,875 (x8) | 12,5 (x16) | 25 (x16 4.0) |
|---|---|---|---|
| baseline stall | 1,884 | 1,180 | 0,586 |
| propuesta stall | 0,108 | 0,068 | 0,034 |

La propuesta mantiene **10-17× menos stall en todo el rango de ancho de banda**. En throughput extremo a extremo (E11), la ganancia va de **2,05×** con \(t_{compute}=1\) ms a **1,18×** con \(t_{compute}=6\) ms: el beneficio es mayor cuanto más corto es el cómputo residente (el baseline se ahoga en transferencias).

### 7.8 Router: oracle vs. fly (E12, 30 000 tokens)

| Router | Acierto (4 GB) | Stall ms/tok | Prefetch útil | thrash | novedad media |
|---|---|---|---|---|---|
| sin prefetch (ambos) | 0,959 | 0,071 | — | 108 | — |
| oracle | 0,963 | 0,068 | 15,9 % | 3 887 | — |
| **fly (realizable)** | **0,960** | 0,070 | 2,1 % | 20 812 | 0,719 |

El router realizable captura **+0,1 pp de los +0,4 pp** del prefetch con solo el 13 % de la eficiencia de prefetch del oracle; su coste de cómputo es ~2 ms/token (proyecciones KC + MBON + banco de familiaridad) frente a ~0,3 ms del oracle. Con caché ajustada a 1 GB: fly 0,872 vs oracle 0,875.

### 7.9 Rol del veto GABAérgico (E13)

Con el presupuesto acotado por demanda (§5.2), la cola de prefetch nunca alcanza profundidad y el veto no tiene nada que abortar: **0 MB salvados en toda la matriz E0–E12b** (red de seguridad en reposo). Para demostrar su rol se elimina el tope de demanda (`margin = 100`, solo resta la ventana de ancho de banda) y se compara ± veto:

| Router | veto | hit | stall ms/tok | prefetch MB/tok | veto MB abortado | thrash |
|---|---|---|---|---|---|---|
| oracle | sí | 0,9629 | 0,0676 | 0,64 | 1 708 | 3 813 |
| oracle | no | 0,9628 | 0,0678 | 0,59 | 0 | 3 929 |
| fly | sí | 0,9579 | **0,1052** | 55,7 (emitidas) | **700 188** | 127 111 |
| fly | no | 0,9581 | **0,1209** | 36,5 | 0 | 142 780 |

Lectura:

- **El veto es una red de seguridad de ancho de banda, no un optimizador de acierto.** Con presupuesto acotado su efecto es exactamente 0; con presupuesto agresivo aborta decenas–cientos de GB de transferencia innecesaria.
- **El oracle no lo necesita** (su ranking ya es selectivo: 0,6 MB/token emitidos), pero **el fly sí**: su distribución plana inundaría el bus (55,7 MB/token emitidas vs 1,2 de demanda), y el veto recorta el *stall* de 0,1209 a 0,1052 ms/token (−13 %) y el *thrash* de 142 780 a 127 111 expulsiones (−11 %) sin coste de acierto.
- El presupuesto por demanda y el veto son complementarios: el primero evita la inundación *a priori* (emisión 0,59–3,8 MB/token), el segundo la cancela *a posteriori* cuando el predictor degrada (novedad alta, tema cambiante).

**Barrido fino del margen de prefetch (E12b, fly, cache 4 GB):**

| margin | hit | stall | prefetch MB/tok | thrash |
|---|---|---|---|---|
| **0,15–0,25** | **0,9596** | 0,0701 | 3,84 | 11 474 |
| 0,5 (default E12) | 0,9596 | 0,0701 | 6,68 | 20 812 |
| 1,0 | 0,9586 | 0,0708 | 14,76 | 51 527 |
| 2,0 | 0,9580 | 0,0785 | 29,28 | 112 290 (veto activo: 11 132 MB) |

El fly no gana nada emitiendo más: el óptimo está en `margin ≈ 0,15–0,25` (solo el top del ranking), donde iguala al oracle dentro de 0,3 pp con la mitad de *thrashing* que el default.

### 7.10 Reproducibilidad

Todo el código es Python + NumPy, corre en CPU en minutos, y cada fila de `results/experiments.csv` es reproducible con:

```bash
python sim/simulate.py --tokens 30000 --router fly
python sim/run_experiments.py        # matriz E0-E12
python sim/probe_rank.py bayes       # techo de Bayes observable
```

## 8. Implementación de Referencia y Reproducibilidad

El sistema puede implementarse sobre motores de tensores heterogéneos (como PyTorch con soporte XPU/CUDA o motores C++ basados en GGML) mediante:

- Una tabla de direccionamiento disperso (*Sparse Page Table*) que mapea identificadores de micro-chunks hacia direcciones de memoria en RAM o desplazamientos en el buffer de VRAM.
- Colas de ejecución separadas (*Compute Stream* y *Memory Copy Stream*) que solapan la lectura de pesos por PCIe con las operaciones matriciales del Sistema Nervioso Periférico.
- El router MB de la sección 6 como proceso ligero en el hilo de control: proyecciones sparse (las KCs se evalúan solo sobre las filas activas), lectura MBON transpuesta (gather de filas contiguas) y banco de familiaridad en `set` de índices.

## 9. Arte Previo y Licencia

Esta divulgación se publica bajo **CC0 1.0 Universal** (dominio público) con marca de tiempo inmutable vía Zenodo DOI y repositorio GitHub con licencia, siguiendo la estrategia de publicación defensiva previa del proyecto Open Photonic GPU (Zenodo `10.5281/zenodo.24323250`, TD Commons serie `dpubs_series`, Wikiversidad).

**Cómo citar:** Contreras Ruiz Velasco, F. J. (2026). *Arquitectura Biomimética de Gestión Jerárquica de Memoria y Carga Dinámica de Pesos Atomizados para Inferencia de Redes Neuronales en Hardware Restringido*. Publicación defensiva, CC0 1.0.
