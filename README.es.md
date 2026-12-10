# uwb-nlos-tinyml: informe breve

*[Read in English](README.md).*

Trabajo final de **Inteligencia Artificial Embebida** (CEIA, FIUBA). Es la
alternativa al concurso de compresión sobre CIFAR-100, acordada con la cátedra:
comprimir un clasificador LoS/NLoS de UWB para un microcontrolador. Forma parte
de la tesis de maestría del autor.

## 1. Problema y alcance

**El problema.** UWB mide distancias con precisión de centímetros solo cuando
hay línea de vista (LoS) entre las radios. Con un obstáculo (NLoS) la medición
sigue llegando, pero sesgada. El objetivo es clasificar cada trama como LoS o
NLoS a partir de su **respuesta al impulso del canal (CIR)**, con un modelo que
entre en el host del sistema.

**El host** es un NXP RW612: Cortex-M33 a 260 MHz, **sin extensión DSP**.
Corre LiteRT for Microcontrollers (TFLM) con kernels CMSIS-NN.

**Presupuesto:**
- modelo ≤ 64 kB;
- inferencia ≤ 10 ms.

Los dos valores son presupuestos elegidos por el autor para la tesis. No los
impone ningún requisito de producto ni ninguna hoja de datos.

**Alcance:**
- Entra: arquitectura, entrenamiento, comparación con baselines, compresión,
  selección del modelo, cuantización int8 y preparación del despliegue con
  TFLM, verificado en un Cortex-M33 emulado.
- Queda fuera: medir en una placa física.

## 2. Qué se hizo, en orden

1. **Datos.** Dataset público eWINE: 42.000 tramas, CC BY 4.0.
   - División estratificada 70/15/15 con semilla 42; el checksum se verifica.
   - Validación sirve solo para seleccionar modelos.
   - Test se usa una sola vez, para las filas finales.
2. **Contrato de entrada v0.** De cada CIR se toman 152 taps alrededor del
   primer camino: 10 antes y 142 después.
   - El primer camino lo encuentra un detector propio; no se usan metadatos
     del fabricante.
   - Los taps se dividen por 100 veces el desvío del ruido.
3. **Baselines:**
   - la regla fija de 8 dB sobre la relación energía total / energía del
     primer camino (B1);
   - una regresión logística sobre seis features del canal.
4. **Modelo de referencia, sin comprimir.**
   - Arquitectura: CNN + BiLSTM + atención.
   - Tamaño: 237.828 parámetros, 4,4 M MACs y 935 kB en float32.
   - Cumple el papel del "modelo grande" del enunciado.
5. **Búsqueda de arquitectura.**
   - 24 configuraciones de una familia de CNN compactas: ancho, profundidad,
     kernels, y convoluciones estándar o separables.
   - Antes de entrenar se descartan las que superan el límite de MACs de
     Bronce (216.666, ver sección 3); quedan 16.
   - Cada una se entrena y se cuantiza con PTQ int8.
6. **Compresión.** Sobre el mejor candidato de cada nivel se aplicaron:
   - **QAT** (entrenamiento con cuantización simulada);
   - **destilación** desde la referencia (temperatura 4, α 0,5): la referencia
     hace de *teacher* y el modelo compacto, el *student*, aprende a imitar
     sus salidas además de las etiquetas;
   - **poda estructurada L1** del modelo más ancho, con el criterio de Li et al.,
     [Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710)
     (ICLR 2017). En cada capa se quitan los filtros de menor norma L1, que es
     la suma de los valores absolutos de sus pesos. Con cada filtro se van su
     mapa de salida y los pesos de la capa siguiente que lo leían. El resto se
     reentrena una vez (*fine-tuning*). Hay dos diferencias con el paper:
     todas las capas conservan la misma fracción de filtros, y ninguna baja
     de 4 filtros, un piso elegido en este trabajo. El paper, en cambio, elige
     una fracción por capa con un análisis de sensibilidad: poda cada capa por
     separado y mide cuánto empeora el modelo. Se barrieron ocho tasas de
     conservación de filtros (del 70 % al 10 %), con 3 semillas cada una,
     para ver hasta dónde se puede comprimir.
7. **Selección final.** Se elige el mejor modelo de cada nivel en validación,
   se reentrena con 3 semillas y se evalúa en test.
8. **Despliegue.** El CI de GitHub Actions compila cada modelo con TFLM y
   CMSIS-NN para `cortex-m33+nodsp`. Lo ejecuta en QEMU y compara su salida
   int8 con la del intérprete LiteRT de la PC.

Todas las métricas salen del evaluador `nlos.evaluation.evaluate`, el
equivalente del `evaluar.py` de la cátedra para archivos `.tflite`:
- tamaño, parámetros, MACs y pico de activaciones;
- operadores soportados por TFLM, cuáles corren en CMSIS-NN y si el grafo es
  int8 completo;
- presupuesto de memoria del RW612;
- F1, balanced accuracy y AUC.

## 3. Niveles

Los niveles son propios, en el formato del enunciado. Para alcanzar un nivel,
un modelo tiene que cumplir todas las columnas de esa fila. Además, su grafo
tiene que correr en TFLM y ser int8 completo.

| Nivel | Archivo | Latencia | MACs (derivados) | Pico de activaciones | F1 (test) |
|---|---:|---:|---:|---:|---:|
| Bronce | ≤ 64 kB | ≤ 10 ms | ≤ 216.666 | ≤ 16 kB | ≥ 0,80 |
| Plata | ≤ 32 kB | ≤ 5 ms | ≤ 108.333 | ≤ 8 kB | ≥ 0,80 |
| Oro | ≤ 16 kB | ≤ 2,5 ms | ≤ 54.166 | ≤ 4 kB | ≥ 0,78 |

De dónde sale cada columna (detalle en
[docs/PROPOSAL.md](docs/PROPOSAL.md#levels-decision-and-rationale)):

- **64 kB y 10 ms:** presupuestos autoelegidos; Plata y Oro los reducen a la
  mitad cada vez.
- **MACs:** no se eligen, se derivan de la latencia: latencia × 260 MHz / 12
  ciclos por MAC. Un MAC es una multiplicación con acumulación, la operación
  básica de una capa convolucional. 12 ciclos por MAC es el extremo pesimista
  de una estimación de 7-12 para CMSIS-NN sin DSP, así que el nivel se sostiene
  sin medir en la placa.
- **Pico de activaciones:** presupuesto declarado, no un límite del RW612, que
  tiene 960 KiB de RAM.
- **F1 0,80:** el mínimo de la tesis; Oro admite 2 puntos menos, como la fila
  Oro del enunciado.

En la primera corrida los MACs eran 400k, 200k y 100k, mitades sin fundamento,
y Bronce no cumplía los 10 ms. Se cambiaron antes de la segunda corrida por el
presupuesto de latencia, no por los resultados de test.

Score = ½·tamaño/tamaño_ref + ½·MACs/MACs_ref. La referencia float32 vale 1;
menor es mejor.

## 4. Resultados

### Modelos finales (test, 3 semillas)

| Modelo | Técnica | Tamaño | MACs | Pico | F1 | AUC | Score | Niveles |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Regla B1 (8 dB) | umbral fijo | - | - | - | 0,683 | 0,746 | - | - |
| Regresión logística | 6 features | - | - | - | 0,731 | 0,822 | - | - |
| Referencia float32 | CNN + BiLSTM + atención | 935 kB | 4.406.208 | 38,0 kB | 0,847 | 0,924 | 1,000 | ninguno |
| Referencia PTQ int8 | cuantización post-entrenamiento | 251 kB | 4.406.208 | 9,5 kB | 0,844 | 0,921 | 0,635 | ninguno |
| **Bronce** | búsqueda + QAT | 12,5 kB | 164.768 | 2,4 kB | 0,821 ± 0,009 | 0,902 | 0,025 | Bronce |
| **Plata** | búsqueda + poda 60 % + PTQ | 9,6 kB | 73.017 | 1,4 kB | 0,827 ± 0,004 | 0,908 | 0,013 | Bronce, Plata |
| **Oro** | búsqueda + poda 50 % + PTQ | 8,3 kB | 51.008 | 1,2 kB | 0,825 ± 0,006 | 0,905 | 0,010 | Bronce, Plata, Oro |

Plata y Oro son modelos distintos. Plata es el modelo podado más cercano a su
propio límite de MACs (73.017 de 108.333). En test queda 0,2 puntos por
encima de Oro, muy dentro de la dispersión de tres semillas: los 22 k MACs
extra no compran una mejora medible.

El modelo de Oro ocupa 112 veces menos que la referencia y hace 86 veces menos
MACs. A cambio pierde 2,2 puntos de F1. Le gana a la regla de 8 dB por 14
puntos.

![F1 en validación contra el score de compresión](reports/pareto.png)

El gráfico muestra los 32 modelos entrenados y su frente de Pareto (los
modelos que ningún otro supera a la vez en F1 y en costo) (F1 en
validación contra score). El detalle por paso de compresión está en el
[README en inglés](README.md#compression-steps-validation-set-one-seed) y en
[reports/results/](reports/results/).

### Hasta dónde se puede comprimir (validación, 3 semillas)

Se podó el mismo modelo base (195.200 MACs) conservando una fracción de sus
filtros. Cada punto es el promedio de 3 semillas, con una desviación estándar.

| Filtros conservados | MACs | Tamaño | F1 (val), media ± desvío |
|---:|---:|---:|---:|
| 100 % | 195.200 | 16,4 kB | 0,8415 ± 0,0042 |
| 70 % | 94.160 | 10,9 kB | 0,8408 ± 0,0012 |
| 60 % | 73.017 | 9,6 kB | 0,8421 ± 0,0004 |
| 50 % | 51.008 | 8,3 kB | 0,8375 ± 0,0042 |
| 40 % | 32.845 | 7,2 kB | 0,8257 ± 0,0007 |
| 30 % | 20.960 | 6,4 kB | 0,8238 ± 0,0051 |
| 25 % | 13.856 | 5,7 kB | 0,8206 ± 0,0026 |
| 20 % | 9.880 | 5,3 kB | 0,8123 ± 0,0016 |
| 10 % | 6.600 | 5,0 kB | 0,7954 ± 0,0085 |

![F1 en validación contra MACs para cada tasa de conservación](reports/pruning_curve.png)

El F1 se mantiene entre 0,838 y 0,842 desde 195 k hasta 51 k MACs. La primera
caída clara (1,2 puntos) ocurre entre 51 k y 33 k MACs. Con 10 % de los
filtros, donde cada capa llega al piso de 4 filtros, el F1 es 0,795: queda
debajo del mínimo de 0,80. Los resultados salen de
[reports/results/pruning_sweep.json](reports/results/pruning_sweep.json).

### En el Cortex-M33 emulado (CI)

| Nivel | Arena medida | Coincidencia con la PC |
|---|---:|---|
| Bronce | 4.516 B | 64/64 decisiones, diferencia máxima 1 paso int8 |
| Plata | 3.588 B | 64/64 decisiones, diferencia máxima 0 pasos int8 |
| Oro | 3.124 B | 64/64 decisiones, diferencia máxima 0 pasos int8 |

Los tres grafos usan solo `CONV_2D` y `FULLY_CONNECTED`, que corren en
CMSIS-NN, y `RESHAPE`. La latencia estimada en el RW612 (no medida) es:
- Oro: 1,4-2,4 ms;
- Plata: 2,0-3,4 ms;
- Bronce: 4,4-7,6 ms.

## 5. Qué funcionó y qué no

- **La búsqueda de arquitectura hizo la mayor parte.** Una CNN de 3 capas
  conserva el 98 % del F1 de validación de la referencia con 1/27 de sus MACs.
- **La poda estructurada dio el mejor compromiso.** Quitar el 40 % o el 50 %
  de los filtros del modelo estándar más ancho y reentrenarlo dio los modelos
  de Plata y Oro. Tienen la misma arquitectura que un modelo de la búsqueda,
  pero partir de los pesos podados dio 0,9 puntos más en validación que
  entrenarlo desde cero. En test, Oro iguala a Bronce con menos de un tercio de
  sus MACs.
- **Se puede comprimir más, hasta un punto de quiebre.** El F1 de validación
  queda entre 0,838 y 0,842 al bajar de 195 k a 51 k MACs (3,8 veces menos). La
  primera pérdida clara es de 1,2 puntos entre 51 k y 33 k MACs. Con 14 k MACs
  el F1 es 0,821 y con 9,9 k es 0,812. Con 6,6 k MACs cae a 0,795, debajo del
  mínimo de 0,80. El archivo deja de achicarse cerca de 5 kB, así que por
  debajo de 10 k MACs los MACs bajan más rápido que el tamaño. Límites: solo
  validación, solo varía la cantidad de filtros y es una única familia de
  arquitecturas.
- **QAT mejoró en validación, pero no en test.** Sumó 0,4 puntos en validación
  al modelo compacto más grande, y por eso se eligió para Bronce. En test, con
  tres semillas, quedó al nivel de Plata y Oro con entre dos y tres veces sus
  MACs. El ruido de selección con una sola semilla es del mismo orden que las
  diferencias entre los modelos compactos.
- **La destilación no ayudó.** Todos los modelos destilados (el *student* de la
  destilación) quedaron entre 0,2 y 0,4 puntos por debajo del mismo modelo
  entrenado sin destilar.
- **PTQ es casi gratis acá.** Float e int8 difieren menos de 0,5 puntos en todos
  los modelos, incluida la referencia.
- **El pipeline encontró tres errores:**
  - El LSTM de LiteRT guarda estado entre inferencias. Sin reiniciarlo, la
    referencia predecía NLoS para todo.
  - La BiLSTM no se convertía con batch dinámico. La conversión pasó a usar
    batch fijo de 1, como en el microcontrolador.
  - La semilla se fijaba al empezar el entrenamiento, después de que el modelo
    ya había sorteado sus pesos iniciales. Plata y Oro, con la misma receta y
    las mismas semillas, daban F1 distinto. Ahora la semilla se fija antes de
    construir cada modelo.

## 6. Límites

- **Latencia:** no hay medición en placa. QEMU verifica que el grafo corre en
  el set de instrucciones del Cortex-M33 y que las salidas coinciden, pero no
  mide tiempo.
- **Datos:** solo eWINE, una campaña con un chip DW1000. La transferencia al
  SR250 y a otros entornos es parte de la tesis, no de este trabajo.
- **Semillas:** la selección usa una semilla; solo las filas finales usan tres.

## 7. Instalación de dependencias

### Entorno de Python (cualquier sistema)

1. Instalar [uv](https://docs.astral.sh/uv/):
   `curl -LsSf https://astral.sh/uv/install.sh | sh`. Si falta Python 3.12,
   uv lo instala.
2. Instalar los paquetes:

   ```bash
   uv sync                  # paquete, evaluador (intérprete LiteRT), pytest, ruff
   uv sync --group train    # suma TensorFlow 2.21, tf-keras y Model Optimization Toolkit
   ```

El grupo `train` solo hace falta para entrenar, cuantizar y convertir modelos.
El evaluador funciona sin él.

**GPU (opcional):** TensorFlow usa una GPU NVIDIA solo si están el driver y las
bibliotecas CUDA, por ejemplo con el extra `tensorflow[and-cuda]`. Sin ellas,
entrena en la CPU. El pipeline completo tardó unos 15 minutos en una PC de 16
núcleos.

### Compilador Arm y emulador (solo para compilar el firmware localmente)

En el CI se instalan solos. En Ubuntu, Debian o WSL:

```bash
sudo apt-get update
sudo apt-get install -y gcc-arm-none-eabi libnewlib-arm-none-eabi qemu-user \
  make git python3-pil python3-numpy
```

| Paquete | Para qué |
|---|---|
| `gcc-arm-none-eabi` | Compilador cruzado para Cortex-M |
| `libnewlib-arm-none-eabi` | Biblioteca C para Cortex-M, con semihosting |
| `qemu-user` | `qemu-arm`, que ejecuta el binario en un Cortex-M33 emulado |
| `make`, `git` | Build de TFLM y descarga de sus dependencias |
| `python3-pil`, `python3-numpy` | Los usa el build de TFLM para generar arrays de C |

En macOS o Windows:
- El Arm GNU Toolchain se descarga de
  [developer.arm.com](https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads).
- QEMU se descarga de [qemu.org](https://www.qemu.org/download/). El modo
  usuario (`qemu-arm`) solo existe en Linux, así que en esos sistemas conviene
  usar WSL o un contenedor.

LiteRT for Microcontrollers se descarga en el commit que fija el evaluador:

```bash
git clone https://github.com/tensorflow/tflite-micro.git tflm
git -C tflm checkout c30ea54c20a5ca2c0ac5d43280c61ceef78e7fb0
```

### Verificar la instalación

```bash
uv run python -c "import ai_edge_litert; print('LiteRT ok')"
uv run --group train python -c "import tensorflow as tf; print(tf.__version__)"
arm-none-eabi-gcc --version | head -n 1
qemu-arm --version | head -n 1
uv run pytest
```

## 8. Cómo reproducir

```bash
uv run python -m nlos.ingestion.download          # descarga y verifica eWINE
uv run python -m nlos.ingestion.split             # división 70/15/15 con semilla
uv run --group train python -m nlos.modeling.pipeline --stage all
uv run python -m nlos.evaluation.evaluate reports/models/gold.tflite
uv run python -m nlos.evaluation.pareto           # reports/pareto.png
uv run python -m nlos.evaluation.pruning_curve    # reports/pruning_curve.png
firmware/run_qemu.sh tflm firmware-out            # requiere el compilador Arm y QEMU
```

El entrenamiento usa semillas fijas. Aun así, TensorFlow en CPU no da
resultados bit a bit idénticos entre máquinas, así que pueden variar los
últimos decimales.

## Datos y licencia

- **Datos:** eWINE UWB LOS/NLOS Data Set (SensorLab, Instituto Jožef Stefan),
  CC BY 4.0. Se descarga, no se redistribuye. La única excepción son 64
  ventanas int8 de test por nivel, en `firmware/vectors/`; ver
  [NOTICE](NOTICE).
- **Código:** Apache License 2.0.
