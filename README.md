# Ciencia de datos para el pequeño comercio

**Previsión de ventas y rentabilidad con datos reales de un supermercado de proximidad**

Resultados de mi Trabajo Fin de Máster en Data Science y Big Data llamado 'Ciencia de datos para el pequeño comercio'.

He estudiado las ventas que ha tenido una tienda familiar desde enero de 2024 hasta agosto de 2026 gracias al programa de gestión de la empresa. Lo más relevante ha sido descubrir que el programa perdió los datos de dos días seguidos de ventas sin que el sistema diera ningún aviso. 

`Python` · `pandas` · `statsmodels` · `scikit-learn` · `R` · series temporales · regresión logística · análisis de supervivencia · *clustering*

## Preguntas para el negocio
El trabajo responde a tres preguntas relevantes:

1. **¿Cuánto se venderá en las próximas semanas?** Para ajustar los pedidos del stock.
2. **¿Qué artículos sostienen el margen?** Para saber qué artículos cuidar y en cuáles revisar los precios.
3. **¿Seguirá vendiéndose un artículo nuevo?** Para decidir qué artículos no reponer.

## Los datos

| Fuente | Qué información proporciona | Volumen |
|---|---|---|
| Cierres Z semanales | Informes PDF de cierre de caja del programa de gestión | 135 semanas, ene. 2024 → ago. 2026 |
| Diario de ventas por artículo | Informes CSV mensuales | 31 meses, 6.696 artículos, 91.731 filas |
| IPC del INE | Índice de alimentos de Almería, para deflactar | Público |
| Calendario de festivos | Reconstruido con la tienda: qué festivos abre y con qué horario | 2024-2026 |
| Arqueos de caja | Transcritos de las fotos que la caja imprime en cada turno | 4 cierres, 8 y 9 de julio de 2026 |

Los informes del programa no están pensados para analizarlos, así que escribí dos programas de lectura que convierten los PDF en tablas y validan cada informe contra su propio total. 

![Venta semanal, 135 semanas](reports/figuras/01-serie-semanal.png)

El mayor problema apareció cuando parecía que la tienda había estado cerrada dos días de julio de 2026. Al contrastarlo con las fotos del arqueo de caja, resultó que sí abrió: el programa había perdido 506 tickets de venta, 5.751,82 €, sin ninguna señal en sus informes, y eso que cada informe cuadraba con su propio total. Desde entonces, la carga de datos comprueba también la numeración de los tickets.

## Resultados

La tienda crece porque tiene más clientes. Comparando enero-julio de 2025 con enero-julio de 2026, la venta nominal crece un 3,56 %; descontando la subida de precios a impuestos constantes, el crecimiento real es de 1,80 puntos. Los tickets suben un 15,9 % y el ticket medio real baja un 4,9 %.

![Ventas nominales y reales, 2024-2026](reports/figuras/06-01-nominal-vs-real.png)

**1 · Previsión de la venta semanal.** Una regresión lineal con cinco términos de calendario —la constante, la tendencia, las horas de cierre en festivo, la Semana Santa y las dos semanas de aprovisionamiento antes de las
fiestas locales— gana a otros trece modelos, entre ellos ARIMA, Holt-Winters y alisado exponencial. 
Se validó con origen móvil en 76 particiones y su error mediano es del 4 % de la venta semanal, unos 642 €, a cuatro semanas vista (R² = 0,678). 

![Predicción de ventas vs. venta real](reports/figuras/06-04-prediccion-vs-real.png)

La siguiente gráfica es la previsión de septiembre de 2026, hecha con los datos hasta agosto. Cuando se conoció la venta real, 3 de las 4 semanas cayeron dentro del intervalo de predicción.

![Previsión de septiembre de 2026](reports/figuras/06-05-prevision-septiembre.png)

**2 · Estudio del margen.** El margen sobre la mercancía es del 28,38 %, calculado sobre la tarifa de coste, porque la columna de coste medio del programa no era fiable. Una agrupación jerárquica de Ward divide el surtido permanente en cuatro grupos según lo que aporta cada artículo al margen en euros y su margen en porcentaje, y se contrastó con *k*-means y mixturas gaussianas. 48 artículos, casi todos frescos, aportan el 38,4 % del margen.

![Clasificación de los artículos por rentabilidad](reports/figuras/06-06-grupos-rentabilidad.png)

**3 · Qué artículos nuevos se van a quedar.** Una regresión logística (AUC 0,705) sobre los 1.302 artículos estrenados, completada con Kaplan-Meier y un árbol de supervivencia, funciona como filtro: de los peor puntuados solo sigue en el lineal el 4,6 %.

![Supervivencia de los artículos nuevos en el lineal](reports/figuras/04-kaplan-meier-estrenos.png)

## Documentos

| Documento | Dirigido a | Contenido |
|---|---|---|
| [Resultados para la tienda](documentos/resultados_para_la_tienda.pdf) (5 págs.) | Gerentes | Hallazgos y utilidad del estudio |
| [Presentación](documentos/presentacion_defensa.pdf) (16 diapositivas) | Lectura rápida | Las cifras clave de los tres estudios y las recomendaciones |
| [Memoria completa](documentos/memoria_tfm.pdf) (62 págs.) | Perfil técnico | Metodología, validación, decisiones y anomalías de los datos |

## Aprendizaje

- Los datos reales no siempre son correctos: al programa le faltaban ventas y no dio ningún aviso. Solo lo vi al compararlo con las fotos de la caja.
- Con pocos datos, separar una sola vez entre entrenamiento y prueba puede engañar. Al validar con origen móvil vi que el modelo más sencillo era el que mejor funcionaba.
- Elegí modelos que se pudieran explicar, para contarle a la tienda en euros qué mueve sus ventas. Por eso también escribí un informe aparte, sin teoría.
- Hablar con las gerentes cambió más de un resultado: qué festivos abren, cuándo retiran un artículo o qué significa cada columna de coste del programa.

## Reproducibilidad

- Las cifras clave de la memoria se recalculan desde los datos limpios con [`src/comprobar_cifras.py`](src/comprobar_cifras.py), que falla si alguna deja de cuadrar.
- Todo lo que tiene una parte aleatoria usa una semilla fija.
- Las versiones de las librerías están en [`requirements.txt`](requirements.txt) (Python 3.12).

## Estructura

```
src/             Programas de lectura de informes, variables de calendario,
                 modelos, validación, supervivencia y agrupación
notebooks/       01 exploración · 02 surtido · 03 modelado de la serie semanal
                 04 supervivencia de artículos · 05 agrupación del catálogo
reports/figuras/ Figuras que generan los notebooks
datos_externos/  IPC, festivos, folletos de la cadena y arqueos de caja transcritos
documentos/      Resultados para la tienda, presentación y memoria completa, en PDF
```

## Qué no incluye este repositorio

El negocio está anonimizado: no aparecen el nombre de la empresa, la tienda ni el municipio. Los informes originales del programa de gestión no se publican, así que el código no se puede ejecutar de principio a fin; los notebooks se guardan con sus resultados para poder leerlos. Los documentos de trabajo internos tampoco se publican, pero el registro de decisiones y de anomalías de los datos está en los apéndices C y D de la [memoria](documentos/memoria_tfm.pdf). El informe para la tienda va sin su anexo, que era la lista completa de artículos de cada grupo.

## Licencia

El código se publica con [licencia MIT](LICENSE). Los documentos de `documentos/` son de mi autoría y se incluyen para consulta.

## Contacto

[LinkedIn](https://www.linkedin.com/in/marialourdesmartingarcia) · [GitHub](https://github.com/mlouu)
