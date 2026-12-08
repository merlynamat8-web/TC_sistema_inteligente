# Trabajo de Curso – Sistema Inteligente de Soporte a la Toma de Decisiones

**Autora:** Merlyn Amat Fleitas  
**Grupo:** 401  
**Facultad:** FTE  
**Repositorio:** https://github.com/merlynamat8-web/TC_sistema_inteligente

## Descripción

Sistema integrado por tres módulos:

- **Módulo 1 – Aprendizaje Automático:** pipeline `StandardScaler` + SVM RBF para clasificar tumores de mama.
- **Módulo 2 – Conocimiento e Incertidumbre:** sistema de inferencia difusa (`scikit-fuzzy`) que calcula un riesgo final y señala casos para revisión humana.
- **Módulo 3 – Búsqueda y Optimización:** Algoritmo Genético desde cero para selección de características.

## Archivos

- `algoritmo_genetico.py` – Módulo 3 (AG) + integración con Módulo 1 (SVM).
- `modulo2_difuso.py` – Módulo 2 (sistema difuso).
- `requirements.txt` – dependencias.
- `resultados_comparacion.csv` – tabla de resultados.
- `evolucion_ag.png` – gráfica de convergencia.
- `mejores_caracteristicas.txt` – variables seleccionadas por el AG.
- `resumen_ejecucion.txt` – resumen de la corrida.

## Instalación y ejecución

```bash
pip install -r requirements.txt
python algoritmo_genetico.py
python modulo2_difuso.py
pip install -r requirements.txt
python algoritmo_genetico.py
python modulo2_difuso.py
