# CODEFEST AD ASTRA 2026 — Etapa 1 — Entrega

## Contenido de esta carpeta

```
ENTREGA/
├── resultados.jsonl
├── generador.py
├── informe_tecnico.pdf
├── README.md
└── base_vectorial/
    └── encoder_multilingual_e5_base/
        ├── index.faiss
        └── metadata.jsonl
```

## Requisitos

- Python ≥ 3.9.5 (probado en 3.14.5)
- CPU (no requiere GPU)
- Sin claves de API ni servicios de pago

## Instalación de dependencias

```bash
pip install faiss-cpu sentence-transformers
```

No requiere nada más: el resto de librerías usadas (`argparse`, `json`, `re`,
`pathlib`, `collections.Counter`) son de la librería estándar de Python.

## Cómo ejecutar `generador.py`

Desde dentro de esta carpeta (`ENTREGA/`):

```bash
python generador.py
```

Por defecto:
- Lee las consultas de `consultas.jsonl` .
- Busca el índice en `./base_vectorial/encoder_multilingual_e5_base/`.
- Escribe la salida en `resultados.jsonl`.

Parámetros opcionales:

```bash
python generador.py --consultas otra_ruta.jsonl --base-vectorial ./base_vectorial --salida salida.jsonl
```

### Formato esperado de `consultas.jsonl`

Un objeto JSON por línea, con `query_id` y el texto de la consulta en
cualquiera de estas claves: `query`, `consulta`, `text` o `texto`:

```json
{"query_id": "q001", "query": "¿Texto de la consulta?"}
```

## Qué hace el script (resumen del módulo de recuperación)

1. Carga el índice FAISS (`index.faiss`, tipo `IndexFlatIP` sobre vectores
   normalizados — equivalente a similitud coseno) y el encoder
   `intfloat/multilingual-e5-base` (se descarga de HuggingFace la primera
   vez que se ejecuta; local, público, licencia MIT).
2. Para cada consulta, recupera los `K_CANDIDATOS = 300` chunks más
   similares.
3. **Fusión RRF (Reciprocal Rank Fusion)**: combina el ranking denso
   (FAISS) con un ranking léxico (coincidencia literal de términos
   distintivos de la consulta, con conteo capado a 2 por término para no
   favorecer documentos largos/genéricos). Esto opera solo sobre texto y
   rangos — no usa ningún modelo generativo, cumpliendo la sección 8.3 del
   reglamento.
4. **Diversidad de fragmentos**: limita a máximo 4 fragmentos por documento
   dentro del top-10, para que un solo documento no acapare todas las
   posiciones y así dejar espacio a contenido de otros documentos
   relevantes. Si el límite deja menos de 10, se completa sin el límite
   (garantiza siempre exactamente 10, como exige el esquema).
5. Construye `documents` (3 doc_id con mejor score, max pooling) y
   `fragments` (10 chunks, texto truncado a máximo 250 palabras respetando
   límites oracionales) según el esquema exacto requerido.

## Validación de esquema aplicada

Se verificó sobre la salida real generada:
- Exactamente 50 líneas, orden `q001`→`q050`, JSON válido por línea.
- Exactamente 3 objetos en `documents` y 10 en `fragments` por consulta.
- Ranks consecutivos desde 1 en ambos arrays.
- Ningún fragmento supera 250 palabras.

## Reproducibilidad

`generador.py` no usa rutas absolutas ni variables de entorno; corre igual
en cualquier máquina con Python ≥ 3.9.5 y las dos dependencias instaladas.
No se probó todavía en una máquina distinta a la de desarrollo — se
recomienda validarlo en un entorno limpio antes de la entrega oficial
(ver sección "Riesgos y mitigaciones" del Plan de Ejecución del equipo).


