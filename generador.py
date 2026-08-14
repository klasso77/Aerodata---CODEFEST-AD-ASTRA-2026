import argparse
import json
import re
from pathlib import Path
from collections import Counter

import faiss
from sentence_transformers import SentenceTransformer


MODEL_NAME = "intfloat/multilingual-e5-base"
ENCODER_DIR = "encoder_multilingual_e5_base"
K_CANDIDATOS = 300


def cargar_consultas(path):
    consultas = []

    with open(path, "r", encoding="utf-8") as f:
        for linea in f:
            if not linea.strip():
                continue

            obj = json.loads(linea)

            qid = obj.get("query_id")
            texto = (
                obj.get("query")
                or obj.get("consulta")
                or obj.get("text")
                or obj.get("texto")
            )

            if not qid or not texto:
                raise ValueError(
                    "Cada consulta debe contener query_id y el texto de la consulta."
                )

            consultas.append({
                "query_id": str(qid),
                "query": str(texto).strip()
            })

    return consultas


def construir_offsets(metadata_path):
    offsets = []

    with open(metadata_path, "rb") as f:
        while True:
            pos = f.tell()
            linea = f.readline()

            if not linea:
                break

            if linea.strip():
                offsets.append(pos)

    return offsets


def leer_metadata(f, offsets, idx):
    f.seek(offsets[idx])
    return json.loads(f.readline().decode("utf-8"))


STOPWORDS = {
    # espanol
    "que", "como", "cual", "cuales", "cuando", "donde", "de", "del", "la",
    "las", "el", "los", "en", "y", "o", "un", "una", "unos", "unas", "para",
    "con", "por", "es", "son", "se", "su", "sus", "este", "esta", "estos",
    "estas", "mas", "entre", "sobre", "desde", "hasta", "sin", "muy", "ha",
    "han", "hay", "fue", "ser", "estar", "tiene", "tienen", "puede",
    "pueden", "manera", "cuales", "estan", "esta",
    # ingles
    "the", "of", "in", "and", "or", "for", "with", "is", "are", "to", "how",
    "what", "which", "that", "this", "these", "those", "on", "at", "by",
    "from", "as", "it", "its", "be", "been", "have", "has",
    # portugues
    "como", "que", "de", "em", "e", "ou", "um", "uma", "para", "com", "por",
    "do", "da", "os", "as",
}


def extraer_terminos(texto):
    tokens = re.findall(r"[A-Za-zÀ-ÿ]{4,}", texto.lower())
    return [t for t in dict.fromkeys(tokens) if t not in STOPWORDS]


def fusionar_rrf(candidatos, query_text, k=60):
    """Reordena los candidatos combinando el ranking denso (FAISS) con un
    ranking lexico (coincidencia literal de terminos de la consulta),
    mediante Reciprocal Rank Fusion. Rescata pasajes con menciones
    literales especificas -nombres, siglas, minerales, lugares- que un
    embedding denso puede diluir cuando aparecen dentro de un chunk mas
    generico. No usa ningun modelo generativo: opera solo sobre texto y
    rangos, dentro de lo permitido por la seccion 8.7 del reglamento.
    """
    terminos = extraer_terminos(query_text)

    for rank_denso, candidato in enumerate(candidatos, 1):
        candidato["rank_denso"] = rank_denso

        if terminos:
            texto_low = candidato["meta"]["texto"].lower()
            # Se capa el conteo por termino (max. 2) para que un chunk no
            # gane el ranking lexico solo por repetir muchas veces una
            # palabra comun del dominio (p. ej. "Colombia", "inteligencia").
            # Lo que debe pesar es CUANTOS terminos distintos de la consulta
            # aparecen, no cuantas veces se repite uno solo.
            candidato["score_lexico"] = sum(
                min(texto_low.count(t), 2) for t in terminos
            )
        else:
            candidato["score_lexico"] = 0

    orden_lexico = sorted(
        candidatos,
        key=lambda c: c["score_lexico"],
        reverse=True
    )

    for rank_lexico, candidato in enumerate(orden_lexico, 1):
        candidato["rank_lexico"] = rank_lexico

    for candidato in candidatos:
        candidato["rrf"] = (
            1.0 / (k + candidato["rank_denso"])
            + 1.0 / (k + candidato["rank_lexico"])
        )
        # El score fusionado reemplaza al score denso puro para que la
        # agregacion a documento y la seleccion de fragmentos usen
        # ambas senales de forma consistente.
        candidato["score"] = candidato["rrf"]

    return sorted(candidatos, key=lambda c: c["rrf"], reverse=True)


def limitar_250_palabras(texto):
    texto = re.sub(r"\s+", " ", texto).strip()
    palabras = texto.split()

    if len(palabras) <= 250:
        return texto

    oraciones = re.split(r"(?<=[.!?])\s+", texto)

    seleccion = []
    total = 0

    for oracion in oraciones:
        n = len(oracion.split())

        if total + n > 250:
            break

        seleccion.append(oracion)
        total += n

    if seleccion:
        return " ".join(seleccion).strip()

    return " ".join(palabras[:250])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--consultas", default="consultas.jsonl")
    parser.add_argument("--base-vectorial", default="./base_vectorial")
    parser.add_argument("--salida", default="resultados.jsonl")

    args = parser.parse_args()

    base_dir = Path(args.base_vectorial) / ENCODER_DIR
    index_path = base_dir / "index.faiss"
    metadata_path = base_dir / "metadata.jsonl"

    if not index_path.exists():
        raise FileNotFoundError(f"No existe: {index_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"No existe: {metadata_path}")

    print("Cargando FAISS...")
    index = faiss.read_index(str(index_path))

    print("Indexando posiciones de metadata...")
    offsets = construir_offsets(metadata_path)

    if len(offsets) != index.ntotal:
        raise RuntimeError(
            f"FAISS tiene {index.ntotal} vectores pero metadata "
            f"tiene {len(offsets)} registros."
        )

    print("Cargando encoder...")

    modelo_local = Path("/content/multilingual-e5-base")

    if modelo_local.exists():
        model = SentenceTransformer(str(modelo_local))
    else:
        model = SentenceTransformer(MODEL_NAME)

    consultas = cargar_consultas(args.consultas)

    print(f"Consultas: {len(consultas)}")

    resultados = []

    with open(metadata_path, "rb") as meta_file:

        for num, consulta in enumerate(consultas, 1):

            query_id = consulta["query_id"]
            query_text = consulta["query"]

            query_embedding = model.encode(
                ["query: " + query_text],
                normalize_embeddings=True,
                convert_to_numpy=True
            ).astype("float32")

            scores, ids = index.search(
                query_embedding,
                min(K_CANDIDATOS, index.ntotal)
            )

            candidatos = []

            for score, idx in zip(scores[0], ids[0]):
                if idx < 0:
                    continue

                meta = leer_metadata(meta_file, offsets, int(idx))

                candidatos.append({
                    "score": float(score),
                    "meta": meta
                })

            candidatos = fusionar_rrf(candidatos, query_text)

            fragments = []
            vistos_chunks = set()
            fragmentos_por_doc = {}
            MAX_FRAG_POR_DOC = 4

            # Primera pasada: limita cuantos fragmentos puede aportar un
            # mismo documento, para no llenar el top-10 con contenido
            # repetitivo del mismo doc y dejar espacio a otros relevantes.
            for candidato in candidatos:
                m = candidato["meta"]

                chunk_id = m["chunk_id"]
                doc_id = m["doc_id"]

                if chunk_id in vistos_chunks:
                    continue

                if fragmentos_por_doc.get(doc_id, 0) >= MAX_FRAG_POR_DOC:
                    continue

                vistos_chunks.add(chunk_id)
                fragmentos_por_doc[doc_id] = fragmentos_por_doc.get(doc_id, 0) + 1

                fragments.append({
                    "rank": len(fragments) + 1,
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "text": limitar_250_palabras(m["texto"])
                })

                if len(fragments) == 10:
                    break

            # Segunda pasada: si el limite de diversidad dejo menos de 10
            # fragmentos, completa sin el limite. Garantiza exactamente 10
            # sin excepcion, como exige el esquema de resultados.jsonl.
            if len(fragments) < 10:
                for candidato in candidatos:
                    m = candidato["meta"]

                    chunk_id = m["chunk_id"]

                    if chunk_id in vistos_chunks:
                        continue

                    vistos_chunks.add(chunk_id)

                    fragments.append({
                        "rank": len(fragments) + 1,
                        "chunk_id": chunk_id,
                        "doc_id": m["doc_id"],
                        "text": limitar_250_palabras(m["texto"])
                    })

                    if len(fragments) == 10:
                        break

            if len(fragments) != 10:
                raise RuntimeError(
                    f"{query_id}: solo se recuperaron "
                    f"{len(fragments)} fragmentos."
                )

            doc_scores = {}

            for candidato in candidatos:
                doc_id = candidato["meta"]["doc_id"]
                score = candidato["score"]

                if doc_id not in doc_scores:
                    doc_scores[doc_id] = score
                else:
                    doc_scores[doc_id] = max(
                        doc_scores[doc_id],
                        score
                    )

            top_docs = sorted(
                doc_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )[:3]

            if len(top_docs) != 3:
                raise RuntimeError(
                    f"{query_id}: no fue posible obtener 3 documentos."
                )

            documents = [
                {
                    "rank": rank,
                    "doc_id": doc_id
                }
                for rank, (doc_id, _) in enumerate(top_docs, 1)
            ]

            resultados.append({
                "query_id": query_id,
                "documents": documents,
                "fragments": fragments
            })

            print(
                f"[{num:02d}/{len(consultas)}] "
                f"{query_id} OK"
            )

    salida = Path(args.salida)

    with open(salida, "w", encoding="utf-8") as f:
        for resultado in resultados:
            f.write(
                json.dumps(
                    resultado,
                    ensure_ascii=False
                ) + "\n"
            )

    print()
    print("resultados.jsonl creado")
    print("Ruta:", salida)
    print("Consultas procesadas:", len(resultados))


if __name__ == "__main__":
    main()
