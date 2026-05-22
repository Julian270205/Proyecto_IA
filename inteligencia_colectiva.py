'''
INTELIGENCIA_COLECTIVA.PY — Motor RAG
Carga documentos (.txt / .pdf), los indexa en ChromaDB con
embeddings locales (sin costo) y responde consultas usando
la misma cadena de proveedores LLM definida en simulador.py
'''


import os
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from simulador import (
    # Funciones de generación
    intentar_gemini,
    intentar_openai_compatible,
    GROQ_MODELOS,
    DEEPSEEK_MODELOS,
    QuotaAgotada,
)


#  PARÁMETROS DEL RAG
PERSIST_DIR     = "./memoria/chroma_db"   # directorio de persistencia vectorial
COLLECTION_NAME = "actas"                 # nombre de la colección en ChromaDB
CHUNK_SIZE      = 1000                    # tamaño de cada fragmento (caracteres)
CHUNK_OVERLAP   = 200                     # solapamiento entre fragmentos
TOP_K           = 5                       # fragmentos recuperados por consulta



#  INICIALIZACIÓN DEL VECTOR STORE
def inicializar_vectorstore() -> chromadb.Collection:
    """
    Crea o carga la colección ChromaDB persistida en PERSIST_DIR.
    Usa DefaultEmbeddingFunction (modelo local all-MiniLM-L6-v2,
    descarga automática en el primer uso — sin costo, sin API key).
    """
    os.makedirs(PERSIST_DIR, exist_ok=True)
    client     = chromadb.PersistentClient(path=PERSIST_DIR)
    ef         = DefaultEmbeddingFunction()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )
    return collection



#  ALIMENTAR MEMORIA (indexación de documentos)
def alimentar_memoria(carpeta: str, collection: chromadb.Collection) -> int:
    """
    Lee todos los .txt y .pdf de `carpeta`, los divide en fragmentos
    y los indexa en ChromaDB. Evita duplicados por nombre de archivo.

    Retorna: número de fragmentos nuevos indexados.
    """
    if not os.path.isdir(carpeta):
        print(f"   ✗ La carpeta '{carpeta}' no existe.")
        return 0

    archivos_disponibles = [
        f for f in os.listdir(carpeta)
        if f.endswith((".txt", ".md", ".pdf"))
    ]

    if not archivos_disponibles:
        print(f"   ✗ No hay documentos .txt/.md/.pdf en '{carpeta}'.")
        return 0

    # IDs ya indexados (para evitar duplicados)
    ids_existentes = set(collection.get()["ids"])

    splitter   = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    nuevos_docs   = []
    nuevos_ids    = []
    nuevos_metas  = []

    for archivo in archivos_disponibles:
        ruta = os.path.join(carpeta, archivo)
        try:
            if archivo.endswith(".pdf"):
                loader = PyPDFLoader(ruta)
            else:
                loader = TextLoader(ruta, encoding="utf-8")
            documentos = loader.load()
        except Exception as e:
            print(f"   ⚠ No se pudo cargar '{archivo}': {e}")
            continue

        fragmentos = splitter.split_documents(documentos)
        for i, frag in enumerate(fragmentos):
            frag_id = f"{archivo}::chunk_{i}"
            if frag_id not in ids_existentes:
                nuevos_docs.append(frag.page_content)
                nuevos_ids.append(frag_id)
                nuevos_metas.append({"fuente": archivo, "chunk": i})

    if not nuevos_docs:
        print("   ℹ Todos los documentos ya estaban indexados.")
        return 0

    # ChromaDB acepta lotes — particionamos por si el volumen es grande
    LOTE = 500
    for inicio in range(0, len(nuevos_docs), LOTE):
        collection.add(
            documents=nuevos_docs[inicio:inicio + LOTE],
            ids=nuevos_ids[inicio:inicio + LOTE],
            metadatas=nuevos_metas[inicio:inicio + LOTE],
        )

    print(f"   ✓ {len(nuevos_docs)} fragmentos nuevos indexados.")
    return len(nuevos_docs)


 
#  CONSTRUCCIÓN DEL PROMPT RAG
def construir_prompt_rag(pregunta: str, contexto: str) -> str:
    return f"""Eres un asistente experto en análisis de actas y documentos técnicos de ingeniería.

A continuación tienes fragmentos recuperados de los documentos guardados:

{contexto}

---

Con base EXCLUSIVAMENTE en los fragmentos anteriores, responde la siguiente consulta de forma precisa y profesional.
Si la información no está en los fragmentos, indícalo explícitamente.

Consulta: {pregunta}"""


#  CONSULTA RAG (recuperación + generación)
def consultar(pregunta: str, clientes: dict, collection: chromadb.Collection) -> str:
    """
    Pipeline RAG completo:
      1. Recupera los TOP_K fragmentos más relevantes de ChromaDB.
      2. Construye el prompt con el contexto recuperado.
      3. Genera la respuesta usando la misma cadena de proveedores
         LLM definida en simulador.py (Gemini → Groq → DeepSeek).
    """
    # ── Recuperación ───────────────────────────
    total = collection.count()
    if total == 0:
        return (
            "⚠ La memoria está vacía. Primero indexa documentos con la opción "
            "'Actualizar memoria desde documentos'."
        )

    resultados = collection.query(
        query_texts=[pregunta],
        n_results=min(TOP_K, total),
    )
    fragmentos = resultados["documents"][0]   # lista de strings
    fuentes    = [m["fuente"] for m in resultados["metadatas"][0]]

    contexto = "\n\n---\n\n".join(
        f"[Fuente: {fuente}]\n{texto}"
        for fuente, texto in zip(fuentes, fragmentos)
    )

    # ── Generación ─────────────────────────────
    prompt  = construir_prompt_rag(pregunta, contexto)
    errores = []

    if "gemini" in clientes:
        try:
            return intentar_gemini(clientes["gemini"], prompt)
        except (QuotaAgotada, Exception) as e:
            errores.append(f"Gemini: {e}")

    if "groq" in clientes:
        try:
            return intentar_openai_compatible(clientes["groq"], GROQ_MODELOS, "Groq", prompt)
        except (QuotaAgotada, Exception) as e:
            errores.append(f"Groq: {e}")

    if "deepseek" in clientes:
        try:
            return intentar_openai_compatible(clientes["deepseek"], DEEPSEEK_MODELOS, "DeepSeek", prompt)
        except (QuotaAgotada, Exception) as e:
            errores.append(f"DeepSeek: {e}")

    raise RuntimeError(
        "Todos los proveedores fallaron durante la consulta RAG:\n" +
        "\n".join(f"  • {err}" for err in errores)
    )



#  ESTADO DE LA MEMORIA
def estado_memoria(collection: chromadb.Collection) -> dict:
    """Retorna estadísticas básicas de la colección."""
    total = collection.count()
    fuentes = set()
    if total > 0:
        metas = collection.get(include=["metadatas"])["metadatas"]
        fuentes = {m["fuente"] for m in metas}
    return {"fragmentos": total, "documentos": len(fuentes), "fuentes": sorted(fuentes)}
