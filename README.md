# Simulador de Inteligencia Colectiva

Sistema de IA para generación automática de actas técnicas y consulta inteligente de documentos mediante RAG (Retrieval-Augmented Generation). Soporta múltiples proveedores de LLM con fallback automático.

---

## Estructura del proyecto

```
simulador_colectivo/
│
├── main.py                   # Orquestador principal — punto de entrada
├── simulador.py              # Módulo core: imports, parámetros, clientes LLM, funciones de generación
├── inteligencia_colectiva.py # Motor RAG: indexación ChromaDB + consulta de documentos
├── redactor_actas.py         # Clase auxiliar de redacción (legacy)
│
├── documentos/               # Actas generadas y documentos a indexar (.txt / .pdf)
├── memoria/
│   └── chroma_db/            # Base de datos vectorial persistida (auto-generada)
│
├── venv/                     # Entorno virtual Python
├── requerimientos.txt        # Dependencias del proyecto
└── .env                      # API keys (no subir a control de versiones)
```

---

## Requisitos previos

- Python 3.10 o superior
- pip

---

## Configuración inicial

### 1. Clonar / ubicarse en el proyecto

```bash
cd C:\Visual_local\IA\simulador_colectivo
```

### 2. Crear y activar el entorno virtual

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requerimientos.txt
```

> La primera ejecución del modo RAG descargará automáticamente el modelo de embeddings
> `all-MiniLM-L6-v2` (~90 MB) en `memoria/chroma_db/`. Solo ocurre una vez.

### 4. Configurar las API keys

Crea o edita el archivo `.env` en la raíz del proyecto:

```env
# Google Gemini — https://aistudio.google.com/app/apikey
GOOGLE_API_KEY=tu_clave_aqui

# Groq (gratuito, 14,400 req/día) — https://console.groq.com/keys
GROQ_API_KEY=tu_clave_aqui

# DeepSeek (créditos gratis al registrarse) — https://platform.deepseek.com/api_keys
DEEPSEEK_API_KEY=tu_clave_aqui
```

> **Mínimo requerido:** al menos una de las tres claves. El sistema usará los proveedores
> disponibles en orden de prioridad: Gemini → Groq → DeepSeek.

---

## Ejecutar el simulador

```bash
# Con el venv activado
py main.py
```

Al iniciar verás el menú principal:

```
╔══════════════════════════════════════════╗
║   SIMULADOR DE INTELIGENCIA COLECTIVA   ║
╚══════════════════════════════════════════╝

✓ Proveedores activos: Gemini | Groq | DeepSeek

──────────────────────────────────────────
  ¿Qué deseas hacer?
  [1] Generar acta de reunión
  [2] Investigar documentos guardados (RAG)
  [3] Salir
──────────────────────────────────────────
```

---

## Modo 1 — Generar acta de reunión

Genera automáticamente un acta técnica formal a partir de los temas discutidos y notas adicionales.

**Flujo:**

1. Ingresa los temas separados por comas
2. Agrega notas opcionales sobre la reunión
3. El sistema genera el acta con 4 secciones fijas:
   - Desarrollo de la reunión
   - Contexto técnico
   - Discusión y decisiones
   - Acuerdos y siguientes pasos
4. Opción de guardar el acta en `documentos/`

**Ejemplo de uso:**

```
¿Cuáles son los temas principales?: Definición de arquitectura, Revisión de módulos, Plan de pruebas
Notas adicionales (opcional): Se acordó usar Django como orquestador. Samuel Orozco liderará QA.
```

---

## Modo 2 — Investigar documentos (RAG)

Permite hacer consultas en lenguaje natural sobre el contenido de las actas y documentos guardados.

**Submenú:**

```
  [1] Hacer una consulta sobre los documentos
  [2] Actualizar memoria desde documentos guardados
  [3] Volver al menú principal
```

### Indexar documentos (primera vez o al agregar nuevos)

1. Coloca los archivos `.txt` o `.pdf` en la carpeta `documentos/`
2. Selecciona la opción **[2] Actualizar memoria**
3. El sistema fragmenta los documentos y los indexa en ChromaDB

> Los documentos ya indexados no se procesan de nuevo (control por ID de fragmento).

### Hacer una consulta

```
¿Qué quieres investigar?: ¿Quién fue designado para las pruebas y en qué fecha?
```

El sistema recupera los fragmentos más relevantes y genera una respuesta contextualizada basada
**exclusivamente** en el contenido de los documentos indexados.

---

## Proveedores de LLM

| Proveedor | Modelo principal | Límite gratuito | Variable `.env` |
|-----------|-----------------|-----------------|-----------------|
| Google Gemini | gemini-2.5-flash | 1,500 req/día | `GOOGLE_API_KEY` |
| Groq | llama-3.3-70b-versatile | 14,400 req/día | `GROQ_API_KEY` |
| DeepSeek | deepseek-chat (V3) | Créditos al registrarse | `DEEPSEEK_API_KEY` |

El sistema intenta los proveedores en el orden de la tabla. Si uno falla por cuota agotada,
pasa automáticamente al siguiente sin intervención del usuario.

---

## Dependencias principales

| Paquete | Versión | Uso |
|---------|---------|-----|
| `google-genai` | ≥ 2.5.0 | Cliente oficial Gemini |
| `openai` | ≥ 2.0.0 | Cliente para Groq y DeepSeek (API compatible) |
| `chromadb` | ≥ 1.5.0 | Base de datos vectorial local |
| `langchain-community` | ≥ 0.4.0 | Carga de documentos (.txt, .pdf) |
| `langchain-text-splitters` | ≥ 1.1.0 | Fragmentación de documentos |
| `onnxruntime` | ≥ 1.16.0 | Embeddings locales (all-MiniLM-L6-v2) |
| `pypdf` | ≥ 6.0.0 | Procesamiento de archivos PDF |
| `python-dotenv` | ≥ 1.0.0 | Carga de variables de entorno |

---

## Solución de errores comunes

**`❌ 429 RESOURCE_EXHAUSTED`** — Cuota diaria del proveedor agotada.
El sistema cambia al siguiente proveedor automáticamente. Si todos fallan, espera a mañana
o verifica tu cuota en https://ai.dev/rate-limit

**`❌ No hay proveedores de IA configurados`** — El archivo `.env` no tiene ninguna API key válida.
Revisa que las variables estén correctamente definidas sin espacios alrededor del `=`.

**`⚠ La memoria está vacía`** — Aún no se han indexado documentos.
Ve al Modo 2 → opción **[2] Actualizar memoria** y apunta a la carpeta `documentos/`.

**`ModuleNotFoundError`** — El venv no tiene las dependencias instaladas.
Ejecuta `pip install -r requerimientos.txt` con el venv activado.
