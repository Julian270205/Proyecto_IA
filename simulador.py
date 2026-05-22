# ══════════════════════════════════════════════════════════════
#  SIMULADOR.PY — Módulo de componentes
#  Contiene: imports, parámetros, clientes, funciones de generación
#  Punto de entrada: main.py
# ══════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────
import os
import time
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from openai import OpenAI

load_dotenv()

# ─────────────────────────────────────────────
#  PARÁMETROS GLOBALES
# ─────────────────────────────────────────────

# Modelos por proveedor (orden = prioridad de intento)
GEMINI_MODELOS = [
    "gemini-2.5-flash",       # Más nuevo, cuota separada
    "gemini-2.0-flash",       # Estable
    "gemini-2.0-flash-lite",  # Más ligero, cuota distinta
]

GROQ_MODELOS = [
    "llama-3.3-70b-versatile",  # Mejor calidad — 14,400 req/día gratis
    "llama-3.1-8b-instant",     # Más rápido
]

DEEPSEEK_MODELOS = [
    "deepseek-chat",      # DeepSeek-V3 — créditos gratis al registrarse
    "deepseek-reasoner",  # DeepSeek-R1 — razonamiento avanzado
]

# URLs base proveedores OpenAI-compatible
GROQ_BASE_URL     = "https://api.groq.com/openai/v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Parámetros de generación
TEMPERATURA        = 0.7
MAX_TOKENS         = 2048
REINTENTOS_GEMINI  = 2
ESPERA_BASE_S      = 5   # backoff exponencial: 5s → 10s

# Carpeta de salida
CARPETA_DOCUMENTOS = "documentos"


# ─────────────────────────────────────────────
#  EXCEPCIONES
# ─────────────────────────────────────────────

class QuotaAgotada(Exception):
    """Cuota diaria o créditos agotados en un proveedor/modelo."""
    def __init__(self, proveedor: str, detalle: str = ""):
        self.proveedor = proveedor
        super().__init__(f"[{proveedor}] Cuota agotada. {detalle}")


class ProveedorNoDisponible(Exception):
    """API key ausente o proveedor no configurado."""
    pass


# ─────────────────────────────────────────────
#  INICIALIZACIÓN DE CLIENTES
# ─────────────────────────────────────────────

def inicializar_clientes() -> dict:
    """
    Lee las API keys del .env e inicializa los clientes disponibles.
    Retorna un dict con los clientes activos:
      { "gemini": genai.Client, "groq": OpenAI, "deepseek": OpenAI }
    """
    clientes = {}

    google_key   = os.getenv("GOOGLE_API_KEY")
    groq_key     = os.getenv("GROQ_API_KEY")
    deepseek_key = os.getenv("DEEPSEEK_API_KEY")

    if google_key:
        clientes["gemini"]   = genai.Client(api_key=google_key)
    if groq_key:
        clientes["groq"]     = OpenAI(api_key=groq_key,     base_url=GROQ_BASE_URL)
    if deepseek_key:
        clientes["deepseek"] = OpenAI(api_key=deepseek_key, base_url=DEEPSEEK_BASE_URL)

    return clientes


# ─────────────────────────────────────────────
#  FUNCIONES DE GENERACIÓN POR PROVEEDOR
# ─────────────────────────────────────────────

def intentar_gemini(client: genai.Client, prompt: str) -> str:
    """Recorre GEMINI_MODELOS con retry exponencial ante rate limits."""
    for modelo in GEMINI_MODELOS:
        print(f"   🔄 [Gemini] Probando: {modelo}")
        for intento in range(REINTENTOS_GEMINI + 1):
            try:
                respuesta = client.models.generate_content(
                    model=modelo,
                    contents=prompt,
                )
                print(f"   ✓ Generado con {modelo}")
                return respuesta.text
            except Exception as e:
                msg = str(e)
                cuota_diaria  = "GenerateRequestsPerDay" in msg or ("limit: 0" in msg and "RESOURCE_EXHAUSTED" in msg)
                no_disponible = "404" in msg or "INVALID_ARGUMENT" in msg
                rate_limit    = "429" in msg or "RESOURCE_EXHAUSTED" in msg

                if cuota_diaria:
                    print(f"   ✗ Cuota diaria agotada para '{modelo}'")
                    break
                if no_disponible:
                    print(f"   ✗ Modelo '{modelo}' no disponible en esta versión de API")
                    break
                if rate_limit and intento < REINTENTOS_GEMINI:
                    espera = ESPERA_BASE_S * (2 ** intento)
                    print(f"   ⚠ Rate limit. Reintentando en {espera}s... ({intento+1}/{REINTENTOS_GEMINI})")
                    time.sleep(espera)
                    continue
                print(f"   ✗ Error inesperado con '{modelo}': {e}")
                break

    raise QuotaAgotada("Gemini", "Todos los modelos de Gemini fallaron.")


def intentar_openai_compatible(client: OpenAI, modelos: list, nombre: str, prompt: str) -> str:
    """Lógica compartida para Groq y DeepSeek (ambos usan cliente OpenAI)."""
    for modelo in modelos:
        print(f"   🔄 [{nombre}] Probando: {modelo}")
        try:
            respuesta = client.chat.completions.create(
                model=modelo,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURA,
                max_tokens=MAX_TOKENS,
            )
            texto = respuesta.choices[0].message.content
            print(f"   ✓ Generado con {modelo}")
            return texto
        except Exception as e:
            msg = str(e)
            if "402" in msg or "insufficient" in msg.lower():
                print(f"   ✗ [{nombre}] Créditos agotados en '{modelo}'")
                break
            if "429" in msg or "rate_limit" in msg.lower() or "quota" in msg.lower():
                print(f"   ⚠ [{nombre}] Rate limit en '{modelo}', probando siguiente...")
                time.sleep(3)
                continue
            print(f"   ✗ [{nombre}] Error con '{modelo}': {e}")
            continue

    raise QuotaAgotada(nombre, f"Todos los modelos de {nombre} fallaron.")


# ─────────────────────────────────────────────
#  CONSTRUCCIÓN DEL PROMPT
# ─────────────────────────────────────────────

def construir_prompt(temas: list, notas_extra: str) -> str:
    fecha = datetime.now().strftime("%d de %B de %Y")
    return f"""Eres un redactor profesional de actas técnicas en Ingeniería de Sistemas.

Fecha: {fecha}
Temas tratados: {', '.join(temas)}
Notas adicionales: {notas_extra}

Redacta un acta formal con EXACTAMENTE 4 subtítulos:
1. Desarrollo de la reunión
2. Contexto técnico
3. Discusión y decisiones
4. Acuerdos y siguientes pasos

Reglas:
- NO usar viñetas
- NO incluir compromisos
- Tono institucional y profesional
- Organiza los temas técnicamente

Devuelve SOLO el acta, sin texto introductorio ni explicaciones."""
