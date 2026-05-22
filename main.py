# ══════════════════════════════════════════════════════════════
#  MAIN.PY — Orquestador principal
#  Modos disponibles:
#    1. Generar acta  →  usa simulador.py (LLM multi-proveedor)
#    2. Investigar    →  usa inteligencia_colectiva.py (RAG)
#  Ejecutar con: py main.py
# ══════════════════════════════════════════════════════════════

import os
from datetime import datetime

# ── Componentes del simulador ────────────────
from simulador import (
    GROQ_MODELOS,
    DEEPSEEK_MODELOS,
    CARPETA_DOCUMENTOS,
    QuotaAgotada,
    inicializar_clientes,
    intentar_gemini,
    intentar_openai_compatible,
    construir_prompt,
)

# ── Componentes del RAG ──────────────────────
from inteligencia_colectiva import (
    inicializar_vectorstore,
    alimentar_memoria,
    consultar,
    estado_memoria,
)


# ══════════════════════════════════════════════
#  MODO 1 — GENERADOR DE ACTAS
# ══════════════════════════════════════════════

def modo_acta(clientes: dict):
    print("\n── GENERADOR DE ACTAS ──────────────────────\n")

    temas_input = input("¿Cuáles son los temas principales? (separados por comas): ")
    temas       = [t.strip() for t in temas_input.split(",") if t.strip()]
    notas       = input("Notas adicionales (opcional): ")

    prompt  = construir_prompt(temas, notas)
    errores = []
    acta    = None

    proveedores = _construir_cadena(clientes)
    print("\n⏳ Generando acta...\n")

    for nombre, generar in proveedores:
        try:
            acta = generar(prompt)
            break
        except (QuotaAgotada, Exception) as e:
            errores.append(f"{nombre}: {e}")
            print(f"\n   ↪ Cambiando al siguiente proveedor...\n")

    if acta is None:
        _imprimir_error_proveedores(errores)
        return

    print("\n" + "=" * 60)
    print(acta)
    print("=" * 60)

    guardar = input("\n¿Guardar acta? (s/n): ")
    if guardar.lower() == "s":
        nombre_archivo = input("Nombre del archivo (sin extensión): ").strip()
        if not nombre_archivo:
            nombre_archivo = f"acta_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(CARPETA_DOCUMENTOS, exist_ok=True)
        ruta = os.path.join(CARPETA_DOCUMENTOS, f"{nombre_archivo}.txt")
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(acta)
        print(f"✓ Acta guardada en: {ruta}")


# ══════════════════════════════════════════════
#  MODO 2 — INVESTIGAR CON RAG
# ══════════════════════════════════════════════

def modo_investigar(clientes: dict):
    print("\n── INVESTIGAR DOCUMENTOS (RAG) ─────────────\n")

    # Inicializar vector store
    print("⏳ Cargando memoria vectorial...")
    collection = inicializar_vectorstore()
    info       = estado_memoria(collection)

    print(f"   📂 Fragmentos indexados : {info['fragmentos']}")
    print(f"   📄 Documentos únicos    : {info['documentos']}")
    if info["fuentes"]:
        print("   Fuentes: " + ", ".join(info["fuentes"]))

    # Submenú RAG
    while True:
        print("\n  ¿Qué quieres hacer?")
        print("  [1] Hacer una consulta sobre los documentos")
        print("  [2] Actualizar memoria desde documentos guardados")
        print("  [3] Volver al menú principal")

        sub = input("\n  Opción: ").strip()

        if sub == "1":
            if info["fragmentos"] == 0:
                print("\n  ⚠ La memoria está vacía. Primero indexa documentos (opción 2).")
                continue
            pregunta = input("\n  ¿Qué quieres investigar?: ").strip()
            if not pregunta:
                continue
            print("\n⏳ Buscando y generando respuesta...\n")
            try:
                respuesta = consultar(pregunta, clientes, collection)
                print("\n" + "=" * 60)
                print(respuesta)
                print("=" * 60)
            except RuntimeError as e:
                print(f"\n❌ {e}")

        elif sub == "2":
            carpeta = input(
                f"\n  Carpeta a indexar [{CARPETA_DOCUMENTOS}]: "
            ).strip() or CARPETA_DOCUMENTOS
            print(f"\n⏳ Indexando documentos de '{carpeta}'...\n")
            nuevos = alimentar_memoria(carpeta, collection)
            if nuevos > 0:
                info = estado_memoria(collection)
                print(f"   📂 Total fragmentos ahora: {info['fragmentos']}")

        elif sub == "3":
            break
        else:
            print("  Opción no válida.")


# ══════════════════════════════════════════════
#  HELPERS INTERNOS
# ══════════════════════════════════════════════

def _construir_cadena(clientes: dict) -> list:
    """Construye la lista de (nombre, lambda) para iterar proveedores."""
    cadena = []
    if "gemini" in clientes:
        cadena.append(
            ("Gemini", lambda p: intentar_gemini(clientes["gemini"], p))
        )
    if "groq" in clientes:
        cadena.append(
            ("Groq", lambda p: intentar_openai_compatible(clientes["groq"], GROQ_MODELOS, "Groq", p))
        )
    if "deepseek" in clientes:
        cadena.append(
            ("DeepSeek", lambda p: intentar_openai_compatible(clientes["deepseek"], DEEPSEEK_MODELOS, "DeepSeek", p))
        )
    return cadena


def _imprimir_error_proveedores(errores: list):
    print(
        "\n❌ Todos los proveedores fallaron.\n\n"
        "Detalles:\n" + "\n".join(f"  • {err}" for err in errores) +
        "\n\n💡 Soluciones:\n"
        "   1. [Gemini]   Espera a mañana (cuota se renueva a medianoche UTC).\n"
        "   2. [Groq]     Regístrate gratis en https://console.groq.com/keys\n"
        "                 Añade GROQ_API_KEY=tu_clave en el archivo .env\n"
        "   3. [DeepSeek] Créditos gratis en https://platform.deepseek.com/api_keys\n"
        "                 Añade DEEPSEEK_API_KEY=tu_clave en el archivo .env\n"
        "   4. [Gemini]   Activa billing en https://console.cloud.google.com/billing"
    )


# ══════════════════════════════════════════════
#  MAIN — MENÚ PRINCIPAL
# ══════════════════════════════════════════════

def main():
    print("\n╔══════════════════════════════════════════╗")
    print("║   SIMULADOR DE INTELIGENCIA COLECTIVA   ║")
    print("╚══════════════════════════════════════════╝")

    # Inicializar clientes LLM una sola vez
    clientes = inicializar_clientes()

    if not clientes:
        print(
            "\n❌ No hay proveedores de IA configurados.\n"
            "   Define al menos una variable en el archivo .env:\n"
            "   GOOGLE_API_KEY | GROQ_API_KEY | DEEPSEEK_API_KEY"
        )
        return

    proveedores_activos = " | ".join(
        {"gemini": "Gemini", "groq": "Groq", "deepseek": "DeepSeek"}[k]
        for k in clientes
    )
    print(f"\n✓ Proveedores activos: {proveedores_activos}")

    # Bucle del menú principal
    while True:
        print("\n──────────────────────────────────────────")
        print("  ¿Qué deseas hacer?")
        print("  [1] Generar acta de reunión")
        print("  [2] Investigar documentos guardados (RAG)")
        print("  [3] Salir")
        print("──────────────────────────────────────────")

        opcion = input("  Opción: ").strip()

        if opcion == "1":
            modo_acta(clientes)
        elif opcion == "2":
            modo_investigar(clientes)
        elif opcion == "3":
            print("\n👋 Hasta luego.\n")
            break
        else:
            print("  Opción no válida. Elige 1, 2 o 3.")


if __name__ == "__main__":
    main()
