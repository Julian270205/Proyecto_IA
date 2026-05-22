from google import genai
from datetime import datetime
import os

class RedactorActasTecnicas:
    def __init__(self, modelo="gemini-1.5-flash"):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("No se encontró GOOGLE_API_KEY en el archivo .env")
        
        self.client = genai.Client(api_key=api_key)
        self.modelo = modelo
    
    def generar_acta(self, 
                     apuntes_crudos: str,
                     objetivo: str = None,
                     lugar: str = "Virtual",
                     asistentes: list = None):
        
        fecha_actual = datetime.now().strftime("%d de %B de %Y")
        
        if objetivo is None:
            objetivo = "Revisión técnica y definición de lineamientos del proyecto"
        
        if asistentes is None:
            asistentes = ["Equipo técnico"]
        
        prompt = f"""
        Eres un redactor profesional de actas técnicas en Ingeniería de Sistemas.
        
        DATOS DE LA REUNIÓN:
        Fecha: {fecha_actual}
        Objetivo: {objetivo}
        Lugar: {lugar}
        Asistentes: {', '.join(asistentes)}
        
        APUNTES CRUDOS (pueden estar desordenados):
        {apuntes_crudos}
        
        INSTRUCCIONES ESTRICTAS:
        1. Redacta un acta formal con EXACTAMENTE 4 subtítulos:
           - Desarrollo de la reunión
           - Contexto técnico
           - Discusión y decisiones
           - Acuerdos y siguientes pasos
        
        2. NO uses viñetas.
        3. NO incluyas compromisos.
        4. Tono institucional y profesional.
        5. Organiza los apuntes por temas técnicos.
        6. Integra en narrativa fluida, sin copiar textual.
        
        Devuelve SOLO el acta.
        """
        
        response = self.client.models.generate_content(
            model=self.modelo,
            contents=prompt
        )
        return response.text
    
    def generar_desde_temas(self, temas_principales: list, notas_extra: str = ""):
        apuntes = f"Temas tratados: {', '.join(temas_principales)}. {notas_extra}"
        return self.generar_acta(apuntes)