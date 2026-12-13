import json
import re
import time

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

load_dotenv()


class AnalisisResena(BaseModel):
    sentimiento: str = Field(
        ..., description="Sentimiento general: positivo, negativo o neutro"
    )
    puntuacion: int = Field(
        ..., description="Puntuación numérica del 0 al 5", ge=0, le=5
    )
    resumen: str = Field(..., description="Resumen breve de la reseña")

    @field_validator("sentimiento")
    def validar_sentimiento(cls, v):
        v = v.lower().strip()
        if v not in ["positivo", "negativo", "neutro"]:
            raise ValueError("El sentimiento debe ser positivo, negativo o neutro")
        return v


parser = PydanticOutputParser(pydantic_object=AnalisisResena)

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_template(
    """
    Analiza la siguiente reseña y responde en formato JSON con los campos:
    {format_instructions}

    Reglas:
    -Si la reseña expresa satisfacción, usa "positivo" (Ej: 'Me encantó', 'excelente', 'recomendado').
    -Si expresa queja, frutración o disgusto, usa "negativo".
    -Si la opinión es mixta o neutral, usa "neutro".
    -Puntuación: 0 = terrible, 5 = excelente.

    Reseña:
    {texto}
    """
)


def analizar_reseña(texto: str, intentos=3, delay=1):
    """
    Intenta generar un JSON válido:
    1) Intento directo.
    2) Si falla, intenta "Limpiar" la salida buscando el JSON con regex.
    3) Reintenta varias veces antes de fallar.
    """
    for intento in range(1, intentos + 1):
        try:
            entrada = {
                "texto": texto,
                "format_instructions": parser.get_format_instructions(),
            }

            respuesta = (prompt | model).invoke(entrada).content

            return parser.parse(respuesta)

        except Exception as e:
            print(f"⚠️Error al parsear (intento {intento}): {e}")
            print("🧠Intentando limpiar y reintentar...")

            limpio = re.search(r"\{.*\}", respuesta, re.DOTALL)
            if limpio:
                try:
                    json_data = json.loads(limpio.group())
                    return parser.parse(json.dumps(json_data))
                except Exception:
                    pass

            if intento < intentos:
                time.sleep(delay)
            else:
                raise ValueError("❌No se pudo obtener un JSON válido")


reseñas = [
    "El producto llegó roto y el servicio al cliente nunca respondió. Muy decepcionado.",
    "Excelente atención, envío rápido y la calidad es mejor de lo esperado. 100% recomendado.",
    "Está bien, pero el precio me pareció un poco alto para lo que ofrece.",
    "El producto me pareció bastante aceptable, el precio de 20 USD es accesible para mi bolsillo, el envío por 5 USD también está aceptable. Ahora bien, revisando el producto, me he percatado que ciertas funcionalidades no hacen lo que deberían y eso es lo único malo a destacar del producto",
]

for r in reseñas:
    print("\n🚨Reseña: ", r)
    resultado = analizar_reseña(r)
    print("✅Resultado estructurado: ", resultado)
