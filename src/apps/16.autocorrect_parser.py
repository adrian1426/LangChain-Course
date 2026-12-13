import json
import re
import time

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()


class Usuario(BaseModel):
    nombre: str
    edad: int
    correo: str


parser = PydanticOutputParser(pydantic_object=Usuario)

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_template(
    """Eres un asistente que devuelve un JSON válido con los campos:
    nombre, edad y correo.
    {format_instructions}
    
    Crea un ejemplo:
    """
)


def generar_usuario(intentos=3):
    for i in range(intentos):
        try:
            entrada = {"format_instructions": parser.get_format_instructions()}

            respuesta = (prompt | model).invoke(entrada).content

            return parser.parse(respuesta)
        except Exception as e:
            print(f"Error al parsear: {e}")
            print("Intentando limpiar la respuesta...")

            limpio = re.search(r"\{.*\}", respuesta, re.DOTALL)
            if limpio:
                try:
                    return parser.parse(json.dumps(json.loads(limpio.group())))
                except Exception:
                    pass

            time.sleep(1)
    raise ValueError("NO SE PUDO OBTENER UN JSON VÁLIDO")


usuario = generar_usuario()
print("Resultado final: ", usuario)
