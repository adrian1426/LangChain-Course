from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()


class Usuario(BaseModel):
    nombre: str = Field(..., description="Nombre del usuario")
    edad: int = Field(..., description="Edad del usuario")
    correo: str = Field(..., description="Correo electrónico")


parser = PydanticOutputParser(pydantic_object=Usuario)

prompt = ChatPromptTemplate.from_template(
    """Eres un asistente que devuelve información de usuario en formato JSON válido.
    {format_instructions}

    Crea un ejemplo de usuario:"""
)

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

pipeline = prompt | model | parser

entrada = {"format_instructions": parser.get_format_instructions()}
resultado = pipeline.invoke(entrada)

print("Resultado validado:\n")
print(resultado)
