from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

parser = StrOutputParser()

prompt_traducir = ChatPromptTemplate.from_template("Traduce al inglés: {texto}")
prompt_resumir = ChatPromptTemplate.from_template("Resume en una frase: {texto}")

traductor = prompt_traducir | model | parser
resumen = prompt_resumir | model | parser


def es_traduccion(input: dict) -> bool:
    texto = input["texto"].lower()
    return "traduce" in texto or "translate" in texto


def es_resumen(input: dict) -> bool:
    texto = input["texto"].lower()
    return "resumen" in texto or "summary" in texto


router = RunnableBranch(
    (RunnableLambda(es_traduccion), traductor),
    (RunnableLambda(es_resumen), resumen),
    resumen,
)

entradas = [
    {"texto": "Traduce este texto: Buenos días"},
    {
        "texto": "Resume este párrafo: Langchain es una librería para construir apps con LLMs"
    },
    {"texto": "Explica qué es LCEL"},
]

for entrada in entradas:
    print(f"\n Entrada: {entrada['texto']}")
    print(router.invoke(entrada))
