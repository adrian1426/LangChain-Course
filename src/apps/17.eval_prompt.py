from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

prompt = ChatPromptTemplate.from_template("Traduce al inglés: {texto}")

dataset = [
    {"texto": "Hola", "expected": "Hello"},
    {"texto": "Gracias", "expected": '"Thank you."'},
    {"texto": "Buenos días", "expected": "Good morning."},
]

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def evaluar(prediccion, referencia):
    """
    Compara la predicción vs referencia:
    -Devuelve 1, si son idénticas.
    -Devuelve 0, si no coinciden.
    """
    pred = prediccion.strip().lower()
    ref = referencia.strip().lower()
    return 1 if pred == ref else 0


aciertos = 0

for data in dataset:
    salida = (prompt | model).invoke({"texto": data["texto"]}).content

    score = evaluar(salida, data["expected"])
    aciertos += score

    print(f"\nTexto: {data['texto']}")
    print(f"Predicción: {salida}")
    print(f"Esperado: {data['expected']}")
    print(f"Resultado: {'Correcto' if score else 'Incorrecto'}")

print(
    f"\nPrecisión total: {aciertos}/{len(dataset)} = {(aciertos / len(dataset)) * 100:.1f}%"
)
