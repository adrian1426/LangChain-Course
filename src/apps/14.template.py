from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    "Eres un experto en marketing. Describe el producto {producto} en tono {tono}"
)

print(prompt.format(
    producto="Smartwatch Omega",
    tono="divertido"
))