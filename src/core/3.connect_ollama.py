from langchain_ollama import ChatOllama


def conectar_ollama():
    modelo = ChatOllama(model="llama3.1:8b", temperature=0.2)

    print("Modelo Local (Ollama) conectado correctamente")

    pregunta = "Define Langchain en 10 palabras o menos"
    respuesta = modelo.invoke(pregunta)

    print("Pregunta: ", pregunta)
    print("Respuesta: ", respuesta.content)


if __name__ == "__main__":
    conectar_ollama()
