#dataset
comentarios = [
    "Gostei muito do jogo, gráficos excelentes e jogabilidade divertida",
    "O jogo está incompleto e ainda custa R$300,0!",
    "Adorei os gráficos e a história envolvente",
    "Jogo dificil demais, não tem um modo easy pro bebezinho aqui?",
    "Muito divertido, recomendo para todos os amigos",
    "O jogo é tão assustador que lembra a minha vida",
    "O jogo é tão belo que lembra a minha ex (volta amor)",
    "Gráficos incríveis e jogabilidade fluida",
    "História cativante e gameplay desafiadora, certamente um dos jogos de todos os tempos",
    "Diversão garantida, jogo viciante"
]

# --- PRÉ-PROCESSAMENTO
import numpy as np
import math
from collections import Counter
import re

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  
    return text.split()

tokenized = [preprocess(c) for c in comentarios]

# --- Vocabulário 
vocab = sorted(set(word for doc in tokenized for word in doc))
vocab_index = {word: i for i, word in enumerate(vocab)}

# --- TF 
tf_matrix = np.zeros((len(comentarios), len(vocab)))
for i, doc in enumerate(tokenized):
    counts = Counter(doc)
    for word, count in counts.items():
        tf_matrix[i, vocab_index[word]] = count / len(doc)

# --- IDF
idf = np.zeros(len(vocab))
N = len(comentarios)
for j, word in enumerate(vocab):
    df = sum(1 for doc in tokenized if word in doc)
    idf[j] = math.log((N + 1) / (df + 1)) + 1

# --- TF-IDF 
tfidf_matrix = tf_matrix * idf

# --- Similaridade de cosseno 
def cosine_similarity_matrix(matrix):
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / (norm + 1e-10)
    return normalized @ normalized.T

similaridade = cosine_similarity_matrix(tfidf_matrix)


# --- FIM DO PRÉ PROCESSAMENTO

# --- Comparar entre si as frases entre si
print("Top 5 comentários mais semelhantes entre si")
for idx, frase in enumerate(comentarios):
    similaridades_frase = similaridade[idx]
    indices_mais_similares = similaridades_frase.argsort()[::-1][1:6]
    print(f"\nFrase base: {frase}")
    print("Mais semelhantes:")
    for i in indices_mais_similares:
        print(f"  - {comentarios[i]} (Similaridade: {similaridades_frase[i]:.2f})")

# --- Comparar com uma query fixa ---
query = "gráficos excelentes e jogabilidade divertida"
query_tokens = preprocess(query)

tf_query = np.zeros(len(vocab))
counts = Counter(query_tokens)
for word, count in counts.items():
    if word in vocab_index:
        tf_query[vocab_index[word]] = count / len(query_tokens)

tfidf_query = tf_query * idf

query_similarity = (tfidf_matrix @ tfidf_query) / (np.linalg.norm(tfidf_matrix, axis=1) * (np.linalg.norm(tfidf_query) + 1e-10))


print("-----------------------------------------------------------------------------------")

top_indices = query_similarity.argsort()[::-1][:5]
print(f"\nQuery: {query}")
print("Comentários mais semelhantes à query:")
for i in top_indices:
    print(f"  - {comentarios[i]} (Similaridade: {query_similarity[i]:.2f})")
