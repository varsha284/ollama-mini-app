
import ollama

# Models
language_model = "llama3.2:3b"
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"

dataset = []

with open("personal_details.txt", "r", encoding="utf-8") as f:
    dataset = [line.strip() for line in f if line.strip()]


VECTOR_DB = []

def add_chunk_to_vector_db(chunk):

    embedding = ollama.embed(
        model=embedding_model,
        input=chunk
    )['embeddings'][0]

    VECTOR_DB.append((chunk, embedding))


for i, chunk in enumerate(dataset):
    add_chunk_to_vector_db(chunk)

print(f"Loaded {len(VECTOR_DB)} chunks into vector DB")




def cosine_similarity(vec1, vec2):

    dot_product = sum(a * b for a, b in zip(vec1, vec2))

    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5

    if norm1 == 0 or norm2 == 0:
        return 0

    return dot_product / (norm1 * norm2)



def retriever(query, top_k=3):

    query_embedding = ollama.embed(
        model=embedding_model,
        input=query
    )['embeddings'][0]

    similarities = []

    for chunk, embedding in VECTOR_DB:

        similarity = cosine_similarity(
            query_embedding,
            embedding
        )

        similarities.append((chunk, similarity))

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return [chunk for chunk, _ in similarities[:top_k]]


query = input("What's your query about me? ")

results = retriever(query)

print("\nRetrieved Context:")

for i, result in enumerate(results):
    print(f"{i+1}. {result}")



context = "\n".join(results)

instruction_prompt = f"""
You are a personal AI assistant.

Answer the user's question using ONLY the
provided personal information.

If the information is insufficient, say
"I don't have enough information about that."

Retrieved Context:
{context}
"""




stream = ollama.chat(

    model=language_model,

    messages=[
        {
            'role': 'system',
            'content': instruction_prompt
        },
        {
            'role': 'user',
            'content': query
        }
    ],

    stream=True
)


print("\nChatbot Response:")

for chunk in stream:

    print(
        chunk['message']['content'],
        end='',
        flush=True
    )
