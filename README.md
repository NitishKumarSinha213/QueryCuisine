# 🍽️ QueryCuisine

**QueryCuisine** is an AI-powered semantic search engine for restaurant reviews. Instead of relying on rigid keyword matching, QueryCuisine understands the *intent*, *context*, and *nuance* of your queries to fetch the perfect dining recommendations. 

Whether you are looking for "a quiet spot with dim lighting and great pasta" or "the best crispy tacos that aren't too spicy," QueryCuisine reads between the lines of thousands of reviews to find your exact match.

---
Demo Link : https://drive.google.com/file/d/12Nfmd9_ENJ8fY0hMw5JDl3sw26GIDKH3/view?usp=drive_link 

---

## 🚀 Features

* **Semantic Search:** Understands complex natural language queries rather than just matching keywords.
* **Locally Powered LLM:** Uses Ollama and the Qwen model to generate high-quality text embeddings locally without racking up API costs.
* **Lightning-Fast Retrieval:** Leverages Pinecone's vector database for ultra-low latency similarity searches.
* **Contextual Summarization:** (Optional) Can summarize why a restaurant matches your specific query.

---

## 🛠️ Tech Stack

* **Language:** Python 3.10+
* **LLM & Embeddings:** [Ollama](https://ollama.ai/) running the **Qwen** model
* **Vector Database:** [Pinecone](https://www.pinecone.io/)
* **Frameworks:** `pinecone-client`, `ollama`, `pandas` (for data processing)

---

## 📋 Prerequisites

Before running the project, ensure you have the following installed:

1. **Python:** Version 3.10 or higher.
2. **Ollama:** Download and install it from [ollama.ai](https://ollama.ai/).
3. **Pinecone Account:** A free starter index on Pinecone.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/QueryCuisine.git](https://github.com/your-username/QueryCuisine.git)
cd QueryCuisine
