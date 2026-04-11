# MultimodalRetriever

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1-UGA20H8PSvNBlJnOo0fJnaJ7ArtZZif?usp=sharing)

Chat with documents containing text and images using a multimodal retrieval-augmented generation (RAG) system built with LangChain and LLMs.

## Quick Links

- Colab: https://colab.research.google.com/drive/1-UGA20H8PSvNBlJnOo0fJnaJ7ArtZZif?usp=sharing

## Features
- Extracts text and images from PDFs (PyMuPDF).
- Creates shared text+image embeddings with CLIP.
- Builds a FAISS vector index for fast similarity search.
- Multimodal prompting to Gemini with retrieved text and images.
- Batching with retry handling for rate limits.

## Tech Stack
- Python
- PyMuPDF (fitz)
- Hugging Face Transformers + CLIP (`openai/clip-vit-base-patch32`)
- FAISS (vector index)
- LangChain (documents, splitters, FAISS wrapper)
- Gemini API (model id: `gemini-2.5-flash`)
- NumPy, Pillow, Torch, scikit-learn

## How It Works
1. Load a PDF and extract text and images.
2. Split text into chunks and embed text+images with CLIP.
3. Store embeddings in FAISS with metadata.
4. Retrieve top-k items for a query.
5. Build a multimodal prompt (text + images) and call Gemini.

## Repo Structure

```
MultiModalRetriever.ipynb
README.md
```

## Setup
1. Install dependencies:
   ```bash
   pip install PyMuPDF transformers torch Pillow faiss-cpu langchain langchain-core langchain-community langchain-text-splitters google-genai numpy scikit-learn
   ```
2. Set your Gemini API key (Colab):
   ```python
   from google.colab import userdata
   import os
   os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
   ```
3. Run the notebook and upload a PDF when prompted.

## Usage
- Use `ask(query, k=5)` to run the full retrieval + Gemini answer flow.
- Example queries are included in the notebook.

## Notes
- CLIP embeddings are normalized to unit vectors for stable cosine similarity.
- Gemini calls are batched to respect rate limits.
