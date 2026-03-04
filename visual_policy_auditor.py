import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import io
import fitz  # PyMuPDF
import torch
import base64
import numpy as np
from PIL import Image
from typing import List
from dotenv import load_dotenv
from transformers import CLIPProcessor, CLIPModel

# LangChain components for architectural structure
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

load_dotenv()

# --- CUSTOM EMBEDDING WRAPPER ---
class CLIPEmbeddings(Embeddings):
    def __init__(self):
        # Initializing the dual-encoder model
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.model.eval()

    def _normalize(self, v):
        # Vector Normalization. 
        # Crucial for Cosine Similarity search accuracy in Vector Stores.
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds text chunks using the CLIP text encoder."""
        with torch.no_grad():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
            emb = self.model.get_text_features(**inputs).numpy()
        return self._normalize(emb).tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embeds a single user query."""
        return self.embed_documents([text])[0]

    def embed_image(self, pil_image: Image) -> List[float]:
        """Embeds an image using the CLIP vision encoder."""
        with torch.no_grad():
            inputs = self.processor(images=pil_image, return_tensors="pt")
            emb = self.model.get_image_features(**inputs).numpy()
        return self._normalize(emb).tolist()[0]

# --- THE AUDITOR ENGINE ---
class VisualPolicyAuditor:
    def __init__(self):
        print("[System] Initializing Multimodal RAG Engine...")
        self.embedder = CLIPEmbeddings()
        # Use a Vision-capable model to handle retrieved images
        # self.llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
        self.llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
        self.vector_store = None
        # Persistent storage for base64 images (required to 'show' images to the LLM)
        self.image_store = {} 

    def ingest_pdf(self, pdf_path: str):
        """
        CONCEPT: Extraction & Chunking.
        Uses PyMuPDF (fitz) to decouple raw data into searchable pieces.
        """
        print(f"[System] Ingesting: {pdf_path}")
        doc = fitz.open(pdf_path)
        all_elements = []
        
        # Split text into chunks to maintain context window
        splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=150)

        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # 1. Process Textual Content
            text = page.get_text()
            if text.strip():
                chunks = splitter.split_text(text)
                for chunk in chunks:
                    all_elements.append(Document(
                        page_content=chunk, 
                        metadata={"page": page_num, "source": "text"}
                    ))

            # 2. Process Visual Content (Images)
            for img_idx, img in enumerate(page.get_images(full=True)):
                xref = img[0]
                base_img = doc.extract_image(xref)
                img_bytes = base_img["image"]
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                
                # Pre-calculate image embedding
                img_vector = self.embedder.embed_image(pil_img)
                img_id = f"pg{page_num}_img{img_idx}"
                
                # Store base64 string for LLM visual reasoning
                self.image_store[img_id] = base64.b64encode(img_bytes).decode('utf-8')

                # Create an image 'Document' for the vector store
                all_elements.append(Document(
                    page_content=f"Visual Data: Image on page {page_num}", 
                    metadata={
                        "page": page_num, 
                        "source": "image", 
                        "image_id": img_id,
                        "vector": img_vector 
                    }
                ))

        # --- VECTOR STORE STORAGE ---
        # First, we index text documents using the standard FAISS wrapper
        print("[System] Building FAISS Vector Store Index...")
        text_docs = [d for d in all_elements if d.metadata["source"] == "text"]
        self.vector_store = FAISS.from_documents(text_docs, self.embedder)
        
        # Second, we manually inject pre-calculated image vectors into the SAME index
        # This creates a truly Multimodal shared vector space.
        img_docs = [d for d in all_elements if d.metadata["source"] == "image"]
        if img_docs:
            img_metadatas = [d.metadata for d in img_docs]
            img_texts = [d.page_content for d in img_docs]
            img_vectors = [d.metadata["vector"] for d in img_docs]
            self.vector_store.add_embeddings(list(zip(img_texts, img_vectors)), img_metadatas)
        
        print(f"[System] Successfully indexed {len(all_elements)} multimodal elements.")

    async def run_audit(self, query: str):
        """
        CONCEPT: Retrieval & Multimodal Generation.
        Retrieves top K results (text + images) and passes them to the Vision LLM.
        """
        # Increase k to retrieve multiple contexts (e.g., the text AND the image)
        results = self.vector_store.similarity_search(query, k=3)
        if not results: return "No relevant context found."
        
        # Build a composite message capable of holding multiple types of content
        message_content = [
            {"type": "text", "text": "Please use the following retrieved contexts to answer the query. You may receive text, images, or both.\n---"}
        ]
        
        for context in results:
            if context.metadata["source"] == "image":
                img_id = context.metadata["image_id"]
                b64_img = self.image_store[img_id]
                message_content.append({"type": "text", "text": f"\n[Visual Context - Page {context.metadata['page']}]"})
                message_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
            else:
                message_content.append({"type": "text", "text": f"\n[Text Context - Page {context.metadata['page']}]: {context.page_content}"})

        # 3. Append the final user query
        message_content.append({"type": "text", "text": f"\n---\nUser Query: {query}"})
        
        msg = HumanMessage(content=message_content)

        print(f"[System] Generating response via Vision-LLM using {len(results)} retrieved contexts...")
        response = await self.llm.ainvoke([msg])
        return response.content

# --- EXECUTION LOOP ---
async def main():
    auditor = VisualPolicyAuditor()
    
    # Path to your PDF (Notes, Policy, or Manual)
    # Ensure this file exists in your directory!
    pdf_file = "sample_policy.pdf" 
    
    if os.path.exists(pdf_file):
        auditor.ingest_pdf(pdf_file)
        
        query = "Identify any visual evidence of non-compliance in the charts."
        print(f"\n[User Query]: {query}")
        
        answer = await auditor.run_audit(query)
        print(f"\n[Auditor Response]:\n{answer}")
    else:
        print(f"[Error] Please add a PDF named '{pdf_file}' to test the project.")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())