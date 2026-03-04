# PolicyAuditor-MM-RAG

An advanced **Multimodal Retrieval-Augmented Generation (RAG)** engine designed to audit corporate policies and safety manuals. This system doesn't just read text; it "sees" and analyzes charts, diagrams, and visual evidence within PDF documents to identify non-compliance.

## Overview

Traditional RAG systems are often "blind" to visual data. **PolicyAuditor-MM-RAG** bridges this gap by using a shared vector space for both text and images. It can ingest a Safety SOP, identify a bar chart showing declining safety metrics, and cross-reference that visual data against specific textual compliance requirements.

### Key Features

* **Multimodal Ingestion:** Extracts and processes both text chunks and embedded images from PDFs using `PyMuPDF`.
* **Unified Vector Space:** Uses **OpenAI CLIP** (Contrastive Language-Image Pre-training) to create a shared embedding space where text queries can retrieve relevant images.
* **Visual Reasoning:** Leverages **Llama 3.2 Vision** (via Groq) to perform deep analysis on retrieved visual assets.
* **Context-Aware Auditing:** Correlates visual trends (like a red bar in a chart) with specific policy sections to provide actionable audit responses.

---

## Technical Stack

* **LLM:** Llama 3.2 Vision (70B/11B)
* **Embeddings:** CLIP (ViT-B/32)
* **Vector Store:** FAISS (Facebook AI Similarity Search)
* **Orchestration:** LangChain
* **PDF Processing:** PyMuPDF (fitz)

---

## Architecture

1. **Extraction:** The system parses the PDF, splitting text into semantic chunks and extracting images as Base64 strings.
2. **Embedding:** Text and Images are passed through the CLIP encoder to generate 512-dimension vectors.
3. **Indexing:** Vectors are stored in a FAISS index with metadata linking back to the original page and image source.
4. **Retrieval:** When a user asks a query, the system retrieves the top $k$ most relevant elements (text + images).
5. **Generation:** A Vision-LLM receives the query alongside the retrieved text and the decoded images to perform multimodal reasoning.

---

## Getting Started

### Prerequisites

* Python 3.10+
* Groq API Key (for Vision-LLM)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/abdulmonimlodhi/PolicyAuditor-MM-RAG.git
cd PolicyAuditor-MM-RAG

```


2. Install dependencies:
```bash
pip install -r requirements.txt

```


3. Create a `.env` file and add your API keys:
```env
GROQ_API_KEY=your_groq_key_here

```



### Usage

Place your policy PDF (e.g., `sample_policy.pdf`) in the root directory and run:

```bash
python visual_policy_auditor.py

```

---

## Example Output

**User Query:** *"Identify any visual evidence of non-compliance in the charts."*

**System Response:**

> "Based on the bar chart 'Construction Site Compliance - Q1 2026' on page 4, the **Tool Safety** metric (60%) is marked in red. This indicates a breach of **Section 4: Equipment Maintenance**, which requires 100% weekly inspection rates."

---
