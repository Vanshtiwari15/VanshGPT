# 🤖 VanshGPT — Custom Language Model with RAG

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green.svg)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-purple.svg)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **A GPT-style language model built from scratch using PyTorch, featuring custom tokenization, Stage-1 pretraining, and Retrieval-Augmented Generation (RAG), with a modular, production-oriented codebase.**

---

## 🌟 Overview

**VanshGPT** is an end-to-end implementation of a **GPT-style Transformer language model**, built to understand **how modern LLMs work internally**, rather than relying on pretrained APIs.

The project covers:
- Tokenization
- Transformer architecture
- Autoregressive training
- Inference and decoding strategies
- Retrieval-Augmented Generation (RAG)
- API-based model serving

This repository demonstrates **system-level ML engineering**, not just model usage.

---

## 🚀 Key Highlights

- 🧠 **GPT Architecture from Scratch**  
  Implemented attention, MLP, layer normalization, and residual connections manually.

- 🔤 **Custom Tokenizer (BPE)**  
  Built a Byte Pair Encoding tokenizer with encode/decode support.

- 📚 **Stage-1 Language Model Pretraining**  
  Trained on a small book corpus using **next-token prediction**.

- 🔍 **Retrieval-Augmented Generation (RAG)**  
  FAISS-powered document retrieval with context injection at inference time.

- ⚙️ **FastAPI Inference Server**  
  Production-style REST API for text generation.

- 🧩 **Highly Modular Codebase**  
  Clean separation of tokenizer, model, training, RAG, inference, and utilities.

- 🧪 **Evaluation & Testing**  
  Includes perplexity evaluation, generation tests, and RAG evaluation scripts.

---

## 🏗️ Architecture

```text
Input Text
   ↓
BPE Tokenizer
   ↓
GPT Transformer (Decoder-only)
   ↓
Logits → Sampling (Greedy / Top-k / Nucleus)
   ↓
Generated Tokens

Optional RAG Flow:
User Query → Embedder → FAISS Index → Retrieved Chunks
                                         ↓
                                   Context Injection
                                         ↓
                                  GPT Generation

## 📁Project Structure
vanshgpt/
├── configs/
├── data/
├── src/
│   ├── tokenizer/
│   ├── model/
│   ├── training/
│   ├── rag/
│   ├── inference/
│   └── utils/
├── tests/
├── eval/
├── scripts/
├── notebooks/
├── model_cards/
├── requirements.txt
├── LICENSE
└── README.md
