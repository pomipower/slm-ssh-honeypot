# SLM-Powered SSH Honeypot 🍯🤖

This repository contains a fully containerized machine learning pipeline designed to fine-tune a Small Language Model (SLM) to act as a highly deceptive SSH honeypot. 

By replacing static, rules-based honeypot responses with a dynamically hallucinating AI, this architecture traps automated malware and human attackers by generating realistic, context-aware Linux terminal outputs in real-time.

## 🏗️ Architecture & Tech Stack
* **Base Model:** Qwen-2.5-Coder 7B Instruct (Quantized to 4-bit)
* **Training Method:** QLoRA (Low-Rank Adaptation) via `Unsloth`
* **Environment:** Fully Dockerized (NVIDIA PyTorch CUDA 12.1 Base)
* **Data Format:** ChatML JSONL

## 🚀 Repository Structure
* `Dockerfile.gpu`: The production blueprint for V100 GPU server deployment.
* `Dockerfile.basic`: A lightweight fallback blueprint for local CPU testing.
* `train.py`: The core SFTTrainer script that loads the model, attaches adapters, and executes the fine-tuning loop.
* `data/training_logs.jsonl`: Procedurally generated, ChatML-formatted synthetic attacker interactions.

## 💻 How to Run (Local Demo)
To verify the environment builds correctly without requiring a physical GPU:
```bash
docker build -t honeypot-demo -f Dockerfile.basic .
docker run honeypot-demo python app.py
```

## 🧠 Hardware Requirements (Production)
The production training script (train.py) requires a minimum of a single NVIDIA T4 (16GB VRAM) or V100 (32GB VRAM) for 4-bit quantization training.

```bash
docker build -t honeypot-prod -f Dockerfile.gpu .
docker run --gpus all honeypot-prod python train.py
```
