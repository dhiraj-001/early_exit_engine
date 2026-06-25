# Early-Exit Engine (FastAPI + Streamlit + Transformers)

This project demonstrates an **early-exit** / **dynamic truncation** approach for transformer generation using a two-phase pipeline:
1. Let the model generate until it enters a `<think>` block.
2. Enforce a budget (token limit) for thinking, then inject a closing `</think>` and continue generation to produce a final answer.

It exposes an API via **FastAPI** and provides a UI dashboard via **Streamlit**.

---

## Features

- 4-bit model loading via `bitsandbytes` (memory-efficient)
- Stops generation when the model spends a configured number of tokens inside `<think>`
- API endpoint:
  - `POST /api/chat`
- UI:
  - `frontend.py` Streamlit app calls the backend and shows latency/throughput analytics

---

## Repo layout

- `app.py` - FastAPI backend (model loading + `/api/chat` + `/health`)
- `frontend.py` - Streamlit UI/dashboard
- `main.py` - Local demo/engine runner (optional)

---

## Prerequisites

- Python 3.10+
- A working CUDA/GPU setup is recommended (this project uses quantized GPU inference when available)
- Access to the HuggingFace model:
  - `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`

---

## Setup

```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

> Note: If you do not have a `requirements.txt` in your repo, install the needed packages manually (FastAPI, Streamlit, Transformers, Torch, etc.).

---

## Run the backend (FastAPI)

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Check health:

```bash
curl http://localhost:8000/health
```

### Chat endpoint

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt":"What is the capital of India?","max_think_tokens":15,"max_new_tokens":500,"max_answer_tokens":200}'
```

---

## Run the frontend (Streamlit)

```bash
streamlit run frontend.py --server.port 8501 --server.address 0.0.0.0
```

Open the URL shown by Streamlit (typically `http://localhost:8501`).

---

## Configuration

The key runtime parameters are sent in the `ChatRequest` body:

- `prompt` (string, required)
- `max_think_tokens` (int, default: 15) — budget inside `<think>` before early exit
- `max_new_tokens` (int, default: 500) — max tokens for Phase 1 (thinking generation)
- `max_answer_tokens` (int, default: 200) — max tokens for Phase 2 (final answer)

---

## Notes / Troubleshooting

- **CUDA OOM**: reduce `max_new_tokens` or `max_think_tokens`, or run on a smaller model.
- **Model download time**: first startup may take a while due to HuggingFace weights/tokenizer download.
- If `<think>` tags are not produced by the model as expected, early-exit detection may not trigger.

---

## License

Add your project license here.

