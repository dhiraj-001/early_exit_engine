import asyncio
import logging
import time
from contextlib import asynccontextmanager
from functools import partial
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StaticCache,
    StoppingCriteria,
    StoppingCriteriaList,
)

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("early-exit-engine")

# ─── Global state ─────────────────────────────────────────────────────────────

model = None
tokenizer = None
think_open_ids: list[int] = []   # token ids for "<think>"
executor = None                   # ThreadPoolExecutor for blocking calls


# ─── Stopping Criteria ────────────────────────────────────────────────────────

class ThinkBudgetWatcher(StoppingCriteria):
    """
    Stops generation once the model has spent `max_thinking_tokens` tokens
    inside a <think> block.

    Optimised: we never decode the full sequence on every step.
    Instead we track a simple integer counter and only look at the tail
    of the token stream when we need to detect the opening tag.
    """

    _TAIL_LEN = 8   # how many tail tokens we decode to detect "<think>"

    def __init__(self, tokenizer, max_thinking_tokens: int):
        self.tokenizer = tokenizer
        self.max_thinking_tokens = max_thinking_tokens

        self.started_thinking = False
        self.think_start_length = 0
        self.was_early_exit = False

    def reset(self):
        self.started_thinking = False
        self.think_start_length = 0
        self.was_early_exit = False

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs
    ) -> bool:
        if self.started_thinking:
            tokens_spent = len(input_ids[0]) - self.think_start_length
            if tokens_spent >= self.max_thinking_tokens:
                self.was_early_exit = True
                return True
            return False

        # Not yet inside <think> — decode only the last few tokens (O(1) work)
        tail_ids = input_ids[0][-self._TAIL_LEN:]
        tail_text = self.tokenizer.decode(tail_ids, skip_special_tokens=False)
        if "<think>" in tail_text:
            self.started_thinking = True
            self.think_start_length = len(input_ids[0])

        return False


# ─── Model loading ────────────────────────────────────────────────────────────

def _load_model_and_tokenizer():
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

    four_bit_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,   # bfloat16 — more stable on Ampere
    )

    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=four_bit_config,
        device_map="auto",
    )

    # torch.compile — one-time JIT cost, recurring throughput gain (~20-40%)
    try:
        mdl = torch.compile(mdl, mode="reduce-overhead")
        logger.info("torch.compile applied successfully.")
    except Exception as exc:
        logger.warning("torch.compile skipped: %s", exc)

    return tok, mdl


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer, executor

    logger.info("Loading model …")
    # Load on a thread so the event loop stays responsive during startup
    loop = asyncio.get_event_loop()
    tokenizer, model = await loop.run_in_executor(None, _load_model_and_tokenizer)
    logger.info("Model ready — API is accepting requests.")

    yield

    logger.info("Shutting down.")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(lifespan=lifespan, title="Early-Exit Engine API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response schemas ───────────────────────────────────────────────

class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User message")
    max_think_tokens: int = Field(
        default=15, ge=1, le=4096,
        description="Token budget for the <think> block",
    )
    max_answer_tokens: int = Field(
        default=200, ge=1, le=2048,
        description="Max tokens for the final answer after early exit",
    )
    max_new_tokens: int = Field(
        default=500, ge=1, le=4096,
        description="Max new tokens for Phase 1 (full generation path)",
    )


class ChatResponse(BaseModel):
    status: str
    thinking_tokens_used: str
    response: str
    latency_ms: float


# ─── Core generation (runs in a thread pool) ──────────────────────────────────

def _run_generation(request: ChatRequest) -> ChatResponse:
    """
    Synchronous generation logic — called via run_in_executor so it never
    blocks the FastAPI event loop.
    """
    t0 = time.perf_counter()
    device = model.device

    # Tokenise
    messages = [{"role": "user", "content": request.prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
        return_dict=True,
    )
    # Use model.device instead of hard-coded "cuda"
    inputs = {k: v.to(device) for k, v in inputs.items()}

    watcher = ThinkBudgetWatcher(tokenizer, max_thinking_tokens=request.max_think_tokens)

    # ── Phase 1: let the model think ─────────────────────────────────────────
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            stopping_criteria=StoppingCriteriaList([watcher]),
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    # ── Phase 2: forcibly close the <think> block and get an answer ──────────
    if watcher.was_early_exit:
        closing_text = "\n</think>\nFinal Answer: "
        closing_tokens = tokenizer(
            closing_text, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(device)

        new_inputs = torch.cat([output[0], closing_tokens[0]]).unsqueeze(0)
        attention_mask = torch.ones_like(new_inputs).to(device)

        with torch.no_grad():
            final_output = model.generate(
                new_inputs,
                attention_mask=attention_mask,
                max_new_tokens=request.max_answer_tokens,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        response_text = tokenizer.decode(final_output[0], skip_special_tokens=True)
        latency_ms = (time.perf_counter() - t0) * 1000

        return ChatResponse(
            status="early_exit_triggered",
            thinking_tokens_used=str(request.max_think_tokens),
            response=response_text,
            latency_ms=round(latency_ms, 2),
        )

    # ── Full thought path ─────────────────────────────────────────────────────
    response_text = tokenizer.decode(output[0], skip_special_tokens=True)
    latency_ms = (time.perf_counter() - t0) * 1000

    return ChatResponse(
        status="full_thought_completed",
        thinking_tokens_used="full",
        response=response_text,
        latency_ms=round(latency_ms, 2),
    )


# ─── Endpoint ─────────────────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    try:
        loop = asyncio.get_event_loop()
        # run_in_executor keeps the event loop free for concurrent HTTP requests
        response = await loop.run_in_executor(None, partial(_run_generation, request))
        return response

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        logger.error("CUDA OOM on prompt: %.80s …", request.prompt)
        raise HTTPException(
            status_code=507,
            detail="GPU out of memory. Try a shorter prompt or smaller token budget.",
        )
    except Exception as exc:
        logger.exception("Unexpected error during generation")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(model.device) if model else None,
    }


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")