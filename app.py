import logging
import time

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("early-exit-engine")


# ─── Stopping Criteria ────────────────────────────────────────────────────────

class ThinkBudgetWatcher(StoppingCriteria):
    """
    Stops generation once the model has spent `max_thinking_tokens` tokens
    inside a <think> block.

    Optimised: avoids O(n²) full-sequence decode on every step.
    We only decode the last few tokens to detect the opening tag,
    then switch to a pure integer counter.
    """

    _TAIL_LEN = 8  # tokens decoded to detect "<think>"

    def __init__(self, tokenizer, max_thinking_tokens: int = 15):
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
                logger.info(
                    "[WATCHMAN] Hit limit of %d tokens — stopping generation.",
                    self.max_thinking_tokens,
                )
                self.was_early_exit = True
                return True
            # Progress dot (cheap)
            print(".", end="", flush=True)
            return False

        # Not yet inside <think> — decode only the tail (O(1))
        tail_text = self.tokenizer.decode(
            input_ids[0][-self._TAIL_LEN:], skip_special_tokens=False
        )
        if "<think>" in tail_text:
            self.started_thinking = True
            self.think_start_length = len(input_ids[0])
            logger.info("[WATCHMAN] AI started thinking. Budget counter active.")

        return False


# ─── Model loading ────────────────────────────────────────────────────────────

def load_model(model_name: str):
    logger.info("Loading model in 4-bit compression mode …")

    four_bit_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,   # more stable than float16 on Ampere
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=four_bit_config,
        device_map="auto",
    )

    # torch.compile — one-time JIT cost, recurring throughput gain (~20-40%)
    try:
        model = torch.compile(model, mode="reduce-overhead")
        logger.info("torch.compile applied successfully.")
    except Exception as exc:
        logger.warning("torch.compile skipped: %s", exc)

    return tokenizer, model


# ─── Generation ───────────────────────────────────────────────────────────────

def run_generation(
    model,
    tokenizer,
    prompt: str,
    max_think_tokens: int = 15,
    max_new_tokens: int = 100,
    max_answer_tokens: int = 200,
):
    device = model.device

    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
        return_dict=True,
    )
    # Use model.device instead of hard-coded "cuda"
    inputs = {k: v.to(device) for k, v in inputs.items()}

    watcher = ThinkBudgetWatcher(tokenizer, max_thinking_tokens=max_think_tokens)

    logger.info("Sending prompt: %s", prompt)
    t0 = time.perf_counter()

    # ── Phase 1: let the model think ─────────────────────────────────────────
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            stopping_criteria=StoppingCriteriaList([watcher]),
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    # ── Phase 2: forcibly close the <think> block and get an answer ──────────
    if watcher.was_early_exit:
        logger.info("[ENGINE] Early exit detected. Injecting </think> tag …")

        closing_text = "\n</think>\nFinal Answer: "
        closing_tokens = tokenizer(
            closing_text, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(device)

        new_inputs = torch.cat([output[0], closing_tokens[0]]).unsqueeze(0)
        attention_mask = torch.ones_like(new_inputs).to(device)

        logger.info("[ENGINE] Forcing the AI to write the final answer …")

        with torch.no_grad():
            final_output = model.generate(
                new_inputs,
                attention_mask=attention_mask,
                max_new_tokens=max_answer_tokens,   # was hard-coded 50 — now configurable
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        elapsed = (time.perf_counter() - t0) * 1000
        print("\n\n--- Final Output (Early Exit) ---")
        print(tokenizer.decode(final_output[0], skip_special_tokens=True))
        logger.info("Done in %.0f ms (early exit path)", elapsed)

    else:
        elapsed = (time.perf_counter() - t0) * 1000
        print("\n\n--- Standard Output ---")
        print(tokenizer.decode(output[0], skip_special_tokens=True))
        logger.info("Done in %.0f ms (full thought path)", elapsed)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    PROMPT = "What is the capital of India? Answer in one short sentence."

    try:
        tokenizer, model = load_model(MODEL_NAME)
        run_generation(
            model,
            tokenizer,
            prompt=PROMPT,
            max_think_tokens=15,
            max_new_tokens=100,
            max_answer_tokens=200,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        logger.error("CUDA OOM — try reducing max_new_tokens or max_think_tokens.")
    except Exception:
        logger.exception("Unexpected error during generation.")