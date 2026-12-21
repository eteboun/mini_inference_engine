import gc
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
REFERENCE_DIR = CACHE_HOME / "inference" / "references"
REFERENCE_DTYPE = torch.float16


def generate_references(
        model_id: str,
        requests: list[list[int]],
        eos_token_ids: list[int],
        max_new_tokens: int,
        *,
        revision: str | None = None,
) -> list[list[int]]:
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=REFERENCE_DTYPE, revision=revision
    ).to("cuda").eval()

    references = []
    with torch.inference_mode():
        for request in requests:
            input_ids = torch.tensor([request], device="cuda")
            output = model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                top_k=None,
                top_p=None,
                temperature=None,
                eos_token_id=eos_token_ids,
                pad_token_id=eos_token_ids[0],
            )
            references.append(output[0, len(request):].tolist())

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return references


def load_references(
        model_id: str,
        requests: list[list[int]],
        eos_token_ids: set[int],
        max_new_tokens: int,
        *,
        revision: str | None = None,
) -> list[list[int]]:
    eos = sorted(eos_token_ids)
    cache_inputs = [requests, eos, max_new_tokens]
    if revision is not None:
        cache_inputs.append(revision)

    key = hashlib.sha256(json.dumps(cache_inputs).encode()).hexdigest()[:16]
    path = REFERENCE_DIR / model_id.replace("/", "--") / f"{key}.json"

    if path.exists():
        with open(path) as f:
            return json.load(f)

    references = generate_references(
        model_id,
        requests,
        eos,
        max_new_tokens,
        revision=revision
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(references, f)

    return references
