import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

from guard_ensemble.llm.catalog import MODEL_KEYS, Model, model_config

os.environ["VLLM_USE_FASTOKENS"] = "1"


if TYPE_CHECKING:
    from vllm import CompletionOutput


def _structured(schema: dict | None) -> dict:
    if schema is None:
        return {}
    from vllm.sampling_params import StructuredOutputsParams

    return {"structured_outputs": StructuredOutputsParams(json=schema)}


def serve(model: Model) -> None:
    proto = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    def send(msg: dict) -> None:
        proto.write(json.dumps(msg) + "\n")
        proto.flush()

    try:
        from vllm import LLM, SamplingParams

        if model not in MODEL_KEYS:
            raise ValueError(f"Unsupported model: {model}")

        spec = model_config(model)
        path = str(Path("/models") / model)
        llm = LLM(model=path, **spec.get("llm_kwargs", {}))
    except Exception:  # noqa: BLE001 -- any load failure is reported to the parent
        send({"ok": False, "error": traceback.format_exc()})
        return

    send({"ok": True, "ready": True})

    # The runner sets TQDM_DISABLE when streaming our stderr to a line-oriented
    # log driver, where a \r-driven progress bar collapses into one huge line.
    use_tqdm = not os.environ.get("TQDM_DISABLE")

    for line in sys.stdin:
        try:
            req = json.loads(line)
            sampling = dict(req["sampling"])
            schema = sampling.pop("json_schema", None)
            params = SamplingParams(**sampling, **_structured(schema))
            if req["mode"] == "chat":
                outs = llm.chat(
                    req["inputs"],
                    params,
                    use_tqdm=use_tqdm,  # progress bar goes to the log
                    chat_template_kwargs=req.get("chat_template_kwargs"),
                )
            elif req["mode"] == "generate":
                outs = llm.generate(req["inputs"], params, use_tqdm=use_tqdm)
            else:
                raise ValueError(f"unknown mode {req['mode']!r}")
            with_lp = req["sampling"].get("logprobs") is not None
            result = [[_completion(c, with_lp) for c in o.outputs] for o in outs]
            send({"ok": True, "result": result})
        except Exception:  # noqa: BLE001 -- report and keep serving; model stays loaded
            send({"ok": False, "error": traceback.format_exc()})


def _completion(c: CompletionOutput, with_logprobs: bool):
    """Text only, or text plus per-token {decoded_token: logprob} dicts."""
    if not with_logprobs:
        return c.text
    steps = []
    for step in c.logprobs or []:
        d: dict[str, float] = {}
        for tok_id, lp in step.items():
            key = lp.decoded_token if lp.decoded_token is not None else str(tok_id)
            prev = d.get(key)
            if prev is None:
                d[key] = lp.logprob
            else:
                hi, lo = max(prev, lp.logprob), min(prev, lp.logprob)
                d[key] = hi + math.log1p(math.exp(lo - hi))
        steps.append(d)
    return {"text": c.text, "logprobs": steps}


if __name__ == "__main__":
    model = sys.argv[1]
    if model not in MODEL_KEYS:
        raise ValueError(f"Unsupported model: {model}")
    serve(model)
