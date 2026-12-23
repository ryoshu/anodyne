"""Minimal stdlib HTTP client for local Ollama chat completions."""

import json
from urllib.request import Request, urlopen

DEFAULT_ENDPOINT = "http://127.0.0.1:11434/api/chat"


def model_response(
    model,
    messages,
    response_format="json",
    *,
    num_predict=96,
    temperature=0,
    seed=42,
    think=False,
    timeout=120,
    endpoint=DEFAULT_ENDPOINT,
):
    request = Request(
        endpoint,
        data=json.dumps({
            "model": model,
            "messages": messages,
            "stream": False,
            "format": response_format,
            "think": think,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": num_predict,
            },
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)["message"]["content"]
