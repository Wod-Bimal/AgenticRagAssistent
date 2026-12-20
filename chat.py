"""Week 1: CLI chatbot with streaming, chat history, JSON output and token usage.

Setup:
    pip install openai
    # Option A (free, local): install Ollama, then `ollama pull llama3.2`
    # Option B (hosted API): set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL
Run:
    python chat.py
Commands:
    /json <question>   answer as structured JSON
    /reset             clear history
    /quit              exit
"""
import json
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "llama3.2")
SYSTEM = "You are a helpful tutor for machine learning and generative AI. Be concise and accurate."

totals = {"prompt": 0, "completion": 0}


def record(usage):
    if usage:
        totals["prompt"] += usage.prompt_tokens
        totals["completion"] += usage.completion_tokens
        print(
            f"[tokens] this reply: {usage.prompt_tokens} in / {usage.completion_tokens} out"
            f" | session: {totals['prompt']} in / {totals['completion']} out"
        )


def chat_stream(messages, temperature=0.3):
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
    )
    text, usage = "", None
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            piece = chunk.choices[0].delta.content
            print(piece, end="", flush=True)
            text += piece
        if getattr(chunk, "usage", None):
            usage = chunk.usage
    print()
    record(usage)
    return text


def structured_answer(question):
    """Ask for JSON with a fixed shape, then parse and validate it."""
    prompt = (
        "Answer the question. Reply ONLY with JSON in this shape: "
        '{"answer": str, "key_terms": [str], "confidence": "low"|"medium"|"high"}'
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    record(resp.usage)
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return {"error": "model returned invalid JSON", "raw": resp.choices[0].message.content}


def main():
    history = [{"role": "system", "content": SYSTEM}]
    print(f"Model: {MODEL}. Type /quit to exit.\n")
    while True:
        user = input("you> ").strip()
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            history = history[:1]
            print("History cleared.")
            continue
        if user.startswith("/json "):
            print(json.dumps(structured_answer(user[6:]), indent=2))
            continue

        history.append({"role": "user", "content": user})
        print("bot> ", end="")
        reply = chat_stream(history)
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()