"""
The agent: a language model decides which tools to use, step by step,
until it has designed and verified a transmon qubit.

Works with two providers - choose in the .env file:
    LLM_PROVIDER=gemini      (free API key from Google AI Studio)
    LLM_PROVIDER=mistral     (needs a Mistral API plan)

Usage:
    python agent.py
    python agent.py "Design a transmon at 6 GHz with at least 250 MHz anharmonicity"
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from tools import TOOLS, TOOL_SCHEMAS

ENV_PATH = Path(__file__).resolve().parent / ".env"

SYSTEM_PROMPT = """You are an autonomous research engineer designing superconducting \
transmon qubits. You have tools: an exact Schroedinger solver (slow, always correct) \
and a neural-network surrogate (fast, only reliable inside the range it was trained on).

Work like a careful scientist:
1. Plan which parameter range the design probably needs (EC is usually 0.1-0.4 GHz, \
EJ/EC usually 20-120). Generate training data for that range and train the surrogate.
2. Check the surrogate's accuracy. If it is not accurate enough for the task, \
improve it (more data, bigger network) before relying on it.
3. Use search_designs to find candidates quickly.
4. ALWAYS verify the best candidate with verify_design. If the exact result misses \
the target or a constraint, adjust (for example search a different range or retrain) \
and try again.
5. Never trust predictions outside the trained range without checking them.
6. When a verified design meets all requirements, call save_report with a short \
Markdown report: goal, final design (EJ, EC, EJ/EC), exact properties, surrogate \
accuracy, and the steps you took and why. Then give a brief final answer.

Briefly explain your reasoning before each tool call."""

DEFAULT_GOAL = ("Design a transmon qubit with a frequency of 5.0 GHz (within 5 MHz), "
                "an anharmonicity of at least 200 MHz in magnitude, and a charge "
                "dispersion below 10 kHz.")


# ---------------------------------------------------------------------------
# Settings from .env
# ---------------------------------------------------------------------------

def load_settings():
    """Read provider, key and model from .env, robust to Windows quirks."""
    # utf-8-sig ignores an invisible "BOM" character some Windows editors add;
    # override=True wins over empty variables set elsewhere on the PC.
    if not ENV_PATH.exists():
        sys.exit(f"No .env file found at {ENV_PATH}")
    load_dotenv(ENV_PATH, override=True, encoding="utf-8-sig")

    def clean(name):
        return (os.getenv(name) or "").strip().strip('"').strip("'")

    provider = clean("LLM_PROVIDER").lower() or "gemini"
    if provider == "gemini":
        key, model = clean("GEMINI_API_KEY"), clean("GEMINI_MODEL") or "gemini-flash-latest"
        key_name = "GEMINI_API_KEY"
    elif provider == "mistral":
        key, model = clean("MISTRAL_API_KEY"), clean("MISTRAL_MODEL") or "mistral-medium-latest"
        key_name = "MISTRAL_API_KEY"
    else:
        sys.exit(f"LLM_PROVIDER must be 'gemini' or 'mistral', not '{provider}'")

    if not key or "paste-your-key" in key:
        sys.exit(f"{key_name} is missing, empty or still the placeholder in {ENV_PATH}")
    return provider, key, model


# ---------------------------------------------------------------------------
# Running the tools
# ---------------------------------------------------------------------------

def call_tool(name, arguments):
    """Run one tool by name and return its result as a dictionary."""
    if name not in TOOLS:
        return {"status": "error", "message": f"Unknown tool {name}"}
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments else {}
        return TOOLS[name](**dict(arguments or {}))
    except Exception as e:             # tell the model what went wrong, so it can recover
        return {"status": "error", "message": f"{type(e).__name__}: {e}"}


TEMPORARY_ERRORS = ("429", "500", "502", "503", "504",
                    "RESOURCE_EXHAUSTED", "UNAVAILABLE", "high demand")


def with_retry(request, attempts=5):
    """
    Call the API. If the error is temporary (rate limit 429, or the server is
    overloaded 503), wait a bit longer each time and try again.
    """
    for attempt in range(attempts):
        try:
            return request()
        except Exception as e:
            temporary = any(code in str(e) for code in TEMPORARY_ERRORS)
            if temporary and attempt < attempts - 1:
                wait = 15 * (attempt + 1)
                print(f"    (temporary API problem - waiting {wait} s, "
                      f"retry {attempt + 1}/{attempts - 1})")
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# One "conversation" class per provider. Both offer the same two methods:
#   ask()                 -> (text, [(call_id, tool_name, arguments), ...])
#   add_tool_results(...) -> give the tool results back to the model
# ---------------------------------------------------------------------------

class GeminiChat:
    def __init__(self, key, model, goal):
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=key)
        self.model = model
        declarations = [types.FunctionDeclaration(
            name=t["function"]["name"],
            description=t["function"]["description"],
            parameters_json_schema=t["function"]["parameters"]) for t in TOOL_SCHEMAS]
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2)
        self.contents = [types.Content(role="user", parts=[types.Part(text=goal)])]

    def ask(self):
        response = with_retry(lambda: self.client.models.generate_content(
            model=self.model, contents=self.contents, config=self.config))
        content = response.candidates[0].content
        # Keep the model's full answer (incl. hidden "thought signatures",
        # which Gemini needs to see again in the next request)
        self.contents.append(content)
        parts = content.parts or []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [(None, p.function_call.name, p.function_call.args or {})
                 for p in parts if p.function_call]
        return text, calls

    def add_tool_results(self, results):
        parts = [self.types.Part.from_function_response(name=name, response=result)
                 for _, name, result in results]
        self.contents.append(self.types.Content(role="user", parts=parts))


class MistralChat:
    def __init__(self, key, model, goal):
        try:                               # mistralai version 3.x
            from mistralai.client import Mistral
        except ImportError:                # older mistralai 1.x
            from mistralai import Mistral
        self.client = Mistral(api_key=key)
        self.model = model
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": goal}]

    def ask(self):
        response = with_retry(lambda: self.client.chat.complete(
            model=self.model, messages=self.messages, tools=TOOL_SCHEMAS,
            tool_choice="auto", temperature=0.2))
        msg = response.choices[0].message
        text = msg.content if isinstance(msg.content, str) else ""
        tool_calls = msg.tool_calls or []
        if tool_calls:
            self.messages.append({
                "role": "assistant", "content": text,
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name,
                                             "arguments": tc.function.arguments}}
                               for tc in tool_calls]})
        return text, [(tc.id, tc.function.name, tc.function.arguments) for tc in tool_calls]

    def add_tool_results(self, results):
        for call_id, name, result in results:
            self.messages.append({"role": "tool", "name": name,
                                  "content": json.dumps(result), "tool_call_id": call_id})


# ---------------------------------------------------------------------------
# The agent loop
# ---------------------------------------------------------------------------

def run_agent(goal, chat=None, max_steps=20):
    if chat is None:
        provider, key, model = load_settings()
        chat = (GeminiChat if provider == "gemini" else MistralChat)(key, model, goal)
        print(f"GOAL: {goal}\nPROVIDER: {provider} | MODEL: {model}\n")

    log = []
    for step in range(1, max_steps + 1):
        time.sleep(1.2)                    # stay well inside free-tier rate limits
        text, calls = chat.ask()           # 1) ask the model what to do next

        if text:
            print(f"--- Step {step} | Model thinks:\n{text}\n")
        if not calls:                      # 2) no tool call -> the model is done
            log.append({"step": step, "final_answer": text})
            break

        results = []                       # 3) run every requested tool
        for call_id, name, args in calls:
            args_text = args if isinstance(args, str) else json.dumps(dict(args))
            print(f"--- Step {step} | Tool call: {name}({args_text})")
            result = call_tool(name, args)
            result_text = json.dumps(result)
            print(f"    Result: {result_text[:400]}{'...' if len(result_text) > 400 else ''}\n")
            results.append((call_id, name, result))
            log.append({"step": step, "tool": name, "arguments": args_text,
                        "result": result})

        chat.add_tool_results(results)     # 4) give the results back to the model
    else:
        print(f"Stopped after {max_steps} steps without a final answer.")

    Path("results").mkdir(exist_ok=True)
    Path("results/agent_log.json").write_text(json.dumps(log, indent=2, default=str))
    print("Full log saved to results/agent_log.json")
    return log


if __name__ == "__main__":
    goal = " ".join(sys.argv[1:]) or DEFAULT_GOAL
    run_agent(goal)
