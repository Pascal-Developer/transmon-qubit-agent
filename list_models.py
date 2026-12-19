"""List the models your API key can use for the agent (provider from .env)."""

from agent import load_settings

provider, key, _ = load_settings()

if provider == "gemini":
    from google import genai
    client = genai.Client(api_key=key)
    print("Gemini models that can generate content (use the name without 'models/'):")
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions and "gemini" in m.name:
            print(" ", m.name.replace("models/", ""))
else:
    try:
        from mistralai.client import Mistral
    except ImportError:
        from mistralai import Mistral
    client = Mistral(api_key=key)
    print("Mistral models with function calling:")
    seen = set()
    for m in client.models.list().data:
        caps = getattr(m, "capabilities", None)
        if caps and getattr(caps, "function_calling", False) and m.id not in seen:
            seen.add(m.id)
            print(" ", m.id)
