import os
from dotenv import load_dotenv

load_dotenv()

def generate_quality_explanation(summary: dict) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return (
            "GenAI is not configured. This evidence summary is generated locally. "
            f"Dataset contains {summary['records']} records. "
            f"The most frequent recorded fault is {summary['top_fault']} "
            f"({summary['top_fault_count']} records). "
            f"The anomaly detector flagged {summary['anomaly_count']} records "
            f"({summary['anomaly_rate']:.1%}). "
            "These are descriptive patterns, not proof of root cause."
        )

    from google import genai
    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    prompt = f"""
You are a manufacturing quality analytics assistant.
Explain only the following aggregated evidence in clear, cautious language.
Do not invent causes, machine settings, measurements, or recommendations unsupported by the data.
Clearly distinguish correlation/patterns from confirmed root causes.
Mention that model predictions and anomaly flags require human validation.

Evidence:
{summary}

Return:
1. Key observations
2. What the model/anomaly flags mean
3. What a quality engineer should verify next
4. Limitations
"""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or "The AI service returned an empty response."
