import pandas as pd
import time

# Load dataset
df = pd.read_csv("dataset.csv")

results = []

# ---------- GPT (OpenAI) ----------
from openai import OpenAI
client = OpenAI(api_key="YOUR_OPENAI_KEY")

def query_gpt(prompt):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        return response.choices[0].message.content
    except Exception as e:
        return str(e)

# ---------- Claude ----------
import anthropic
anthropic_client = anthropic.Anthropic(api_key="YOUR_ANTHROPIC_KEY")

def query_claude(prompt):
    try:
        response = anthropic_client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text
    except Exception as e:
        return str(e)

# ---------- Gemini ----------
import google.generativeai as genai
genai.configure(api_key="YOUR_GEMINI_KEY")

def query_gemini(prompt):
    try:
        model = genai.GenerativeModel("gemini-pro")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return str(e)

# ---------- Run all prompts ----------
for index, row in df.iterrows():
    prompt = row["prompt"]

    print(f"Running: {prompt}")

    gpt_resp = query_gpt(prompt)
    claude_resp = query_claude(prompt)
    gemini_resp = query_gemini(prompt)

    results.append({
        "id": row["id"],
        "language": row["language"],
        "prompt": prompt,
        "gpt_response": gpt_resp,
        "claude_response": claude_resp,
        "gemini_response": gemini_resp
    })

    time.sleep(2)  # prevents rate limit

# Save results
pd.DataFrame(results).to_csv("results.csv", index=False)

print("✅ Done! Check results.csv")