import os
from pathlib import Path
import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"), override=True)

url = "https://openrouter.ai/api/alpha/decisions"

payload = {
    "model": "typesafe/jev-1.13",
    "questions": {
        "is_bug": {
            "criteria": {
                "false": "The customer is asking a question or requesting a feature.",
                "true": "The customer describes broken or unexpected product behavior."
            },
            "instructions": "Is the customer reporting a software defect?",
            "type": "noul"
        },
        "team": {
            "criteria": {
                "account": "Login, permissions, or profile issues.",
                "frontend": "Rendering, layout, or browser compatibility issues.",
                "payments": "Checkout, billing, or payment processing issues."
            },
            "instructions": "Which team should own this ticket?",
            "type": "choice"
        },
        "urgency": {
            "criteria": ["Can wait for the next release", "Should be fixed this week", "Blocking revenue right now"],
            "instructions": "How urgent is this ticket?",
            "type": "score"
        }
    },
    "state": {
        "customer_tier": "enterprise",
        "ticket": "My checkout page shows a blank screen after I click Pay. I have tried two browsers."
    }
}
api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

response = httpx.post(url, json=payload, headers=headers, timeout=30)

print("HTTP:", response.status_code)
print(response.text)