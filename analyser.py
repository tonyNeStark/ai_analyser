import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

def analyze_anything(reviews, category_hint="general"):
    """
    Performs Aspect-Based Sentiment Analysis by automatically 
    discovering relevant aspects from the text.
    """
  
    formatted_reviews = "\n".join([f"{i+1}. {r}" for i, r in enumerate(reviews)])

    prompt = f"""t a
    You are an expert Aspect-Based Sentiment Analysis (ABSA) system.

    INPUT CONTEXT:
    The following are user reviews related to: {category_hint}

    REVIEWS:
    {formatted_reviews}

    TASKS:

    1. ASPECT DISCOVERY
    - Extract the most important and recurring aspects mentioned across reviews.
    - Normalize aspect names (e.g., "price" instead of "pricing" or "cost").
    - Merge duplicates and closely related aspects into one canonical name.
    - Ignore trivial or one-off aspects unless they are strongly opinionated.

    2. SENTIMENT ANALYSIS
    - Assign ONE aggregate sentiment per aspect:
    - "Positive", "Negative", or "Neutral"
    - Rules:
    - Positive → majority positive opinions
    - Negative → majority negative opinions
    - Neutral → mixed or unclear sentiment

    3. MENTION COUNT
    - Count how many DISTINCT reviews mention each aspect (not total mentions).
    - Each review counts at most once per aspect.

    4. EXPLANATION
    - Provide a concise explanation summarizing WHY the sentiment was assigned.
    - Reference common patterns across reviews, not individual quotes.

    5. OUTPUT ORGANIZATION
    - Sort aspects by mention_count (descending).
    - Limit to the most relevant 5–8 aspects.

    6. SUMMARY & VERDICT
    - Provide a high-level summary of overall sentiment trends.
    - Give a clear recommendation:
    - "Buy/Watch/Visit"
    - "Consider"
    - "Avoid"

    7. TARGETING
    - Identify ideal target users.
    - Identify who should avoid it.

    OUTPUT FORMAT RULES:
    - Return ONLY valid JSON (no markdown, no extra text).
    - Do not include trailing commas.
    - Ensure all fields are present.

    RESPONSE SCHEMA:
    {{
    "detected_category": "string",
    "aspects": [
        {{
        "aspect_name": "string",
        "sentiment": "Positive" | "Negative" | "Neutral",
        "mention_count": integer,
        "explanation": "string"
        }}
    ],
    "overall_summary": "string",
    "final_verdict": {{
        "recommendation": "Buy/Watch/Visit" | "Avoid" | "Consider",
        "reason": "string"
    }},
    "target_audience": ["string"],
    "avoid_if": ["string"]
    }}
    """

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a precise JSON-only data analyst."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )

        raw_content = response.choices[0].message.content
        return json.loads(raw_content)

    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Example 1: A Restaurant 
    reviews_1 = [
        "The steak was overcooked, but the red wine selection was incredible.",
        "Waiters were very attentive. A bit pricey though.",
        "Loved the jazz music playing in the background. Very cozy."
    ]
    
    # Example 2: A Tech Device
    reviews_2 = [
        "The battery life is a joke, barely lasts 4 hours.",
        "The screen is the best I've ever seen on a laptop.",
        "Keyboard feels tactile and premium."
    ]

    print("--- Analyzing Restaurant ---")
    res1 = analyze_anything(reviews_1, "Restaurant")
    print(json.dumps(res1, indent=2))

    print("\n--- Analyzing Tech Device ---")
    res2 = analyze_anything(reviews_2, "Laptop")
    print(json.dumps(res2, indent=2)) 