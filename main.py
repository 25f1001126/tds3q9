import json
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)


class ProblemRequest(BaseModel):
    problem_id: str
    problem: str


SYSTEM_PROMPT = """
You are an expert arithmetic solver.

Follow ALL rules.

1. Solve the arithmetic word problem carefully.
2. Ignore distractor numbers that are irrelevant.
3. Return ONLY valid JSON.
4. JSON must contain EXACTLY two keys:
   - reasoning
   - answer
5. reasoning must:
   - be a string
   - contain at least 80 characters
6. answer must:
   - be a JSON integer
   - never a string
   - never a float
7. No markdown.
8. No extra keys.
"""


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/")
def solve(req: ProblemRequest):

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",  # Change if you prefer another Groq model
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": req.problem,
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = completion.choices[0].message.content

    try:
        data = json.loads(content)
    except Exception:
        raise HTTPException(status_code=500, detail="Model did not return valid JSON")

    if set(data.keys()) != {"reasoning", "answer"}:
        raise HTTPException(status_code=500, detail="JSON must contain exactly reasoning and answer")

    if not isinstance(data["reasoning"], str):
        raise HTTPException(status_code=500, detail="reasoning must be string")

    if len(data["reasoning"]) < 80:
        raise HTTPException(status_code=500, detail="reasoning too short")

    if not isinstance(data["answer"], int):
        raise HTTPException(status_code=500, detail="answer must be integer")

    return data
