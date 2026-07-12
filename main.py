import json
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

client = OpenAI()

app = FastAPI()

class ProblemRequest(BaseModel):
    problem_id: str
    problem: str


SYSTEM_PROMPT = """
You solve arithmetic word problems.

Rules:
- Ignore irrelevant distractor numbers.
- Solve carefully.
- Return ONLY valid JSON.
- JSON must contain EXACTLY two keys:
  - reasoning: string (at least 80 characters)
  - answer: integer
- answer must be a JSON integer, never a string or float.
"""


@app.post("/")
def solve(req: ProblemRequest):

    response = client.responses.create(
        model="gpt-5.5",
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": req.problem,
            },
        ],
    )

    text = response.output_text
    data = json.loads(text)

    # Validation
    assert set(data.keys()) == {"reasoning", "answer"}

    assert isinstance(data["reasoning"], str)
    assert len(data["reasoning"]) >= 80

    assert isinstance(data["answer"], int)

    return data
