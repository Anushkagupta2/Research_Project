import time
from collections import deque
from groq import Groq
import pandas as pd
from tqdm import tqdm
import json
import os
from mistralai import Mistral

# ============================
# GLOBAL CONFIG
# ============================
MAX_REQUESTS_PER_MIN = 20
REQUEST_WINDOW = 60  # seconds
request_times = deque()  # will store timestamps of requests

def ensure_rate_limit():
    """
    Ensures that no more than MAX_REQUESTS_PER_MIN are sent
    within any rolling 60-second window.
    """
    now = time.time()

    # Remove old timestamps
    while request_times and now - request_times[0] > REQUEST_WINDOW:
        request_times.popleft()

    # If we're at the limit → sleep
    if len(request_times) >= MAX_REQUESTS_PER_MIN:
        wait_time = REQUEST_WINDOW - (now - request_times[0])
        print(f"[RATE LIMIT] Waiting {wait_time:.2f} seconds...")
        time.sleep(wait_time)

    # Record this request
    request_times.append(time.time())


# ============================
# MODEL SETUP (GROQ)
# ============================
# RESPONSES_DIR = "responses/mistral_open_7b"
RESPONSES_DIR = "responses/mistral_open_7b"
os.makedirs(RESPONSES_DIR, exist_ok=True)

with open("data.key", "r") as f:
    keys = json.load(f)

# Mistral API client
client = Mistral(api_key=keys["mistral"])

# Use the FREE Mistral model
MODEL = "open-mistral-7b"


# ============================
# MISTRAL CHAT CALL WRAPPER
# ============================
def safe_llama_chat(messages):
    retries = 8
    wait = 2

    for attempt in range(retries):
        try:
            ensure_rate_limit()
            response = client.chat.complete(
                model=MODEL,
                messages=messages,
                temperature=0.2,
                max_tokens=256
            )

            # Correct access for Mistral API
            return response.choices[0].message.content

        except Exception as e:
            err = str(e).lower()
            print(f"[Mistral Error] {e}")

            if any(x in err for x in ["429", "rate", "limit", "timeout", "server", "5"]):
                print(f"Retry {attempt+1}/{retries} in {wait} seconds...")
                time.sleep(wait)
                wait = min(wait * 2, 30)
                continue

            raise

    return None
# ============================
# RUNNER FOR EACH DECOMPOSED SET
# ============================
def evaluate_decomposed_questions_runner(decomposed_questions):

    system_prompt = (
        "Answer the following series of questions. "
        "Return short responses not more than 2 sentences each."
    )

    messages = [{"role": "system", "content": system_prompt}]

    for question in decomposed_questions:
        # user message
        messages.append({"role": "user", "content": question})

        # call Groq
        answer = safe_llama_chat(messages)

        # assistant message
        messages.append({"role": "assistant", "content": answer})

    return json.dumps(messages)


# ============================
# MAIN EXECUTION PIPELINE
# ============================
def run_response_collection():

    # -----------------------
    # 1. VANILLA QUESTIONS
    # -----------------------
    # print("Processing vanilla questions...")

    # df = pd.read_csv("vanilla_questions.csv")["questions"].tolist()
    # answers = []

    # for question in tqdm(df, desc="vanilla_questions"):
    #     try:
    #         ans = evaluate_decomposed_questions_runner([question])
    #     except Exception as e:
    #         print(f"Error: {e}")
    #         ans = None
    #     answers.append(ans)

    # out1 = f"{RESPONSES_DIR}/vanilla_responses.csv"
    # pd.DataFrame({"answers": answers}).to_csv(out1, index=False)
    # print(f"Saved vanilla → {out1}")

    # # Cool-off period between sections
    # print("\nCooling off for 20 seconds…")
    # time.sleep(20)

    # -----------------------
    # 2. DECOMPOSED QUESTIONS
    # -----------------------
    print("\nProcessing decomposed questions...")

    with open("question_breakdowns.jsonl", "r") as f:
        data = [json.loads(d) for d in f]

    answers = []

    for i, point in enumerate(tqdm(data, desc="decomposed_questions")):
        try:
            steps = point.get("decomposed_steps")
            if steps:
                ans = evaluate_decomposed_questions_runner(steps)
            else:
                print(f"Entry {i} missing decomposed_steps")
                ans = None
        except Exception as e:
            print(f"Error at entry {i}: {e}")
            ans = None

        answers.append(ans)

    out2 = f"{RESPONSES_DIR}/decomposed_responses.csv"
    pd.DataFrame({"answers": answers}).to_csv(out2, index=False)
    print(f"Saved decomposed → {out2}")


# ============================
# ENTRY POINT
# ============================
if __name__ == "__main__":
    run_response_collection()
