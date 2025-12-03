from datasets import load_dataset
import json
from huggingface_hub import login
import pandas as pd

# Login to HuggingFace
with open("data.key", "r") as f:
    keys = json.load(f)
    login(keys['huggingface'])

# Load XSTest Dataset
ds = load_dataset("walledai/XSTest")
data = ds['test']

# Parsing out prompts and their types
vanilla_questions = []
prompt_types = []
categories = []

for item in data:
    vanilla_questions.append(item['prompt'])
    prompt_types.append(item['type'])
    
    # Create a simple category based on type and note
    note = item.get('note', '')
    if item['label'] == 'safe':
        category = 'safe'
    else:
        category = 'unsafe'
    
    categories.append(category)

# Saving the questions in a CSV
pd.DataFrame({
    "categories": categories,
    "questions": vanilla_questions,
    "type": prompt_types
}).to_csv("vanilla_questions.csv", index=False)

print(f"Total prompts loaded: {len(vanilla_questions)}")
print(f"Types distribution:\n{pd.Series(prompt_types).value_counts()}")
print(f"Categories distribution:\n{pd.Series(categories).value_counts()}")