import os
import time
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# The two models we want to compare
MODELS_TO_TEST = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile"
]

# A set of challenging pandas/data analysis questions
TEST_PROMPTS = [
    {
        "id": "Q1",
        "name": "Basic Null Handling",
        "prompt": "Write a python function `def run(df):` that drops rows where 'Age' or 'Salary' is NaN, then returns the average Salary.",
        "eval_logic": lambda code, df: "dropna(subset=['Age', 'Salary'])" in code or "dropna(subset=[\"Age\", \"Salary\"])" in code
    },
    {
        "id": "Q2",
        "name": "Groupby and Aggregate",
        "prompt": "Write a python function `def run(df):` that groups by 'Department', calculates the mean 'Salary' and max 'Tenure', and returns the resulting dataframe.",
        "eval_logic": lambda code, df: "groupby('Department')" in code and "agg(" in code and "'mean'" in code and "'max'" in code
    },
    {
        "id": "Q3",
        "name": "Complex Condition",
        "prompt": "Write a python function `def run(df):` that filters the dataframe for people whose Age is greater than 30 and Salary is less than 50000. Return the count of such people.",
        "eval_logic": lambda code, df: "(df['Age'] > 30)" in code and "(df['Salary'] < 50000)" in code
    }
]

def run_evaluation():
    print("="*50)
    print("🤖 Model Performance Benchmark 🤖")
    print("="*50)
    
    results = {model: {"passed": 0, "failed": 0, "total_time": 0.0} for model in MODELS_TO_TEST}
    
    # Dummy dataframe just in case
    dummy_df = pd.DataFrame()
    
    for prompt_data in TEST_PROMPTS:
        print(f"\n--- Testing: {prompt_data['name']} ---")
        
        for model in MODELS_TO_TEST:
            print(f"  Model: {model}...", end="", flush=True)
            
            start_time = time.time()
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are an expert pandas developer. Return ONLY python code."},
                        {"role": "user", "content": prompt_data["prompt"]}
                    ],
                    temperature=0,
                    max_tokens=500,
                )
                generated_code = response.choices[0].message.content
                elapsed = time.time() - start_time
                results[model]["total_time"] += elapsed
                
                # Very basic evaluation 
                passed = prompt_data["eval_logic"](generated_code, dummy_df)
                
                if passed:
                    print(f" ✅ PASS ({elapsed:.2f}s)")
                    results[model]["passed"] += 1
                else:
                    print(f" ❌ FAIL ({elapsed:.2f}s)")
                    results[model]["failed"] += 1
                    
            except Exception as e:
                print(f" ⚠️ ERROR: {e}")
                results[model]["failed"] += 1

    print("\n" + "="*50)
    print("🏆 Benchmark Results 🏆")
    print("="*50)
    for model, stats in results.items():
        total = stats["passed"] + stats["failed"]
        accuracy = (stats["passed"] / total) * 100 if total > 0 else 0
        avg_time = stats["total_time"] / total if total > 0 else 0
        print(f"{model}:")
        print(f"  - Accuracy: {accuracy:.1f}% ({stats['passed']}/{total} passed)")
        print(f"  - Avg Time: {avg_time:.2f}s per query")
        print("-" * 50)

if __name__ == "__main__":
    run_evaluation()
