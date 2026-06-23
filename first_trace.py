import os
from dotenv import load_dotenv
load_dotenv()

import mlflow
from openai import OpenAI

# Specify the tracking URI of MLflow server
mlflow.set_tracking_uri("http://localhost:5000")


# Set the experiment name for your application
mlflow.set_experiment("First Ever Tracking")

# Enable auto tracing for all openai API calls
mlflow.openai.autolog()

# Add LLM client
# client = OpenAI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# The trace of the following is sent to the MLflow server:
client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {'role': 'system', 'content': "You are a helpful weather assistant"},
        {'role': 'user', 'content': "What is the capital of India?"},
    ],
)
