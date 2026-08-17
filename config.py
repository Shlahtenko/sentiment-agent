import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")

EN_SENTIMENT_MODEL_PATH = os.getenv("EN_SENTIMENT_MODEL_PATH", "./models/en_sentiment")
UA_SENTIMENT_MODEL_PATH = os.getenv("UA_SENTIMENT_MODEL_PATH", "./models/ua_sentiment")

STUDENT_PROFILE_PATH = os.getenv("STUDENT_PROFILE_PATH", "./data/student_biography.pdf")
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "./data/faiss_index")

if not OPENAI_API_KEY:
    raise EnvironmentError(
        "OPENAI_API_KEY not found. Create a .env file based on .env.example "
        "and specify your OpenAI API key there."
    )
