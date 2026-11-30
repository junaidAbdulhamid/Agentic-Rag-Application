import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Force a dummy OpenAI key for the test process. Environment variables take
# precedence over .env, so no test can accidentally make a paid API call
# with the real key. (Tests mock every OpenAI-backed function anyway.)
os.environ["OPENAI_API_KEY"] = "sk-test-dummy-key"

# Settings also require DATABASE_URL; fall back to the docker-compose
# defaults if neither the environment nor .env provides one.
if "DATABASE_URL" not in os.environ and not (ROOT / ".env").exists():
    os.environ["DATABASE_URL"] = (
        "postgresql+psycopg://raguser:ragpassword@localhost:5432/ragdb"
    )

# Settings resolve paths relative to the working directory.
os.chdir(ROOT)
