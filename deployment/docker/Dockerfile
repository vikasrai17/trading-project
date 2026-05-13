FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY deployment ./deployment

RUN pip install --no-cache-dir -e .

CMD ["streamlit", "run", "deployment/streamlit/app.py", "--server.address=0.0.0.0"]

