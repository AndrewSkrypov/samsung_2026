FROM python:3.13-slim
WORKDIR /app
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY service.py journal.py ./
VOLUME ["/app/runtime"]
CMD ["python", "-m", "uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8080"]
