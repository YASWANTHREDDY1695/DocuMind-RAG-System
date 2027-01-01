FROM python:3.11-slim
WORKDIR /app
COPY requirements-backend.txt .
# CPU-only PyTorch keeps the image several GB smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-backend.txt
COPY . .
CMD ["python", "main.py"]
