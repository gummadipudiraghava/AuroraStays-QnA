FROM python:3.11-slim

WORKDIR /app

COPY . .

# Install CPU-only PyTorch first to keep the image compact
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install backend dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download and cache the fine-tuned embedding model inside the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('HarishMaths/Hotel-Policy-Embedding')"

ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1
ENV USE_TF=0
ENV USE_TORCH=1

EXPOSE 7860

CMD ["gunicorn", "-w", "1", "--timeout", "120", "-b", "0.0.0.0:7860", "app:app"]
