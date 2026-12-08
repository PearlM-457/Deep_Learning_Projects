# Hugging Face Spaces (Docker SDK) image. Free CPU Space, port 7860.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

# CPU-only PyTorch (much smaller than the default CUDA build), then the rest
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY --chown=user uzlaw ./uzlaw
COPY --chown=user app.py .
COPY --chown=user data/processed ./data/processed
COPY --chown=user index ./index

# The model is read from index/model.txt (a Hugging Face model id), so no setting is needed here.
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
