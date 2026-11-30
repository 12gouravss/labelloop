FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/hf-cache
WORKDIR /srv
ARG WITH_SAM2=1
COPY model_service/requirements-base.txt model_service/requirements-sam2.txt ./
# CPU build of PyTorch (~200 MB instead of ~2.5 GB with CUDA libraries); falls back to the default wheel if the CPU
# index is unreachable. GPU users run the model service natively (see README).
RUN pip install --no-cache-dir -r requirements-base.txt \
 && if [ "$WITH_SAM2" = "1" ]; then \
      (pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision || true) \
      && pip install --no-cache-dir -r requirements-sam2.txt; \
    fi
COPY model_service/app ./app
EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
