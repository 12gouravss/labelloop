FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/hf-cache
WORKDIR /srv
ARG WITH_SAM2=1
COPY model_service/requirements-base.txt model_service/requirements-sam2.txt ./
RUN pip install --no-cache-dir -r requirements-base.txt \
 && if [ "$WITH_SAM2" = "1" ]; then pip install --no-cache-dir -r requirements-sam2.txt; fi
COPY model_service/app ./app
EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
