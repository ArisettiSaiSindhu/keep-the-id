FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY keepid keepid
COPY service service
COPY models models
COPY tracker_config.json .
ENV JOBS_DIR=/jobs PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
