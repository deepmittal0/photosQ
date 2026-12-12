FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir .
ENV PHOTOSQ_DB=/app/data/photosq.db
EXPOSE 8000
CMD ["photosq", "serve", "--host", "0.0.0.0"]
