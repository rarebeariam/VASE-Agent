FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y build-essential git

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install -e .

EXPOSE 5000

CMD ["python", "backend/server.py"]
