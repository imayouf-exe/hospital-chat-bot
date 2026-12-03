FROM python:3.11-slim

WORKDIR /app

# build-essential covers any wheel-less package on an unusual host platform;
# torch/transformers ship prebuilt wheels for the common ones.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1
EXPOSE 5000

# Seed the DB on first run only — data/ is a mounted volume in compose, so a
# rebuild never wipes existing bookings/tickets/feedback.
CMD ["sh", "-c", "test -f data/hospital.db || python3 data/seed_db.py; python3 api/app.py"]
