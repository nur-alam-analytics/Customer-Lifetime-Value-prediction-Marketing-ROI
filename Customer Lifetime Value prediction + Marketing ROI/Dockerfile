# Dockerfile
#
# WHY THIS EXISTS: packages the client-facing dashboard so it runs
# identically anywhere -- important for a consulting deliverable a client
# might run on their own infrastructure, not just your laptop.

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY results/ ./results/

EXPOSE 8501

CMD ["streamlit", "run", "src/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
