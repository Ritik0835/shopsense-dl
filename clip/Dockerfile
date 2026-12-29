FROM shopsense-base
RUN pip install --no-cache-dir "transformers>=4.50,<6"
COPY app.py catalog.json ./
COPY model/ ./model/
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
