FROM shopsense-base
COPY model.py app.py meta.json rnn.pt lstm.pt ./
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
