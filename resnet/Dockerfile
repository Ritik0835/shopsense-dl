FROM shopsense-base
COPY app.py resnet18.pt ./
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
