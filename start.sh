python -m uvicorn api.main:app \
  --host 0.0.0.0 \
  --port 22267 \
  --workers 1 \
  --log-level info \
  --no-access-log