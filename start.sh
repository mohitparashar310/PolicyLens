#!/bin/sh
# One image, two roles. POLICYLENS_ROLE decides what this container runs:
#   api (default)  the FastAPI backend
#   app            the Streamlit web app
# PORT is set by the host (Hugging Face Spaces uses the app_port from README.md); 8000/8501 locally.
set -e
if [ "${POLICYLENS_ROLE:-api}" = "app" ]; then
  exec streamlit run app.py --server.address 0.0.0.0 --server.port "${PORT:-8501}" \
       --server.headless true --browser.gatherUsageStats false
else
  exec uvicorn api:app --host 0.0.0.0 --port "${PORT:-8000}"
fi
