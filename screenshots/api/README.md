# Swagger screenshots (stage 6)

Take these yourself with the real model loaded, once the API shows `model_loaded: true` at
`/health`. No credentials are visible in any of them (the API has none; do not show a `.env`).

1. `01_docs_all_endpoints.png`: the `/docs` page showing all five endpoints.
2. `02_predict_schema.png`: `POST /predict` expanded, showing the request schema.
3. `03_predict_success.png`: a successful `POST /predict` response (use the example body).
4. `04_predict_validation_error.png`: a failed request, for example the leakage field
   (`api_examples/bad_request_leakage_field.json`) or a missing `listing_price`.
5. `05_batch_predict_success.png`: a successful `POST /predict-batch` response.
6. `06_model_info.png`: a successful `GET /model-info` response.

Start the API with `make api` (local, Swagger at http://127.0.0.1:8000/docs) or `make api-up`
(Docker, http://localhost:8000/docs). `make api-smoke` checks the same requests from the command
line before you take the screenshots.
