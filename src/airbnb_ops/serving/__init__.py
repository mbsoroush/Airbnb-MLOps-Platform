"""Model serving (stage 6): a FastAPI service in front of the selected model.

Everything with behaviour lives in framework-free modules (contract, bundle, service,
predictor, smoke); only schemas.py and app.py import FastAPI / Pydantic, and only
mlflow_source.py imports MLflow (lazily).
"""
