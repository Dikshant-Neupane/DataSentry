import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import pandas as pd
from jinja2 import Template

from datasentry.core.drift import DriftDetector
from datasentry.core.profiler import DataProfiler
from datasentry.core.validator import DataValidator
from datasentry.core.ml_anomaly import MLAnomalyDetector
from datasentry.core.reporter import HTML_TEMPLATE

app = FastAPI(
    title="DataSentry API",
    description="Backend API for DataSentry: All-in-One Data Quality, Profiling & ML Anomaly Detection Platform",
    version="0.1.0",
)

# Enable CORS for React Frontend (typically running on localhost:5173 or localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "DataSentry Unified Engine",
        "version": "0.1.0",
    }


def parse_upload(file_bytes: bytes, filename: Optional[str]) -> pd.DataFrame:
    """Parse a CSV or Parquet upload into a DataFrame."""
    extension = Path(filename).suffix.lower() if filename else ""
    if extension == ".csv":
        try:
            return pd.read_csv(io.BytesIO(file_bytes))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")
    if extension in {".parquet", ".pq"}:
        try:
            return pd.read_parquet(io.BytesIO(file_bytes))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse Parquet file: {str(e)}")
    raise HTTPException(
        status_code=400,
        detail=(
            f"Unsupported file format '{extension or 'none'}'. "
            "Please upload a CSV or Parquet file (.csv, .parquet, .pq)."
        ),
    )


def parse_csv_upload(file_bytes: bytes) -> pd.DataFrame:
    """Backward-compatible wrapper for CSV uploads."""
    return parse_upload(file_bytes, "upload.csv")


def validate_rules_structure(rules: Any) -> None:
    if not isinstance(rules, list):
        raise HTTPException(status_code=400, detail="Rules must be an array.")

    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise HTTPException(status_code=400, detail=f"Rule {index + 1} must be an object.")
        rule_type = rule.get("type")
        if not isinstance(rule_type, str) or not rule_type:
            raise HTTPException(status_code=400, detail=f"Rule {index + 1} must have a string type.")
        if rule_type in {"not_null", "range", "allowed_values", "regex"}:
            if not isinstance(rule.get("column"), str) or not rule["column"]:
                raise HTTPException(status_code=400, detail=f"Rule {index + 1} must have a column name.")
        if rule_type == "required_columns":
            columns = rule.get("columns")
            if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
                raise HTTPException(status_code=400, detail=f"Rule {index + 1} columns must be an array of strings.")
        if rule_type == "range":
            if any(rule.get(key) is not None and type(rule[key]) not in (int, float) for key in ("min", "max")):
                raise HTTPException(status_code=400, detail=f"Rule {index + 1} bounds must be numbers.")
        if rule_type == "allowed_values":
            values = rule.get("values")
            if not isinstance(values, list) or any(isinstance(value, (list, dict)) for value in values):
                raise HTTPException(status_code=400, detail=f"Rule {index + 1} values must be an array of scalars.")


@app.post("/api/profile")
async def profile_dataset(file: UploadFile = File(...)):
    """
    Upload a CSV or Parquet file and receive complete statistical and semantic profiling.
    """
    content = await file.read()
    df = parse_upload(content, file.filename)
    profiler = DataProfiler(df)
    report = profiler.run_profile()
    return report


@app.post("/api/validate")
async def validate_dataset(
    file: UploadFile = File(...),
    rules_json: Optional[str] = Form(None),
):
    """
    Upload a CSV or Parquet file and execute deterministic validation rules.
    """
    content = await file.read()
    df = parse_upload(content, file.filename)

    rules = []
    if rules_json:
        try:
            parsed = json.loads(rules_json)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid rules JSON: {str(e)}")

        if isinstance(parsed, list):
            rules = parsed
        elif isinstance(parsed, dict):
            rules = parsed.get("rules")
        else:
            raise HTTPException(
                status_code=400,
                detail="Rules JSON must be a JSON array or object.",
            )

    validate_rules_structure(rules)
    validator = DataValidator(df, rules)
    result = validator.validate()
    return result


@app.post("/api/anomalies")
async def detect_anomalies(
    file: UploadFile = File(...),
    contamination: float = Form(0.05),
    algorithm: str = Form("isolation_forest"),
    threshold: Optional[float] = Form(None),
):
    """
    Upload a CSV or Parquet file and detect multivariate tabular anomalies
    using Isolation Forest, LOF, Z-Score, or Modified Z-Score (MAD).
    """
    content = await file.read()
    df = parse_upload(content, file.filename)

    try:
        detector = MLAnomalyDetector(
            df,
            contamination=contamination,
            algorithm=algorithm,
            threshold=threshold,
        )
        result = detector.detect_anomalies()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return result


@app.post("/api/drift")
def detect_drift(
    reference_file: UploadFile,
    current_file: UploadFile,
    alpha: float = Form(0.05),
):
    """Compare shared numeric and categorical columns in two CSV or Parquet files for distribution drift."""
    reference = parse_upload(reference_file.file.read(), reference_file.filename)
    current = parse_upload(current_file.file.read(), current_file.filename)

    try:
        result = DriftDetector(reference, current, alpha=alpha).detect()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Drift statistics must be finite. Check both uploaded files for infinite or out-of-range values.",
        ) from exc


@app.post("/api/report/html", response_class=HTMLResponse)
async def generate_html(file: UploadFile = File(...)):
    """
    Upload a CSV or Parquet file and receive an interactive standalone HTML report.
    """
    content = await file.read()
    df = parse_upload(content, file.filename)
    profiler = DataProfiler(df)
    profile_data = profiler.run_profile()
    template = Template(HTML_TEMPLATE, autoescape=True)
    return template.render(profile=profile_data)
