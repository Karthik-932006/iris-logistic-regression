# Iris logistic regression

Production-style classification service for Fisher's iris dataset. A scikit-learn logistic regression is trained on the four measurements (sepal length, sepal width, petal length, petal width), exported as a JSON artifact, and served with FastAPI.

The artifact stores scaler statistics and coefficients. Nothing is pickled, so loading the model cannot execute arbitrary code, and a pull request can show exactly what changed in the model.

## Layout

```text
iris-logistic-regression/
├── app/
│   ├── main.py                 # application factory, exception handlers
│   ├── config.py               # IRIS_* settings
│   ├── logging_config.py       # console + rotating file logs
│   ├── exceptions.py           # typed errors and the JSON error envelope
│   ├── middleware.py           # request id and access log
│   ├── api/                    # schemas, dependencies, routes
│   ├── services/model_registry.py
│   └── ml/                     # data, train, evaluate, inference
├── scripts/train.py            # CLI entry point
├── tests/
├── models/iris_logreg.json     # created by training
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── .github/workflows/ci.yml
```

## What the service exposes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Process is up |
| GET | `/ready` | Model artifact is loaded |
| GET | `/v1/model` | Version, metrics, coefficients |
| POST | `/v1/predict` | One flower |
| POST | `/v1/predict/batch` | Up to 100 flowers |
| GET | `/docs` | OpenAPI UI |

Errors always look like this:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Request validation failed.",
    "request_id": "..."
  }
}
```

`/health` stays 200 even when the model file is missing. `/ready` and `/v1/predict` return `503` with code `model_not_ready` until training has produced the artifact. That split is what a container orchestrator expects: liveness versus readiness.

## 1. Run it locally

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Karthik-932006/iris-logistic-regression.git
cd iris-logistic-regression

python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt -r requirements-dev.txt
python -m scripts.train
pytest
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

`make install`, `make train`, `make test`, and `make run` do the same steps when `make` is available.

Open [http://localhost:8000/docs](http://localhost:8000/docs) and try a known setosa:

```bash
curl -s -X POST http://localhost:8000/v1/predict \
  -H 'content-type: application/json' \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Training writes `models/iris_logreg.json` and prints hold-out accuracy and macro F1. The split is stratified, 80/20, `random_state=42`. Expect accuracy at or above 0.90 on this dataset.

Optional local overrides live in `.env` (see `.env.example`). The process reads variables prefixed with `IRIS_`.

Logs go to stdout and to `logs/app.log` (rotating, 1 MB × 3). Set `IRIS_LOG_JSON=true` for one JSON object per line. Every response carries `x-request-id`. Send your own id in the `x-request-id` header if you already have one.

## 2. Build and run with Docker

Docker Desktop or the Docker engine, plus the Compose plugin.

The image trains the model while it builds, then drops privileges to a non-root `app` user. The container listens on port 8000 and fails its healthcheck until `/ready` succeeds.

```bash
docker build -t iris-logistic-api:1.0.0 .
docker run --rm -p 8000:8000 iris-logistic-api:1.0.0
```

Or, with Compose:

```bash
docker compose up --build
```

Stop Compose with `Ctrl+C`, then `docker compose down`.

Check the running container:

```bash
curl -s http://localhost:8000/ready
curl -s http://localhost:8000/health
```

The image does not include tests or a virtualenv. Runtime dependencies are only `requirements.txt`.

## 3. Push to GitHub

This repository is already published:

**https://github.com/Karthik-932006/iris-logistic-regression**

To push a new clone, or a fork, from your machine:

```bash
cd iris-logistic-regression
git init
git add .
git status
git commit -m "Add Iris logistic regression FastAPI pipeline"
git branch -M main
git remote add origin https://github.com/Karthik-932006/iris-logistic-regression.git
git push -u origin main
```

Create the empty GitHub repository first if you are pushing to a different name (GitHub → New repository, no README, no .gitignore — this project already has both).

```bash
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request to `main`:

1. Install, train, and `pytest` on Python 3.11.
2. `docker build` the image, which trains again inside the build.

Do not commit `.env`, `.venv`, or `logs/*.log`. `.gitignore` already excludes them. Do commit `models/iris_logreg.json` if you want `uvicorn` to start without a training step. The Docker build retrains either way.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `IRIS_ENV` | `development` | `production` turns on JSON logs |
| `IRIS_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `IRIS_LOG_JSON` | `false` | Force JSON logs |
| `IRIS_LOG_DIR` | `logs` | Rotating file directory |
| `IRIS_MODEL_PATH` | `models/iris_logreg.json` | Artifact to load |
| `IRIS_CORS_ORIGINS` | localhost 3000 and 8080 | Comma-separated origins |
| `IRIS_HOST` / `IRIS_PORT` | `0.0.0.0` / `8000` | Documented for the CLI; Docker sets the bind in `CMD` |

## Model

- Algorithm: multinomial logistic regression, L2, `C=1.0`, solver `lbfgs`
- Preprocessing: `StandardScaler` fit on the training split only
- Decision: softmax over class logits
- Classes: `setosa`, `versicolor`, `virginica`
- Metrics on the hold-out split are stored inside the artifact (`accuracy`, macro precision, recall, F1, confusion matrix)

Inference in `app/ml/inference.py` is checked against `Pipeline.predict_proba` at the end of training. If the exported numbers drift, training fails instead of writing a bad file.

## Tests

```bash
pytest
```

Covered: artifact accuracy floor, probability simplex, registry failures (missing, corrupt, invalid schema), prediction of setosa and virginica, batch scoring, the validation error envelope, and a process that stays alive when the model file is absent.
