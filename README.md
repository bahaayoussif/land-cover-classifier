# Land Cover Classifier

**Portfolio role:** Data Scientist (geospatial)

Upload a satellite image. A single tile gets a land cover label; a larger scene is cut into 64-pixel tiles, each labelled, producing a land cover map and the share of each class.

Stack: Python, FastAPI, React (Vite).

## Run it

Backend (Python 3.10+):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (Node 18+), in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` calls to the backend on port 8000.
Interactive API docs are at http://localhost:8000/docs.

Tests:

```bash
cd backend && pytest
```

## Run it with Docker

```bash
docker compose up --build
```

Open http://localhost:8080 (API docs at http://localhost:8000/docs). The
Docker files were written carefully but could not be built in the environment
that produced this project, so treat the first build as a test.

## How it works

- `app/landcover.py`: colour and texture features, random forest, tile and scene classification.
- `app/main.py`: `POST /api/classify`, `POST /api/map`, `GET /api/sample-scene`.
- `app/sample.py`: synthetic tiles and a mosaic scene.

## Use real data

The project runs immediately on a small bundled sample. To switch to real data:

Download **EuroSAT** (RGB version): 27,000 Sentinel-2 tiles in ten class folders.

```bash
cd backend
python scripts/train.py --data-dir /path/to/EuroSAT/2750 --limit-per-class 1000
uvicorn app.main:app --reload
```

## What is real and what is not

- The bundled tiles are **synthetic textures** for four class names. Perfect accuracy on them is expected and meaningless.
- Hand-made features and a random forest will be clearly below CNN results on real EuroSAT. Report the cross-validated accuracy the trainer prints, then try a CNN.
- Scene tiles are classified independently; there is no smoothing between neighbours.
- To map a real city, export a Sentinel-2 true-colour image at 10 m resolution so tiles match EuroSAT's scale.
