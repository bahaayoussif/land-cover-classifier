import io

from fastapi.testclient import TestClient

from app import sample
from app.main import app

client = TestClient(app)


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_classifies_each_sample_class():
    for label in sample.CLASSES:
        res = client.post("/api/classify", files={"file": ("t.png", _png(sample.make_tile(label, 99999)), "image/png")})
        assert res.status_code == 200 and res.json()["label"] == label


def test_scene_map_shape_and_shares():
    scene = client.get("/api/sample-scene").content
    body = client.post("/api/map", files={"file": ("scene.png", scene, "image/png")}).json()
    assert (body["rows"], body["cols"]) == (6, 8)
    assert len(body["grid"]) == 6 and len(body["grid"][0]) == 8
    assert abs(sum(s["percent"] for s in body["shares"]) - 100) < 1e-6
    assert all(cell == "SeaLake" for row in body["grid"] for cell in row[:2])


def test_scene_too_small():
    tiny = _png(sample.make_tile("Forest", 1).resize((20, 20)))
    assert client.post("/api/map", files={"file": ("t.png", tiny, "image/png")}).status_code == 422
