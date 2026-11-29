import pytest
from fastapi.testclient import TestClient

from xe_forge_ui import events
from xe_forge_ui.app import create_app


@pytest.fixture
def client(settings, monkeypatch):
    monkeypatch.setattr("xe_forge_ui.launch.slurm.available", lambda *a: False)
    return TestClient(create_app(settings))


def test_runs_kernels_detail(client):
    rs = client.get("/api/runs").json()
    assert len(rs) == 1 and rs[0]["best"]["speedup"] == 1.16
    rid = rs[0]["id"]
    d = client.get(f"/api/runs/{rid}").json()
    assert d["trees"][0]["best_trial"] == "t3"
    src = client.get(f"/api/runs/{rid}/source", params={"kernel": "deepseek_decode",
                                                        "trial": "t3"}).json()
    assert src["text"].startswith("// t3")
    assert client.get(f"/api/runs/{rid}/file", params={"path": "../../x"}).status_code == 404
    assert client.get("/api/runs/bm9wZQ").status_code == 404
    names = [k["name"] for k in client.get("/api/kernels").json()]
    assert "deepseek_decode" in names and "rms_norm" in names


def test_events_stream_ends_for_finished_run(client, monkeypatch):
    monkeypatch.setattr(events, "POLL_S", 0.01)
    rid = client.get("/api/runs").json()[0]["id"]
    with client.stream("GET", f"/api/runs/{rid}/events") as r:
        body = "".join(r.iter_text())
    assert "event: session" in body and "event: state" in body and "event: end" in body


def test_spec_and_template_endpoints(client):
    r = client.post("/api/specs/validate", json={"yaml": "inputs: {X: {shape: [N], dtype: "
                                                         "float32}}\nci: [{params: [X]}]\n"})
    assert not r.json()["ok"]  # dims.N missing
    out = client.post("/api/templates/triton-rmsnorm/render", json={"params": {"HIDDEN": 512}})
    assert out.status_code == 200 and out.json()["spec_check"]["ok"]
    assert client.post("/api/templates/nope/render", json={}).status_code == 404


def test_launch_and_save_as_template(client, settings):
    import time

    job = {"kernel_name": "rms_norm", "mode": "code", "kernel_code": "x = 1\n",
           "dsl": "triton", "launcher": "local"}
    assert client.post("/api/runs/preview", json=job).json()["errors"] == []
    created = client.post("/api/runs", json=job)
    assert created.status_code == 200, created.text
    rid = created.json()["id"]
    for _ in range(200):
        if client.get(f"/api/runs/{rid}").json()["status"] == "finished":
            break
        time.sleep(0.1)
    assert client.get(f"/api/runs/{rid}").json()["status"] == "finished"
    bad = client.post("/api/runs", json={**job, "kernel_name": "no spaces allowed"})
    assert bad.status_code == 400


def test_settings_roundtrip(client):
    s = client.get("/api/settings").json()
    s["targets"]["local"]["devices"] = [0, 1]
    assert client.put("/api/settings", json=s).json()["targets"]["local"]["devices"] == [0, 1]
    assert client.get("/api/settings").json()["targets"]["local"]["devices"] == [0, 1]
