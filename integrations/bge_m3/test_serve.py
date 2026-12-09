from fastapi.testclient import TestClient

from integrations.bge_m3.serve import create_app


def test_embedding_contract_preserves_input_order_and_loads_once() -> None:
    calls = []
    loads = []

    def embed(texts: list[str]) -> tuple[list[list[float]], int]:
        calls.append(texts)
        return [[float(len(text)), 1.0] for text in texts], len(texts)

    def load():
        loads.append(True)
        return embed

    with TestClient(create_app(model_id="test", load=load)) as client:
        assert client.get("/health").json() == {"status": "ready", "model": "test"}
        response = client.post("/v1/embeddings", json={"model": "test", "input": ["long", "x"]})
        assert response.status_code == 200
        assert response.json()["data"] == [
            {"object": "embedding", "index": 0, "embedding": [4.0, 1.0]},
            {"object": "embedding", "index": 1, "embedding": [1.0, 1.0]},
        ]
        assert client.post("/v1/embeddings", json={"model": "test", "input": "one"}).is_success
        assert (
            client.post("/v1/embeddings", json={"model": "test", "input": [" "]}).status_code == 422
        )
        assert (
            client.post("/v1/embeddings", json={"model": "wrong", "input": "x"}).status_code == 404
        )

    assert loads == [True]
    assert calls == [["def warmup(): return True"], ["long", "x"], ["one"]]
