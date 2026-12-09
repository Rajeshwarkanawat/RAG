from rag_app.ingestion import chunk_text

def test_chunk_text():
    text = "A" * 2500
    chunks = chunk_text(text)
    assert len(chunks) == 3
    assert len(chunks[0]) == 1000
    assert len(chunks[1]) == 1000
    assert len(chunks[2]) == 900


def test_empty_text():
    chunks = chunk_text("")
    assert chunks == []