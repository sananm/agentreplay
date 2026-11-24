import pytest

from agentreplay.blobs import BlobStore


def test_put_is_content_addressed_and_deduplicates(tmp_path):
    store = BlobStore(tmp_path)
    a, b = store.put(b"same payload"), store.put(b"same payload")
    assert a == b
    assert store.get(a) == b"same payload"


def test_get_rejects_a_ref_that_is_not_a_sha256_digest(tmp_path):
    # refs come from journals other people may share, so they must never become arbitrary paths
    with pytest.raises(ValueError, match="blob ref"):
        BlobStore(tmp_path).get("../../etc/passwd")
