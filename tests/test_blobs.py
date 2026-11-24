import pytest

from agentreplay.blobs import BlobStore, CorruptBlob


def test_put_is_content_addressed_and_deduplicates(tmp_path):
    store = BlobStore(tmp_path)
    a, b = store.put(b"same payload"), store.put(b"same payload")
    assert a == b
    assert store.get(a) == b"same payload"


def test_get_rejects_a_ref_that_is_not_a_sha256_digest(tmp_path):
    # refs come from journals other people may share, so they must never become arbitrary paths
    with pytest.raises(ValueError, match="blob ref"):
        BlobStore(tmp_path).get("../../etc/passwd")


def test_get_refuses_a_blob_whose_content_no_longer_matches_its_ref(tmp_path):
    # a truncated or hand-edited blob must never be served as if it were the recording (spec §3a)
    store = BlobStore(tmp_path)
    ref = store.put(b"recorded response")
    (tmp_path / ref).write_bytes(b"recorded resp")
    with pytest.raises(CorruptBlob, match=ref):
        store.get(ref)
