import hashlib
import os

from trace_qa.io import file_sha256,release_file_cache


def test_cache_advice_preserves_hash_and_file(tmp_path,monkeypatch):
    data=b"abc123"*400000
    path=tmp_path / "weights.bin"
    path.write_bytes(data)
    calls=[]
    monkeypatch.setattr(os,"posix_fadvise",lambda fd,offset,length,advice:calls.append((offset,length)))
    expected=hashlib.sha256(data).hexdigest()
    assert file_sha256(path)==expected and not calls
    assert file_sha256(path,release_cache=True)==expected
    assert len(calls)==3 and calls[0]==(0,1024*1024)
    assert release_file_cache(path)
    assert path.read_bytes()==data


def test_unsupported_cache_advice_keeps_hash_correct(tmp_path,monkeypatch):
    path=tmp_path / "data.bin"
    path.write_bytes(b"stable")
    def unsupported(*args):
        raise OSError("unsupported filesystem")
    monkeypatch.setattr(os,"posix_fadvise",unsupported)
    assert not release_file_cache(path)
    assert file_sha256(path,release_cache=True)==hashlib.sha256(b"stable").hexdigest()


def test_artifact_sync_precedes_eviction(tmp_path,monkeypatch):
    path=tmp_path / "state.bin"
    path.write_bytes(b"fresh state")
    calls=[]
    monkeypatch.setattr(os,"fsync",lambda fd:calls.append("sync"))
    monkeypatch.setattr(os,"posix_fadvise",lambda *args:calls.append("evict"))
    assert release_file_cache(path,sync=True)
    assert calls==["sync","evict"] and path.read_bytes()==b"fresh state"
