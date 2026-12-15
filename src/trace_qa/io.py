import hashlib
import json
import os
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _release_cache_range(stream, offset=0, length=0):
    try:
        os.posix_fadvise(stream.fileno(), offset, length, os.POSIX_FADV_DONTNEED)
        return True
    except (AttributeError, OSError):
        return False


def release_file_cache(path, sync=False):
    """Advise eviction of clean file pages without changing the file contents."""
    with Path(path).open("rb") as stream:
        if sync:
            os.fsync(stream.fileno())
        return _release_cache_range(stream)


def file_sha256(path, release_cache=False, direct=False):
    if direct:
        from trace_qa.direct_io import file_sha256_direct
        return file_sha256_direct(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        offset = 0
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            if release_cache:
                _release_cache_range(stream, offset, len(chunk))
            offset += len(chunk)
    return digest.hexdigest()
