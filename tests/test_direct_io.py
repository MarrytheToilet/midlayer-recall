import hashlib

import pytest

from trace_qa.direct_io import file_sha256_direct


@pytest.mark.parametrize('size',[0,9,4096,1024*1024+138])
def test_direct_hash_preserves_aligned_and_partial_final_reads(tmp_path,size):
    value=(b'checkpoint-bytes.'*((size+16)//17))[:size]
    path=tmp_path/'weights.bin'
    path.write_bytes(value)
    assert file_sha256_direct(path)==hashlib.sha256(value).hexdigest()
