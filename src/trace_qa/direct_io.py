"""Read immutable checkpoint bytes through one aligned buffer, bypassing page cache."""

import hashlib
import json
import mmap
import os
from pathlib import Path


class DirectReader:
    def __init__(self,path,buffer_bytes=1024*1024):
        if buffer_bytes%4096:
            raise ValueError("Direct I/O buffer must be page aligned")
        self.path=Path(path)
        self.fd=os.open(path,os.O_RDONLY|os.O_DIRECT)
        self.buffer=mmap.mmap(-1,buffer_bytes)
        self.capacity=buffer_bytes

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.buffer.close()
        os.close(self.fd)

    def read(self,aligned_offset):
        if aligned_offset%4096:
            raise ValueError("Direct read offset must be page aligned")
        return os.preadv(self.fd,[self.buffer],aligned_offset)


def file_sha256_direct(path):
    digest=hashlib.sha256()
    with DirectReader(path) as reader:
        offset=0
        while True:
            count=reader.read(offset)
            if not count:
                break
            view=memoryview(reader.buffer)
            digest.update(view[:count])
            view.release()
            if count<reader.capacity:
                break
            offset+=count
    return digest.hexdigest()


class DirectCheckpoint(DirectReader):
    def __init__(self,path):
        super().__init__(path)
        with Path(path).open("rb") as stream:
            length=int.from_bytes(stream.read(8),"little")
            self.info=json.loads(stream.read(length))
        self.data_start=8+length
        self.info.pop("__metadata__",None)

    def tensor(self,name,device):
        import torch
        info=self.info[name]
        dtypes={"BF16":torch.bfloat16,"F32":torch.float32,"F16":torch.float16,
                "I64":torch.int64,"I32":torch.int32,"I16":torch.int16,"I8":torch.int8,"U8":torch.uint8,"BOOL":torch.bool}
        dtype=dtypes[info["dtype"]]
        result=torch.empty(info["shape"],device=device,dtype=dtype)
        flat=result.flatten()
        start,end=info["data_offsets"]
        expected=flat.numel()*flat.element_size()
        assert end-start==expected
        position=self.data_start+start
        remaining=expected
        index=0
        while remaining:
            aligned=position-position%4096
            prefix=position-aligned
            count=self.read(aligned)
            take=min(remaining,count-prefix)
            assert take>0 and take%flat.element_size()==0
            source=torch.frombuffer(self.buffer,dtype=dtype,count=take//flat.element_size(),offset=prefix)
            flat[index:index+source.numel()].copy_(source)
            index+=source.numel()
            del source
            remaining-=take
            position+=take
        return result
