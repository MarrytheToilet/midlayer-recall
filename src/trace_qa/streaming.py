"""Load local safetensors one tensor at a time to bound CPU staging memory."""

from pathlib import Path
from types import MethodType
from contextlib import ExitStack

from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from trace_qa.protocol import SYSTEM_PROMPT
from trace_qa.runtime import LocalRunner
from trace_qa.io import release_file_cache


def _checkpoint_linear_forward(module,inputs):
    """Expand original BF16 checkpoint values for each FP32 computation."""
    bias=None if module.bias is None else module.bias.float()
    return torch.nn.functional.linear(inputs,module.weight.float(),bias)


def load_streamed_model(path,device="cuda:0",dtype=torch.float32,linear_storage_before_layer=None,direct_io=False):
    root = Path(path)
    config = AutoConfig.from_pretrained(root,local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config,dtype=dtype,attn_implementation="eager")
    expected = set(model.state_dict())
    compact_modules={}
    if linear_storage_before_layer is not None:
        if dtype!=torch.float32:
            raise ValueError("Checkpoint storage mode requires FP32 computation")
        for name,module in model.named_modules():
            parts=name.split(".")
            if (isinstance(module,torch.nn.Linear) and len(parts)>3 and parts[:2]==["model","layers"]
                    and int(parts[2])<linear_storage_before_layer):
                compact_modules[name]=module
    compact_keys={f"{name}.{param}" for name,module in compact_modules.items()
                  for param in ("weight","bias") if getattr(module,param) is not None}
    loaded = set()
    for shard in sorted(root.glob("*.safetensors")):
        with ExitStack() as stack:
            if direct_io:
                from trace_qa.direct_io import DirectCheckpoint
                reader=stack.enter_context(DirectCheckpoint(shard))
                names=list(reader.info)
            else:
                reader=None
                with safe_open(shard,framework="pt",device="cpu") as handle:
                    names=list(handle.keys())
            for name in names:
                if name not in expected or name in loaded:
                    raise RuntimeError(f"Unexpected or duplicate weight: {name}")
                target_dtype=torch.bfloat16 if name in compact_keys else dtype
                if reader is not None:
                    tensor=reader.tensor(name,device)
                    if name in compact_keys and tensor.dtype!=torch.bfloat16:
                        raise ValueError("Compact storage only preserves an originally BF16 checkpoint")
                    if tensor.dtype!=target_dtype:
                        tensor=tensor.to(dtype=target_dtype)
                else:
                    with safe_open(shard,framework="pt",device="cpu") as handle:
                        original=handle.get_tensor(name)
                        if name in compact_keys and original.dtype!=torch.bfloat16:
                            raise ValueError("Compact storage only preserves an originally BF16 checkpoint")
                        tensor=original.to(device=device)
                        if tensor.dtype!=target_dtype:
                            tensor=tensor.to(dtype=target_dtype)
                        del original
                set_module_tensor_to_device(model,name,device,value=tensor,dtype=target_dtype,clear_cache=False)
                del tensor
                loaded.add(name)
                if torch.device(device).type=="cuda" and not direct_io:
                    release_file_cache(shard)
    model.tie_weights()
    if any(p.device.type=="meta" for p in model.parameters()):
        raise RuntimeError("Streamed checkpoint left an uninitialized parameter")
    model.to(device)
    for module in compact_modules.values():
        module.forward=MethodType(_checkpoint_linear_forward,module)
    model._streaming_transfer_policy="checkpoint dtype to device, then on-device compute-dtype conversion"
    model._streaming_io_policy="O_DIRECT through fixed1MiB aligned buffer; no mmap weight pages or buffered hash reads" if direct_io else "safetensors mmap per tensor and file-cache eviction advice"
    model._streaming_storage_policy={"linear_storage_before_layer":linear_storage_before_layer,
        "compact_linear_count":len(compact_modules),"compact_parameter_tensors":len(compact_keys),
        "resident_parameter_gib":sum(p.numel()*p.element_size() for p in model.parameters())/1024**3,
        "stored_dtype":"original BF16 for selected early linears; FP32 elsewhere" if compact_modules else "FP32",
        "computation_dtype":"FP32; compact weights expanded to FP32 for every linear call; no new quantization"}
    if (root / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(root,local_files_only=True)
    else:
        model.generation_config = GenerationConfig.from_model_config(config)
    return model.eval().requires_grad_(False)


class TemplateRunner(LocalRunner):
    def __init__(self,model,tokenizer,max_prompt_tokens=1024,thinking_disabled=False):
        super().__init__(model,tokenizer,max_prompt_tokens)
        self.thinking_disabled=thinking_disabled

    def prompt(self,question):
        if not self.thinking_disabled:
            return super().prompt(question)
        text = self.tokenizer.apply_chat_template(
            [{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":question}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids = self.tokenizer.encode(text,add_special_tokens=False)
        if not ids or len(ids)>self.max_prompt_tokens:
            raise ValueError("Prompt is outside the configured token budget")
        return text,ids


def load_streamed_runner(path,device="cuda:0",dtype=torch.float32,max_prompt_tokens=1024,thinking_disabled=False,linear_storage_before_layer=None,direct_io=False):
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)
    model = load_streamed_model(path,device,dtype,linear_storage_before_layer,direct_io)
    return TemplateRunner(model,tokenizer,max_prompt_tokens,thinking_disabled)
