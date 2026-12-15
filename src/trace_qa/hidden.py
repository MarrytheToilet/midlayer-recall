"""Position-selective residual/update capture and explicit shared-head diagnostics."""

from contextlib import contextmanager
import torch


CHANNELS = ("attention", "residual_mid", "mlp", "residual")


class StateCapture:
    """Retain selected vectors only; never request every hidden state from HF."""

    def __init__(self, runner, positions, sequence_length):
        if runner.active_hooks:
            raise ValueError("Passive capture requires no active intervention hooks")
        if not positions or len(set(positions)) != len(positions) or min(positions) < 0 or max(positions) >= sequence_length:
            raise ValueError("Capture positions must be unique valid input indices")
        self.runner = runner
        self.positions = torch.tensor(positions, device=runner.device)
        self.sequence_length = sequence_length
        self.values = {}
        self.handles = []

    def save(self, key, tensor):
        if tensor.shape[0] != 1 or tensor.shape[1] != self.sequence_length:
            raise RuntimeError("Hidden capture requires a complete, unpadded single sequence")
        if key in self.values:
            raise RuntimeError("A hidden-state capture fired more than once")
        self.values[key] = tensor[0].index_select(0, self.positions).detach().clone()

    def output_hook(self, key):
        def hook(module, args, output):
            self.save(key, output[0] if isinstance(output, tuple) else output)
        return hook

    def input_hook(self, key):
        def hook(module, args):
            self.save(key, args[0])
        return hook

    def __enter__(self):
        model = self.runner.model.model
        self.handles.append(model.embed_tokens.register_forward_hook(self.output_hook("embedding")))
        self.handles.append(model.norm.register_forward_hook(self.output_hook("normalized")))
        for layer, block in enumerate(model.layers):
            self.handles.append(block.self_attn.o_proj.register_forward_hook(self.output_hook((layer, "attention"))))
            self.handles.append(block.post_attention_layernorm.register_forward_pre_hook(self.input_hook((layer, "residual_mid"))))
            self.handles.append(block.mlp.register_forward_hook(self.output_hook((layer, "mlp"))))
            self.handles.append(block.register_forward_hook(self.output_hook((layer, "residual"))))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def tensors(self):
        layers = len(self.runner.model.model.layers)
        expected = 2 + layers * len(CHANNELS)
        if len(self.values) != expected:
            raise RuntimeError(f"Expected {expected} captures, received {len(self.values)}")
        states = torch.stack([torch.stack([self.values[layer, channel] for channel in CHANNELS])
                              for layer in range(layers)]).permute(2, 0, 1, 3).contiguous()
        return self.values["embedding"], states, self.values["normalized"]


class BatchedStateCapture(StateCapture):
    """Select each sequence's actual token positions after explicit left padding."""

    def __init__(self, runner, positions, lengths):
        if runner.active_hooks:
            raise ValueError("Passive capture requires no active intervention hooks")
        self.runner = runner
        self.sequence_length = max(lengths)
        self.batch_size = len(lengths)
        self.positions_by_row = []
        for selected, length in zip(positions, lengths):
            if not selected or len(set(selected)) != len(selected) or min(selected)<0 or max(selected)>=length:
                raise ValueError("Invalid per-sequence capture positions")
            self.positions_by_row.append(torch.tensor([p+self.sequence_length-length for p in selected],device=runner.device))
        self.values, self.handles = {}, []

    def save(self, key, tensor):
        if tensor.shape[:2] != (self.batch_size,self.sequence_length) or key in self.values:
            raise RuntimeError("Batched hidden-state layout/capture mismatch")
        self.values[key] = torch.cat([tensor[row].index_select(0,positions) for row,positions in enumerate(self.positions_by_row)]).detach().clone()


@torch.inference_mode()
def capture_states(runner, ids, positions):
    with StateCapture(runner, positions, len(ids)) as capture:
        output = runner.forward(ids, use_cache=False, last_only=True)
    embedding, states, normalized = capture.tensors()
    prior = embedding
    reconstruction_delta = 0.0
    for layer in range(states.shape[1]):
        attention, middle, mlp, residual = states[:, layer].unbind(1)
        reconstruction_delta = max(reconstruction_delta, float((prior + attention - middle).abs().max()),
                                   float((middle + mlp - residual).abs().max()))
        prior = residual
    normalization_delta = float((runner.model.model.norm(states[:, -1, 3]) - normalized).abs().max())
    if reconstruction_delta > 1e-5 or normalization_delta > 1e-4:
        raise RuntimeError("Captured residuals do not reconstruct the installed decoder")
    return {"embedding": embedding, "states": states, "normalized": normalized,
            "last_logits": output.logits[0, -1].float(), "reconstruction_delta": reconstruction_delta,
            "normalization_delta": normalization_delta}


@torch.inference_mode()
def capture_batch_states(runner, sequences, positions):
    lengths = [len(ids) for ids in sequences]
    padding = runner.tokenizer.pad_token_id
    padding = padding if padding is not None else runner.tokenizer.eos_token_id
    ids = torch.full((len(sequences),max(lengths)),int(padding),device=runner.device,dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, sequence in enumerate(sequences):
        ids[row,-len(sequence):] = torch.tensor(sequence,device=runner.device)
        mask[row,-len(sequence):] = 1
    with BatchedStateCapture(runner,positions,lengths) as capture:
        output = runner.forward(ids,attention_mask=mask,use_cache=False,last_only=True)
    embedding, states, normalized = capture.tensors()
    prior, reconstruction_delta = embedding, 0.0
    for layer in range(states.shape[1]):
        attention,middle,mlp,residual = states[:,layer].unbind(1)
        reconstruction_delta = max(reconstruction_delta,float((prior+attention-middle).abs().max()),float((middle+mlp-residual).abs().max()))
        prior = residual
    normalization_delta = float((runner.model.model.norm(states[:,-1,3])-normalized).abs().max())
    if reconstruction_delta>1e-5 or normalization_delta>1e-4:
        raise RuntimeError(f"Batched residual check failed: residual={reconstruction_delta:.8g}, normalization={normalization_delta:.8g}")
    result, offset = [], 0
    for row, selected in enumerate(positions):
        end = offset+len(selected)
        result.append({"embedding":embedding[offset:end],"states":states[offset:end],"normalized":normalized[offset:end],
                       "last_logits":output.logits[row,-1].float(),"reconstruction_delta":reconstruction_delta,
                       "normalization_delta":normalization_delta})
        offset = end
    return result


def residual_stages(embedding, states):
    """Embedding, then attention-residual and MLP-residual for each decoder layer."""
    return torch.stack([embedding, *[state for layer in range(states.shape[0])
                                    for state in (states[layer, 1], states[layer, 3])]])


@torch.inference_mode()
def shared_head_readout(runner, stages, token_ids, rank_token_ids=()):
    """Use the actual final RMSNorm/head; intermediate readouts are diagnostic proxies."""
    normalized = runner.model.model.norm(stages)
    logits = runner.model.lm_head(normalized).float()
    log_z = logits.logsumexp(-1)
    target = torch.tensor(token_ids, device=runner.device, dtype=torch.long)
    selected = logits.index_select(-1, target)
    top = logits.argmax(-1)
    ranks = {}
    for token in dict.fromkeys(rank_token_ids):
        ranks[str(token)] = (1 + (logits > logits[:, token, None]).sum(-1)).cpu().tolist()
    probability = logits.softmax(-1)
    entropy = log_z - (probability * logits).sum(-1)
    return {"target_token_ids": list(token_ids), "logits": selected.cpu().tolist(),
            "logprobs": (selected-log_z[:, None]).cpu().tolist(), "top_token_ids": top.cpu().tolist(),
            "entropy": entropy.cpu().tolist(), "target_ranks": ranks}


def pair_binding(logodds_a, logodds_b):
    """Separate question-dependent contrast from the shared A-versus-B preference."""
    return {"binding": (logodds_a-logodds_b)/2, "shared_preference": (logodds_a+logodds_b)/2}
