"""Explicit single-example decoding and position-scoped component hooks."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trace_qa.protocol import SYSTEM_PROMPT, likelihood_summary


@dataclass
class Generation:
    answer_token_ids: list
    token_logprobs: list
    stop_reason: str
    eos_token_id: int | None = None
    eos_logprob: float | None = None

    def asdict(self):
        return {**asdict(self), **likelihood_summary(self.token_logprobs)}


class CueHook:
    """The runner supplies effective position IDs and a padding validity mask.

    The component is selected by actual module objects, not guessed name strings.
    Each batch row is eligible exactly once during the hook's lifetime.
    """

    def __init__(self, module, cue_positions, mode="identity"):
        if mode not in ("noop", "identity", "zero"):
            raise ValueError(mode)
        self.cue_positions = list(cue_positions)
        self.mode = mode
        self.positions = self.valid = None
        self.events, self.fired = [], set()
        self.calls = 0
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        self.calls += 1
        tensor = output[0] if isinstance(output, tuple) else output
        if self.positions is None or tensor.shape[:2] != self.positions.shape:
            raise RuntimeError("Hook position layout does not match component output")
        changed = None
        for row, cue in enumerate(self.cue_positions):
            if row in self.fired:
                continue
            indices = ((self.positions[row] == cue) & self.valid[row]).nonzero().flatten()
            if len(indices) > 1:
                raise RuntimeError("Multiple valid tokens have the same cue position")
            if not len(indices):
                continue
            local = int(indices[0])
            self.fired.add(row)
            self.events.append({"row": row, "local_index": local, "position": cue, "call": self.calls})
            if self.mode != "noop":
                if changed is None:
                    changed = tensor.clone()
                changed[row, local] = tensor[row, local].clone() if self.mode == "identity" else 0
        if changed is None:
            return output
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    def close(self):
        self.handle.remove()


class LocalRunner:
    def __init__(self, model, tokenizer, max_prompt_tokens=1024):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.max_prompt_tokens = max_prompt_tokens
        self.active_hooks = []
        eos = model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}

    @classmethod
    def load(cls, path, device="cpu", max_prompt_tokens=1024, dtype=torch.bfloat16):
        # Transformers 5 loads tensors concurrently by default; keep staging bounded.
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=dtype,
            attn_implementation="eager", device_map={"": device}, low_cpu_mem_usage=True,
        )
        return cls(model, tokenizer, max_prompt_tokens)

    def prompt(self, question):
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids or len(ids) > self.max_prompt_tokens:
            raise ValueError(f"Prompt length {len(ids)} is outside 1..{self.max_prompt_tokens}; no truncation")
        return text, ids

    def canonical_tokens(self, prompt_text, prompt_ids, canonical_answer):
        ids = self.tokenizer.encode(prompt_text + canonical_answer, add_special_tokens=False)
        if ids[:len(prompt_ids)] != prompt_ids:
            return {"prefix_stable": False, "answer_token_ids": [], "cue_token_id": None}
        answer = ids[len(prompt_ids):]
        return {"prefix_stable": True, "answer_token_ids": answer, "cue_token_id": answer[0] if answer else None}

    def component(self, layer, kind):
        block = self.model.model.layers[layer]
        if kind == "mlp":
            return block.mlp
        if kind == "attention":
            return block.self_attn
        raise ValueError(kind)

    @contextmanager
    def cue_hook(self, layer, kind, positions, mode="identity"):
        hook = CueHook(self.component(layer, kind), positions, mode)
        self.active_hooks.append(hook)
        try:
            yield hook
        finally:
            self.active_hooks.remove(hook)
            hook.close()

    @torch.inference_mode()
    def forward(self, ids, past=None, attention_mask=None, last_only=False, use_cache=True):
        if not isinstance(ids, torch.Tensor):
            ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        length = ids.shape[1]
        previous = past.get_seq_length() if past is not None else 0
        if attention_mask is None:
            attention_mask = torch.ones((ids.shape[0], previous + length), dtype=torch.long, device=self.device)
        positions = attention_mask.long().cumsum(-1) - 1
        positions.masked_fill_(attention_mask == 0, 0)
        positions = positions[:, -length:]
        for hook in self.active_hooks:
            hook.positions = positions
            hook.valid = attention_mask[:, -length:].bool()
        kwargs = {"input_ids": ids, "attention_mask": attention_mask, "position_ids": positions,
                  "past_key_values": past, "use_cache": use_cache}
        if last_only:
            kwargs["logits_to_keep"] = 1
        return self.model(**kwargs)

    @torch.inference_mode()
    def generate(self, prompt_ids, max_answer_tokens=50, forced_cue=None):
        if max_answer_tokens < 1:
            raise ValueError("The answer token budget must be positive")
        output = self.forward(prompt_ids, last_only=True)
        tokens, logprobs = [], []
        for step in range(max_answer_tokens):
            logits = output.logits[0, -1].float()
            token = int(forced_cue) if step == 0 and forced_cue is not None else int(logits.argmax())
            logprob = float(logits.log_softmax(-1)[token])
            if token in self.eos_ids:
                return Generation(tokens, logprobs, "eos", token, logprob)
            tokens.append(token)
            logprobs.append(logprob)
            if step + 1 < max_answer_tokens:
                output = self.forward([token], past=output.past_key_values, last_only=True)
        return Generation(tokens, logprobs, "length_limit")

    def greedy_config(self, budget):
        config = deepcopy(self.model.generation_config)
        config.do_sample = False
        config.num_beams = 1
        config.repetition_penalty = 1.0
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = budget
        pad = self.tokenizer.pad_token_id
        config.pad_token_id = pad if pad is not None else self.tokenizer.eos_token_id
        return config

    @torch.inference_mode()
    def teacher_logprobs(self, prompt_ids, answer_ids):
        """Use HF's independent decoding loop and unprocessed logits to score tokens.

        Keeping the same cache/input shapes as generation avoids BF16 GEMM shape
        differences. Prefix constraints choose the forced tokens; they do not enter
        the raw logits used to calculate their probabilities.
        """
        if not answer_ids:
            return []
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        config = self.greedy_config(len(answer_ids))
        config.return_dict_in_generate = True
        config.output_logits = True
        config.output_scores = False
        result = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            generation_config=config,
            prefix_allowed_tokens_fn=lambda batch, sequence: [answer_ids[sequence.shape[-1] - len(prompt_ids)]],
        )
        if result.sequences[0, len(prompt_ids):].tolist() != answer_ids:
            raise RuntimeError("Native teacher forcing did not reproduce the forced answer tokens")
        return [float(logits[0].float().log_softmax(-1)[token]) for logits, token in zip(result.logits, answer_ids)]

    @torch.inference_mode()
    def full_teacher_logprobs(self, prompt_ids, answer_ids):
        """Separate full-forward numerical diagnostic, retaining original token IDs."""
        if not answer_ids:
            return []
        result = self.forward(prompt_ids + answer_ids, use_cache=False)
        start = len(prompt_ids) - 1
        logits = result.logits[0, start:start + len(answer_ids)].float()
        targets = torch.tensor(answer_ids, device=self.device)
        return logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1).tolist()

    @torch.inference_mode()
    def char36_cues(self, prompt_ids):
        """Select vocabulary tokens by their decoded first alphanumeric character."""
        logits = self.forward(prompt_ids, last_only=True, use_cache=False).logits[0, -1].float().cpu()
        if not hasattr(self, "_char36_groups"):
            groups = {char: [] for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
            special = set(self.tokenizer.all_special_ids)
            # Exclude padded vocabulary entries that are not real tokenizer tokens.
            for token in range(min(len(self.tokenizer), len(logits))):
                if token in special:
                    continue
                text = self.tokenizer.decode([token], clean_up_tokenization_spaces=False).lstrip().upper()
                if text and text[0] in groups:
                    groups[text[0]].append(token)
            self._char36_groups = {char: torch.tensor(tokens, dtype=torch.long) for char, tokens in groups.items()}
        return {char: int(tokens[logits[tokens].argmax()])
                for char, tokens in self._char36_groups.items() if tokens.numel()}


def cache_tensors(cache):
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))
