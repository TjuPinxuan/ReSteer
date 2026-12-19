"""Online residual steering with a frozen causal LM (ReSteer §5.2)."""

from contextlib import contextmanager
from numbers import Integral

import torch
from torch import nn
from tqdm import trange


class ResidualMLP(nn.Sequential):
    def __init__(self, dim, width):
        super().__init__(
            nn.LayerNorm(3 * dim),
            nn.Linear(3 * dim, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, dim),
        )
        # Start with the static mean vector.
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def forward(self, h, feedback):
        return super().forward(torch.cat((h, feedback, feedback - h), dim=-1))


def update_count(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Expected an integer number of updates >= {minimum}, got {value!r}")
    return value


class ReSteer:
    def __init__(
        self, lm, *, train_steps=3, alpha=0.25, hidden_width=1024, lr=1e-4,
        lambda_res=1.0, lambda_gen=1.0, lambda_reg=0.01, epochs=1,
        train_batch_size=1, max_train_samples=None, max_target_tokens=256,
    ):
        self.lm = lm
        self.train_steps = update_count(train_steps, 1)
        self.alpha = alpha
        self.hidden_width = hidden_width
        self.lr = lr
        self.lambda_res = lambda_res
        self.lambda_gen = lambda_gen
        self.lambda_reg = lambda_reg
        self.epochs = update_count(epochs, 1)
        self.train_batch_size = update_count(train_batch_size, 1)
        self.max_train_samples = None if max_train_samples is None else update_count(max_train_samples, 1)
        self.max_target_tokens = update_count(max_target_tokens, 1)
        self.mean_vector = None
        self.network = None
        if min(lambda_res, lambda_gen, lambda_reg) < 0 or not any((lambda_res, lambda_gen, lambda_reg)):
            raise ValueError("ReSteer requires nonnegative loss weights and at least one nonzero weight.")
        lm.model.requires_grad_(False).eval()

    def _prompt_ids(self, prompts):
        tokenizer = self.lm.tokenizer
        start = tokenizer.bos_token_id
        if start is None:
            start = tokenizer.eos_token_id
        ids = tokenizer(prompts, add_special_tokens=True)["input_ids"]
        if any(not row for row in ids) and start is None:
            raise ValueError("An empty prompt requires a BOS or EOS token.")
        return [row or [start] for row in ids]

    def _response_ids(self, texts):
        return self.lm.tokenizer(texts, add_special_tokens=False)["input_ids"]

    def _pack(self, prompts, responses=None):
        """Left-pad sequences and return the positions of the last prompt tokens."""
        rows = prompts if responses is None else [q + a for q, a in zip(prompts, responses)]
        width = max(map(len, rows))
        device = self.lm.model.device
        padding = [width - len(row) for row in rows]
        return {
            "input_ids": torch.tensor(
                [[self.lm.tokenizer.pad_token_id] * pad + row for pad, row in zip(padding, rows)],
                device=device,
            ),
            "attention_mask": torch.tensor(
                [[0] * pad + [1] * len(row) for pad, row in zip(padding, rows)], device=device,
            ),
        }, torch.tensor([pad + len(q) - 1 for pad, q in zip(padding, prompts)], device=device)

    @contextmanager
    def _inject(self, vector, positions=None):
        from ._huggingface_lm import _extract_and_set_hidden

        def hook(_module, _inputs, output):
            hidden, reassemble = _extract_and_set_hidden(output)
            delta = vector.to(hidden).unsqueeze(1)
            if positions is None:
                # Same positions as the legacy generation hook: last prompt
                # token in prefill and the new token in each cached decode.
                hidden = torch.cat((hidden[:, :-1], hidden[:, -1:] + delta), dim=1)
            else:
                cols = torch.arange(hidden.shape[1], device=hidden.device)
                mask = cols >= positions.to(hidden.device).unsqueeze(1)
                hidden = hidden + delta * mask.unsqueeze(-1)
            return reassemble(hidden)

        handle = self.lm._get_target_layer().register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    @torch.no_grad()
    def _encode(self, prompts, responses=None):
        """Read the same block's final non-padding token without intervention."""
        from ._huggingface_lm import _extract_and_set_hidden

        inputs, _ = self._pack(prompts, responses)
        states = []

        def read(_module, _inputs, output):
            hidden, _ = _extract_and_set_hidden(output)
            states.append(hidden[:, -1].float())

        handle = self.lm._get_target_layer().register_forward_hook(read)
        try:
            # No LM head (or full sequence vocabulary logits) needed for readout.
            self.lm.model.base_model(
                **inputs, position_ids=self._position_ids(inputs), use_cache=False,
            )
        finally:
            handle.remove()
        return states[0]

    @staticmethod
    def _position_ids(inputs):
        return (inputs["attention_mask"].cumsum(dim=-1) - 1).clamp_min(0)

    @torch.no_grad()
    def _generate(self, prompts, vector, config):
        inputs, _ = self._pack(prompts)
        with self._inject(vector):
            tokens = self.lm.model.generate(
                **inputs, generation_config=config, use_cache=True,
                num_beams=1, num_return_sequences=1, return_dict_in_generate=False,
            )
        texts = self.lm.tokenizer.batch_decode(
            tokens[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        return [text.split("\nQ:")[0] for text in texts]

    def _generation_loss(self, prompts, targets, vector):
        inputs, positions = self._pack(prompts, targets)
        cols = torch.arange(inputs["input_ids"].shape[1], device=positions.device)
        labels = inputs["input_ids"].masked_fill(cols <= positions[:, None], -100)
        with self._inject(vector, positions):
            return self.lm.model(
                **inputs, position_ids=self._position_ids(inputs), labels=labels, use_cache=False,
            ).loss

    def fit(self, pos_X, neg_X, *, examples=None, static_only=False):
        if not len(pos_X) or not len(neg_X):
            raise ValueError("ReSteer needs both positive and negative activations.")
        if not static_only and not examples:
            raise ValueError("Training the ReSteer residual network requires target examples.")
        # Preserve the repository's CAA weighting (also works for unpaired classes).
        self.mean_vector = pos_X.float().mean(dim=0) - neg_X.float().mean(dim=0)
        if static_only:
            self.network = None
            return
        order = torch.randperm(len(examples)).tolist()
        if self.max_train_samples is not None:
            order = order[:self.max_train_samples]
        examples = [examples[i] for i in order]

        dim = self.mean_vector.numel()
        optimizer = None
        for _ in range(self.epochs):
            order = torch.randperm(len(examples)).tolist()
            progress = trange(0, len(order), self.train_batch_size, desc="Training ReSteer")
            for start in progress:
                batch = [examples[i] for i in order[start:start + self.train_batch_size]]
                texts, responses = zip(*batch)
                prompts = self._prompt_ids(list(texts))
                targets = [ids[:self.max_target_tokens] for ids in self._response_ids(list(responses))]
                if not all(targets):
                    raise ValueError("ReSteer targets must contain at least one response token.")
                h = self._encode(prompts)
                h_gt = self._encode(prompts, targets)
                if optimizer is None:
                    self.network = ResidualMLP(dim, self.hidden_width).to(h.device)
                    optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr)
                initial = self.mean_vector.to(h).expand_as(h)
                vector = initial
                optimizer.zero_grad(set_to_none=True)
                batch_loss = 0.0
                for _ in range(self.train_steps):
                    generated = self._generate(prompts, vector, self.lm.default_generation_config)
                    feedback = self._encode(prompts, self._response_ids(generated))
                    delta = self.network(h, feedback)
                    vector = vector.detach() + self.alpha * delta
                    residual = (delta - (h_gt - feedback)).square().mean()
                    reg = (vector - initial).square().mean()
                    loss = self.lambda_res * residual + self.lambda_reg * reg
                    if self.lambda_gen:
                        gen = self._generation_loss(prompts, targets, vector)
                        loss = loss + self.lambda_gen * gen.to(h.device)
                    # No cross-round BPTT; avoid retaining the LM graphs across rounds.
                    (loss / self.train_steps).backward()
                    batch_loss += loss.detach().item() / self.train_steps
                optimizer.step()
                progress.set_postfix(loss=f"{batch_loss:.4f}")
        self.network.eval()

    @torch.no_grad()
    def steering_vector(self, prompt_ids, config, *, T=3):
        """Compute the applied vector using prompt-only feedback rollouts."""
        T = update_count(T)
        if self.mean_vector is None or (T and self.network is None):
            raise RuntimeError("Fit ReSteer before generating.")
        vector = self.mean_vector.expand(len(prompt_ids), -1)
        if T:
            h = self._encode(prompt_ids)
            vector = vector.to(h)
            for _ in range(T):
                generated = self._generate(prompt_ids, vector, config)
                feedback = self._encode(prompt_ids, self._response_ids(generated))
                vector = vector + self.alpha * self.network(h, feedback)
        return vector

    @torch.no_grad()
    def generate(self, prompts, config, *, T=3):
        prompt_ids = self._prompt_ids(prompts)
        vector = self.steering_vector(prompt_ids, config, T=T)
        return self._generate(prompt_ids, vector, config)
