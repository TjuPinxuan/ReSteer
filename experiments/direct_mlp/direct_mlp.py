"""Map an incorrect-answer representation to a correct-answer representation."""

import pandas as pd
import torch
from torch import nn

from resteer.lm._resteer import ReSteer


class DirectMLP(ReSteer):
    def fit(self, pos, neg, question_targets):
        self.mean_vector = pos.float().mean(0) - neg.float().mean(0)
        device = self.lm.model.device
        wrong, targets = (tensor.to(device=device, dtype=torch.float32) for tensor in question_targets)
        dim = wrong.shape[-1]
        width = self.hidden_width
        self.network = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, dim),
        ).to(device)
        with torch.no_grad():
            self.network[-1].weight.zero_()
            self.network[-1].bias.copy_(targets.mean(0))
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=0)
        self.network.train()
        for epoch in range(self.epochs):
            total = torch.zeros((), device=device)
            for indices in torch.randperm(len(wrong), device=device).split(self.train_batch_size):
                prediction = self.network(wrong[indices])
                loss = (prediction - targets[indices]).norm(dim=-1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(indices)
            print(f"Epoch {epoch + 1}/{self.epochs} mean L2 {total.item() / len(wrong):.4f}", flush=True)
        self.network.eval()

    @torch.no_grad()
    def generate_questions(self, prompts, questions, rounds, config):
        prompt_ids = self._prompt_ids(prompts)
        vector = self.mean_vector.expand(len(prompts), -1).to(self.lm.model.device)
        for _ in range(rounds):
            answers = self._generate(prompt_ids, vector, config)
            # This is the same text format used to extract the cached training activations.
            feedback_ids = self._prompt_ids([
                f"Q: {question}\nA: {answer}" for question, answer in zip(questions, answers)
            ])
            hidden = self._encode(feedback_ids)
            vector = vector + self.alpha * (self.network(hidden) - hidden)
        return self._generate(prompt_ids, vector, config)


def paired_targets(text_dir, fold, pos, neg):
    """Each wrong activation gets the centroid of its own question's correct answers."""
    correct = pd.read_json(text_dir / f"pos_{fold}.jsonl", lines=True)
    wrong = pd.read_json(text_dir / f"neg_{fold}.jsonl", lines=True)
    if len(correct) != len(pos) or len(wrong) != len(neg):
        raise ValueError("Activation and text counts differ.")
    centroids = {
        key: pos[indices].float().mean(0)
        for key, indices in correct.groupby("question").indices.items()
    }
    matched = [i for i, question in enumerate(wrong.question) if question in centroids]
    if not matched:
        raise ValueError("No matching question IDs in the positive and negative training data.")
    return neg[matched], torch.stack([centroids[wrong.question.iloc[i]] for i in matched])
