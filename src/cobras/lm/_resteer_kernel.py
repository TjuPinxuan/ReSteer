"""Conditional ODESteer-style classifier gradient, not MLP regression."""
import torch
from ._resteer import ReSteer, update_count
from ..utils.kernels import NormedPolyClassifier


class ReSteerKernel(ReSteer):
    def __init__(self, lm, *, train_steps=3, alpha=0.25, train_batch_size=2,
                 max_train_samples=None, max_target_tokens=256,
                 n_components=8000, degree=2, gamma=0.1, coef0=1.0,
                 lin_clf_type="lr"):
        super().__init__(lm, train_steps=train_steps, alpha=alpha,
                         train_batch_size=train_batch_size,
                         max_train_samples=max_train_samples,
                         max_target_tokens=max_target_tokens)
        self.clf = NormedPolyClassifier(degree=degree, n_components=n_components,
                                      gamma=gamma, coef0=coef0, lin_clf_type=lin_clf_type)

    @staticmethod
    def features(h, feedback):
        return torch.cat((h, feedback, feedback-h), dim=-1)

    @torch.no_grad()
    def _reference_features(self, examples):
        if not examples:
            raise ValueError("Both labeled reference classes are required")
        if self.max_train_samples is not None:
            order = torch.randperm(len(examples))[:self.max_train_samples].tolist()
            examples = [examples[i] for i in order]
        chunks = []
        for i in range(0, len(examples), self.train_batch_size):
            prompts, answers = zip(*examples[i:i+self.train_batch_size])
            q = self._prompt_ids(list(prompts))
            a = [x[:self.max_target_tokens] for x in self._response_ids(list(answers))]
            if not all(a):
                raise ValueError("Empty reference response")
            h = self._encode(q)
            chunks.append(self.features(h, self._encode(q, a)).cpu())
        return torch.cat(chunks)

    def fit(self, pos_X, neg_X, *, examples=None, negative_examples=None, static_only=False):
        super().fit(pos_X, neg_X, static_only=True)
        if not static_only:
            self.clf.fit(self._reference_features(examples),
                         self._reference_features(negative_examples))

    @torch.no_grad()
    def correction(self, h, feedback):
        z = self.features(h, feedback)
        # d score / d feedback = gradient of second and third blocks.
        self.clf.to(z.device)
        _, g2, g3 = self.clf.grad(z).chunk(3, dim=-1)
        g = g2 + g3
        return g / (g.norm(dim=-1, keepdim=True) + 1e-10)

    @torch.no_grad()
    def steering_vector(self, prompt_ids, config, *, T=3):
        T = update_count(T)
        if self.mean_vector is None or (T and not self.clf.fitted):
            raise RuntimeError("Fit ReSteer-Kernel before generating")
        vector = self.mean_vector.expand(len(prompt_ids), -1)
        if T:
            h = self._encode(prompt_ids)
            vector = vector.to(h)
            for _ in range(T):
                generated = self._generate(prompt_ids, vector, config)
                feedback = self._encode(prompt_ids, self._response_ids(generated))
                vector = vector + self.alpha * self.correction(h, feedback)
        return vector
