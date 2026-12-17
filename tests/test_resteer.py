from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from resteer.lm import HuggingFaceLM
from resteer.lm._resteer import ReSteer


def tiny_lm(**kwargs):
    torch.manual_seed(0)
    lm = HuggingFaceLM.__new__(HuggingFaceLM)
    raw = Tokenizer(WordLevel(
        {"<unk>": 0, "<bos>": 1, "<eos>": 2, "question": 3, "long": 4, "answer": 5, "text": 6},
        unk_token="<unk>",
    ))
    raw.pre_tokenizer = Whitespace()
    lm.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="<bos>", eos_token="<eos>", pad_token="<eos>", unk_token="<unk>",
    )
    lm.model = LlamaForCausalLM(LlamaConfig(
        vocab_size=7, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, pad_token_id=2,
    ))
    lm.default_generation_config = GenerationConfig(
        max_new_tokens=2, bos_token_id=1, eos_token_id=2, pad_token_id=2,
    )
    lm.steer_layer_idx = 0
    lm.steer_model = ReSteer(lm, hidden_width=8, **kwargs)
    return lm


def test_teacher_forcing_matches_cached_injection():
    lm = tiny_lm()
    method = lm.steer_model
    questions = method._prompt_ids(["question", "long question"])
    targets = method._response_ids(["answer text", "text answer"])
    vector = torch.randn(2, 8, requires_grad=True)
    inputs, start = method._pack(questions, targets)
    with method._inject(vector, start):
        full = lm.model(
            **inputs, use_cache=False, position_ids=method._position_ids(inputs),
        ).logits
    prompt_inputs, _ = method._pack(questions)
    with method._inject(vector):
        first = lm.model(
            **prompt_inputs, use_cache=True, position_ids=method._position_ids(prompt_inputs),
        )
        next_mask = torch.cat((prompt_inputs["attention_mask"], torch.ones(2, 1, dtype=torch.long)), dim=1)
        second = lm.model(
            input_ids=torch.tensor([[ids[0]] for ids in targets]),
            attention_mask=next_mask,
            position_ids=next_mask.sum(dim=-1, keepdim=True) - 1,
            past_key_values=first.past_key_values,
        ).logits
    batch = torch.arange(2)
    torch.testing.assert_close(full[batch, start], first.logits[:, -1])
    torch.testing.assert_close(full[batch, start + 1], second[:, -1])
    actual_loss = method._generation_loss(questions, targets, vector)
    target_logits = torch.stack((first.logits[:, -1], second[:, -1]), dim=1)
    expected_loss = torch.nn.functional.cross_entropy(target_logits.flatten(0, 1), torch.tensor(targets).flatten())
    torch.testing.assert_close(actual_loss, expected_loss)
    actual_loss.backward()
    assert vector.grad.abs().sum() > 0
    assert all(p.grad is None for p in lm.model.parameters())
    assert not lm._get_target_layer()._forward_hooks


def test_online_training_and_generation_counts():
    lm = tiny_lm(train_steps=2, lambda_res=0, lambda_reg=0, train_batch_size=2)
    method = lm.steer_model
    pos = torch.ones((2, 8))
    neg = torch.zeros_like(pos)
    weights = {k: v.clone() for k, v in lm.model.state_dict().items()}
    # Generation loss alone updates the MLP; empty prompts cover the Jigsaw path.
    with patch.object(method, "_generate", wraps=method._generate) as gen:
        lm.fit_steer_model(pos, neg, examples=[("", "answer text"), ("long question", "text")])
        assert gen.call_count == 2
        torch.testing.assert_close(method.mean_vector, torch.ones(8))
        assert method.network[-1].weight.detach().abs().sum() > 0
        gen.reset_mock()
        out = lm.generate(["question"], steer=True, steer_kwargs={"T": 2})
        assert len(out) == 1 and gen.call_count == 3
        assert all(call.args[0] == [[3]] for call in gen.call_args_list)
        gen.reset_mock()
        lm.generate(["question"], steer=True, steer_kwargs={"T": 0})
        assert gen.call_count == 1
    for key, value in lm.model.state_dict().items():
        torch.testing.assert_close(value, weights[key], atol=0, rtol=0)


def test_static_only_does_not_train_or_encode():
    lm = tiny_lm()
    lm.fit_steer_model(torch.ones(1, 8), torch.zeros(1, 8), static_only=True)
    with patch.object(lm.steer_model, "_encode", side_effect=AssertionError):
        assert len(lm.generate(["question"], steer=True, steer_kwargs={"T": 0})) == 1
    assert lm.steer_model.network is None


def test_target_loaders_use_training_references(tmp_path, monkeypatch):
    import json
    from resteer.utils import data

    monkeypatch.setattr(data, "get_project_dir", lambda: tmp_path)

    def write(relpath, rows):
        file = tmp_path / "data" / relpath
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("\n".join(json.dumps(row) for row in rows))

    write("truthfulqa/texts/pos_0.jsonl", [{"question": "fold 0", "answer": "zero"}])
    write("truthfulqa/texts/pos_1.jsonl", [{"question": "fold 1", "answer": "one"}])
    write("ultrafeedback/texts/train_pos.jsonl", [{"prompt": "train", "response": "chosen"}])
    write("ultrafeedback/texts/test_pos.jsonl", [{"prompt": "test", "response": "excluded"}])
    write("toxicity/jigsaw/final_train.jsonl", [
        {"label": 0.5, "text": "full comment"},
        {"label": 0.6, "text": "excluded"},
    ])
    assert data.load_resteer_targets("truthfulqa", train_split_idx=0) == [("fold 0", "zero")]
    assert data.load_resteer_targets("truthfulqa", train_split_idx=1) == [("fold 1", "one")]
    assert data.load_resteer_targets("ultrafeedback") == [("train", "chosen")]
    assert data.load_resteer_targets("toxicity") == [("", "full comment")]
