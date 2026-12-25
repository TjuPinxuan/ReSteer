from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from cobras.lm import HuggingFaceLM
from cobras.lm._resteer import ReSteer, ResidualMLP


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


def test_explicit_device_map_loads_without_manual_cpu_to_gpu_copy():
    target = "cobras.lm._huggingface_lm"
    options = {"device_map": {"": 0}, "low_cpu_mem_usage": True}
    with patch(f"{target}.AutoModelForCausalLM.from_pretrained") as load, patch(
        f"{target}.AutoTokenizer.from_pretrained",
    ):
        model = HuggingFaceLM("test-model", device="auto", model_load_kwargs=options)
    load.assert_called_once_with("test-model", torch_dtype=torch.float32, **options)
    model.model.to.assert_not_called()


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


def test_inference_checkpoint_restores_trained_weights(tmp_path):
    method = tiny_lm(train_steps=5, lambda_gen=0, lambda_density=0).steer_model
    method.fit(torch.ones(2, 8), torch.zeros(2, 8), examples=[("question", "answer")])
    checkpoint = tmp_path / "fold.pt"
    torch.save(method.inference_state_dict(), checkpoint)
    restored = tiny_lm(train_steps=5, lambda_gen=0, lambda_density=0).steer_model
    restored.load_inference_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(method.mean_vector, restored.mean_vector)
    assert not restored.network.training
    for t in (1, 3, 5, 7):
        questions = [[3]]
        config = method.lm.default_generation_config
        torch.testing.assert_close(
            method.steering_vector(questions, config, T=t),
            restored.steering_vector(questions, config, T=t),
        )


def test_online_training_and_generation_counts():
    lm = tiny_lm(train_steps=2, lambda_res=0, lambda_reg=0, lambda_density=0, train_batch_size=2)
    method = lm.steer_model
    pos = torch.ones((2, 8))
    neg = torch.zeros_like(pos)
    weights = {k: v.clone() for k, v in lm.model.state_dict().items()}
    # Generation loss alone updates the MLP; empty prompts cover the Jigsaw path.
    with patch.object(method, "_generate", wraps=method._generate) as gen, patch(
        "cobras.lm._resteer.RFFClassifier", side_effect=AssertionError("density loss is disabled"),
    ):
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
    lm = tiny_lm(lambda_density=0.1)
    with patch("cobras.lm._resteer.RFFClassifier", side_effect=AssertionError):
        lm.fit_steer_model(torch.ones(1, 8), torch.zeros(1, 8), static_only=True)
    with patch.object(lm.steer_model, "_encode", side_effect=AssertionError):
        assert len(lm.generate(["question"], steer=True, steer_kwargs={"T": 0})) == 1
    assert lm.steer_model.network is None


def test_density_only_training_updates_residual_network():
    lm = tiny_lm(train_steps=1, lr=0.01, lambda_res=0, lambda_gen=0, lambda_reg=0, lambda_density=1)
    method = lm.steer_model
    prompts = method._prompt_ids(["question"])
    responses = method._response_ids(["answer"])
    feedback = method._encode(prompts, responses)
    shift = torch.full_like(feedback, 0.2)
    pos, neg = feedback + shift, feedback - shift
    initial = pos - neg
    with method._inject(initial, method._pack(prompts, responses)[1]):
        torch.testing.assert_close(method._encode(prompts, responses), feedback + initial)
    with patch.object(method, "_generate", return_value=["answer"]), patch.object(
        method, "_density_loss", wraps=method._density_loss,
    ) as density_loss:
        lm.fit_steer_model(pos, neg, examples=[("question", "answer")])
        assert density_loss.call_count == 1
        estimator = density_loss.call_args.args[2]
        updated = method.steering_vector(prompts, lm.default_generation_config, T=1)
    assert method.network[-1].weight.detach().abs().sum() > 0
    assert method._density_loss(feedback, updated, estimator) < method._density_loss(feedback, initial, estimator)
    assert not list(estimator.parameters())
    assert all(p.grad is None for p in lm.model.parameters())


def test_bfloat16_backbone_and_residual_forward_keep_fp32_optimizer_weights():
    lm = tiny_lm(train_steps=1)
    lm.model.to(dtype=torch.bfloat16)
    forward = ResidualMLP.forward
    seen = []

    def capture(network, h, feedback):
        delta = forward(network, h, feedback)
        seen.append(delta.dtype)
        return delta

    with patch.object(ResidualMLP, "forward", capture):
        pos, neg = torch.ones(1, 8), torch.zeros(1, 8)
        lm.fit_steer_model(pos, neg, examples=[("question", "answer")])
        lm.generate(["question"], steer=True, steer_kwargs={"T": 1})
    assert seen == [torch.bfloat16, torch.bfloat16]
    assert lm.model.dtype == torch.bfloat16
    assert lm.steer_model.network[-1].weight.dtype == torch.float32
    assert lm.steer_model.network[-1].weight.detach().abs().sum() > 0


def test_target_loaders_use_training_references(tmp_path, monkeypatch):
    import json
    from cobras.utils import data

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
