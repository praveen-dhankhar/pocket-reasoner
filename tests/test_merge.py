import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow  # needs the cached Qwen3 tokenizer, like the other slow tests
def test_merge_matches_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    spec = importlib.util.spec_from_file_location("merge_lora", ROOT / "scripts" / "merge_lora.py")
    ml = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ml)

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    Qwen3ForCausalLM(cfg).save_pretrained(tmp_path / "base")
    base = AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.float32)
    lora = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"],
                           init_lora_weights=False)  # random B, so the merge changes weights
    peft.get_peft_model(base, lora).save_pretrained(tmp_path / "adapter")

    ml.merge(str(tmp_path / "base"), str(tmp_path / "adapter"), str(tmp_path / "merged"))

    ids = torch.randint(0, 1000, (2, 12))
    with torch.no_grad():
        ref_base = AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.float32)
        ref = peft.PeftModel.from_pretrained(ref_base, tmp_path / "adapter")(ids).logits
        plain = AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.float32)(ids).logits
        merged = AutoModelForCausalLM.from_pretrained(tmp_path / "merged", dtype=torch.float32)
        out = merged(ids).logits
    assert '"dtype": "float16"' in (tmp_path / "merged" / "config.json").read_text()  # saved as FP16
    assert not torch.allclose(ref, plain, atol=1e-3)  # the adapter really does something
    assert torch.allclose(out, ref, atol=1e-2)  # merged == adapter, up to FP16 rounding
    orig = AutoTokenizer.from_pretrained(ml.TOKENIZER)
    assert AutoTokenizer.from_pretrained(tmp_path / "merged").chat_template == orig.chat_template
    from huggingface_hub import hf_hub_download  # byte-identical, so llama.cpp's converter can read it
    hub_cfg = Path(hf_hub_download(ml.TOKENIZER, "tokenizer_config.json")).read_bytes()
    assert (tmp_path / "merged" / "tokenizer_config.json").read_bytes() == hub_cfg
