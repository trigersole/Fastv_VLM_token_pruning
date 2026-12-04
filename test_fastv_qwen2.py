"""Small random-weight CPU checks; no pretrained model download needed."""
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from fastv_qwen2 import FastVQwen2


class FastVChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        config = Qwen2Config(
            vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256, use_sliding_window=False,
            sliding_window=None, attention_dropout=0.0,
        )
        config._attn_implementation = 'eager'
        self.lm = Qwen2ForCausalLM(config).eval()
        self.ids = torch.tensor([[3, 4, 99, 99, 99, 99, 99, 99, 5, 6]])
        self.mask = torch.ones_like(self.ids)

    @torch.inference_mode()
    def test_zero_pruning_matches_baseline_prefill_and_decode(self):
        baseline = self.lm(self.ids, attention_mask=self.mask, use_cache=True)
        baseline_next = self.lm(torch.tensor([[7]]), past_key_values=baseline.past_key_values, use_cache=True)
        control = FastVQwen2(self.lm.model, k=2, ratio=0.0)
        control.set_request(self.ids, 99)
        pruned = self.lm(self.ids, attention_mask=self.mask, use_cache=True)
        pruned_next = self.lm(torch.tensor([[7]]), past_key_values=pruned.past_key_values, use_cache=True)
        torch.testing.assert_close(pruned.logits, baseline.logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pruned_next.logits, baseline_next.logits, rtol=1e-5, atol=1e-6)
        control.remove()

    @torch.inference_mode()
    def test_cache_lengths_text_preservation_and_new_request(self):
        control = FastVQwen2(self.lm.model, k=2, ratio=0.5)
        control.set_request(self.ids, 99)
        result = self.lm(self.ids, attention_mask=self.mask, use_cache=True)
        cache = DynamicCache.from_legacy_cache(result.past_key_values)
        self.assertEqual([cache.get_seq_length(i) for i in range(4)], [10, 10, 7, 7])
        self.assertEqual(sum(self.ids[0, control.keep_indices] == 99).item(), 3)
        self.assertTrue({0, 1, 8, 9}.issubset(set(control.keep_indices.tolist())))
        for token in [7, 8, 9]:
            result = self.lm(torch.tensor([[token]]), past_key_values=result.past_key_values, use_cache=True)
        cache = DynamicCache.from_legacy_cache(result.past_key_values)
        self.assertEqual([cache.get_seq_length(i) for i in range(4)], [13, 13, 10, 10])
        fresh = self.lm(self.ids, attention_mask=self.mask, use_cache=True)
        cache = DynamicCache.from_legacy_cache(fresh.past_key_values)
        self.assertEqual(cache.get_seq_length(2), 7)
        control.remove()

    @torch.inference_mode()
    def test_cached_logits_match_full_recompute_with_frozen_selection(self):
        control = FastVQwen2(self.lm.model, k=2, ratio=0.5)
        control.set_request(self.ids, 99)
        result = self.lm(self.ids, attention_mask=self.mask, use_cache=True)
        frozen = control.keep_indices.clone()
        sequence = self.ids.clone()
        for token in [7, 8, 9]:
            sequence = torch.cat([sequence, torch.tensor([[token]])], dim=1)
            result = self.lm(torch.tensor([[token]]), past_key_values=result.past_key_values, use_cache=True)
            # Independent full recomputation: no KV cache, frozen visual selection,
            # causal order on retained tokens and original RoPE positions.
            hidden = self.lm.model.embed_tokens(sequence)
            positions = torch.arange(sequence.shape[1]).unsqueeze(0)
            for idx, layer in enumerate(self.lm.model.layers):
                if idx == 2:
                    retained = torch.cat([frozen, torch.arange(self.ids.shape[1], sequence.shape[1])])
                    hidden = hidden[:, retained]
                    positions = positions[:, retained]
                n = hidden.shape[1]
                mask = torch.triu(torch.full((n, n), torch.finfo(hidden.dtype).min), diagonal=1)[None, None]
                rotary = self.lm.model.rotary_emb(hidden, positions)
                hidden = layer(hidden, attention_mask=mask, position_ids=positions,
                               position_embeddings=rotary, use_cache=False)[0]
            reference = self.lm.lm_head(self.lm.model.norm(hidden)[:, -1]).float()
            torch.testing.assert_close(result.logits[:, -1], reference, rtol=1e-4, atol=1e-5)
        control.remove()

    def test_rejects_multiple_image_blocks(self):
        control = FastVQwen2(self.lm.model)
        with self.assertRaises(ValueError):
            control.set_request(torch.tensor([[1, 99, 99, 2, 99, 99]]), 99)
        control.remove()


    @torch.inference_mode()
    def test_multi_camera_blocks_cached_logits(self):
        self.ids = torch.tensor([[3, 99, 99, 99, 99, 4, 5, 99, 99, 99, 99, 6]])
        baseline = self.lm(self.ids, use_cache=True)
        control = FastVQwen2(self.lm.model, ratio=0)
        control.set_request(self.ids, 99, allow_multiple_blocks=True)
        zero = self.lm(self.ids, use_cache=True)
        torch.testing.assert_close(zero.logits, baseline.logits, rtol=1e-5, atol=1e-6)
        control.ratio = .5
        result = self.lm(self.ids, use_cache=True)
        self.assertTrue({0, 5, 6, 11}.issubset(set(control.keep_indices.tolist())))
        cache = DynamicCache.from_legacy_cache(result.past_key_values)
        self.assertEqual([cache.get_seq_length(i) for i in range(4)], [12, 12, 8, 8])
        frozen = control.keep_indices.clone()
        sequence = self.ids.clone()
        for token in [7, 8]:
            sequence = torch.cat([sequence, torch.tensor([[token]])], dim=1)
            result = self.lm(torch.tensor([[token]]), past_key_values=result.past_key_values, use_cache=True)
            hidden = self.lm.model.embed_tokens(sequence)
            positions = torch.arange(sequence.shape[1]).unsqueeze(0)
            for idx, layer in enumerate(self.lm.model.layers):
                if idx == 2:
                    retained = torch.cat([frozen, torch.arange(self.ids.shape[1], sequence.shape[1])])
                    hidden, positions = hidden[:, retained], positions[:, retained]
                n = hidden.shape[1]
                mask = torch.triu(torch.full((n, n), torch.finfo(hidden.dtype).min), diagonal=1)[None, None]
                rotary = self.lm.model.rotary_emb(hidden, positions)
                hidden = layer(hidden, attention_mask=mask, position_ids=positions,
                               position_embeddings=rotary, use_cache=False)[0]
            reference = self.lm.lm_head(self.lm.model.norm(hidden)[:, -1]).float()
            torch.testing.assert_close(result.logits[:, -1], reference, rtol=1e-4, atol=1e-5)
        control.remove()

    @torch.inference_mode()
    def test_native_onevision_video_generate(self):
        from transformers import LlavaOnevisionConfig, LlavaOnevisionForConditionalGeneration
        config = LlavaOnevisionConfig(
            text_config=self.lm.config.to_dict(),
            vision_config=dict(model_type='siglip_vision_model', hidden_size=32,
                               intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, image_size=16, patch_size=4),
            image_token_index=99, video_token_index=100,
            vision_feature_layer=-1, vision_feature_select_strategy='full')
        config._attn_implementation = 'eager'
        vlm = LlavaOnevisionForConditionalGeneration(config).eval()
        ids = torch.tensor([[3] + [100]*9 + [4, 5]])
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                      pixel_values_videos=torch.randn(1, 2, 3, 16, 16))
        kwargs = dict(min_new_tokens=3, max_new_tokens=3, do_sample=False,
                      num_logits_to_keep=1, pad_token_id=0)
        baseline = vlm.generate(**inputs, **kwargs)
        control = FastVQwen2(vlm.language_model.model, ratio=0)
        control.set_request(ids, 100)
        zero = vlm.generate(**inputs, **kwargs)
        self.assertTrue(torch.equal(baseline, zero))
        control.ratio = .5
        pruned = vlm.generate(**inputs, **kwargs)
        self.assertEqual(pruned.shape, baseline.shape)
        self.assertEqual(sum(ids[0, control.keep_indices] == 100).item(), 4)
        control.remove()


if __name__ == '__main__':
    unittest.main(verbosity=2)
