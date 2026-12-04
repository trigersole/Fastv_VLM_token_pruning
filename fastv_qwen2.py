"""Experimental cached FastV port to Qwen2 in Transformers 4.46.3.

Inference only: batch=1, unpadded inputs, DynamicCache, no sliding window,
image/video visual tokens. Keeps original RoPE positions and per-layer cache lengths.
Inspired by pkunlp-icler/FastV; this is not the authors' official implementation.
"""
from types import MethodType

import torch
import transformers
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model


class FastVQwen2:
    def __init__(self, decoder, k=2, ratio=0.5):
        if transformers.__version__ != '4.46.3':
            raise RuntimeError('This experimental port requires transformers==4.46.3.')
        if not isinstance(decoder, Qwen2Model):
            raise TypeError('Expected a Qwen2Model decoder.')
        if not 1 <= k < len(decoder.layers) or not 0 <= ratio < 1:
            raise ValueError('Require 1 <= k < layers and 0 <= ratio < 1.')
        if decoder.config._attn_implementation != 'eager':
            raise ValueError('Use eager attention for the first pruning experiments.')
        if decoder.config.use_sliding_window:
            raise ValueError('Sliding-window attention is not supported.')
        if hasattr(decoder, '_fastv_controller'):
            raise ValueError('Decoder is already patched.')
        self.decoder, self.k, self.ratio = decoder, k, ratio
        self.enabled = True
        self.image_positions = None
        self.keep_indices = None
        self.prompt_length = None
        self.trace = []
        self.original_forward = decoder.forward
        decoder._fastv_controller = self
        decoder.forward = MethodType(_forward, decoder)

    def set_request(self, input_ids, image_token_id, *, allow_multiple_blocks=False):
        """Register expanded image/video tokens. Multi-camera blocks need opt-in.

        Global ranking over all registered tokens; no per-camera/frame quota.
        Nonvisual tokens and retained-token order are preserved.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError('Only batch=1 is supported.')
        positions = (input_ids[0] == image_token_id).nonzero().flatten()
        if positions.numel() < 2:
            raise ValueError('Expected processor-expanded visual tokens, not one placeholder.')
        if not allow_multiple_blocks and not torch.equal(positions, torch.arange(positions[0], positions[-1] + 1, device=positions.device)):
            raise ValueError('Multiple visual blocks require allow_multiple_blocks=True.')
        self.image_positions = positions
        self.prompt_length = input_ids.shape[1]
        self.keep_indices = None
        self.trace = []

    def remove(self):
        self.decoder.forward = self.original_forward
        del self.decoder._fastv_controller


def _forward(self, input_ids=None, attention_mask=None, position_ids=None,
             past_key_values=None, inputs_embeds=None, use_cache=None,
             output_attentions=None, output_hidden_states=None, return_dict=None,
             cache_position=None):
    c = self._fastv_controller
    if not c.enabled:
        return c.original_forward(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache, output_attentions=output_attentions,
            output_hidden_states=output_hidden_states, return_dict=return_dict,
            cache_position=cache_position,
        )
    if self.training:
        raise RuntimeError('FastV port is inference-only; call model.eval().')
    if c.image_positions is None:
        raise RuntimeError('Call set_request with the processed input_ids first.')
    if output_attentions or output_hidden_states:
        raise ValueError('Full attention/hidden-state outputs are unsupported in this port.')
    use_cache = self.config.use_cache if use_cache is None else use_cache
    if not use_cache:
        raise ValueError('Use use_cache=True for this cached FastV variant.')
    return_dict = self.config.use_return_dict if return_dict is None else return_dict
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError('Supply exactly one of input_ids and inputs_embeds.')
    hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    if hidden.shape[0] != 1:
        raise ValueError('Only batch=1 is supported.')
    if attention_mask is not None:
        if attention_mask.ndim != 2 or not bool(attention_mask.bool().all()):
            raise ValueError('Only unpadded 2D all-one attention masks are supported.')
    legacy = not isinstance(past_key_values, DynamicCache)
    if past_key_values is None:
        cache = DynamicCache()
    elif isinstance(past_key_values, DynamicCache):
        cache = past_key_values
    elif isinstance(past_key_values, (tuple, list)):
        cache = DynamicCache.from_legacy_cache(past_key_values)
    else:
        raise TypeError('Only DynamicCache or legacy tuple caches are supported.')
    past = cache.get_seq_length(0)
    prefill = past == 0
    if prefill:
        if hidden.shape[1] != c.prompt_length:
            raise ValueError('Expanded input_ids and decoder input sequence lengths differ.')
        c.keep_indices = None
        c.trace = []
    elif hidden.shape[1] != 1 or c.keep_indices is None:
        raise ValueError('Only one-token cached decoding after a full prefill is supported.')
    if cache_position is None:
        cache_position = torch.arange(past, past + hidden.shape[1], device=hidden.device)
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)
    rotary = self.rotary_emb(hidden, position_ids)
    rank_attention = None
    masks = {}
    step = []
    for idx, layer in enumerate(self.layers):
        if prefill and idx == c.k:
            if rank_attention is None:
                raise RuntimeError('Ranking attention was not collected.')
            image_positions = c.image_positions.to(hidden.device)
            scores = rank_attention[0, :, -1, :].mean(dim=0)
            keep_count = max(1, round(image_positions.numel() * (1 - c.ratio)))
            selected = image_positions[scores[image_positions].topk(keep_count).indices]
            keep = torch.ones(hidden.shape[1], dtype=torch.bool, device=hidden.device)
            keep[image_positions] = False
            keep[selected] = True
            c.keep_indices = keep.nonzero().flatten()
            hidden = hidden.index_select(1, c.keep_indices)
            position_ids = position_ids.index_select(1, c.keep_indices)
            rotary = self.rotary_emb(hidden, position_ids)
            rank_attention = None
        qlen = hidden.shape[1]
        layer_past = cache.get_seq_length(idx)
        # DynamicCache appends physical K/V slots. RoPE position_ids above retain
        # their original absolute positions, including gaps left by pruning.
        physical_positions = torch.arange(layer_past, layer_past + qlen, device=hidden.device)
        if qlen == 1:
            causal_mask = None  # all existing keys are in the past/current step
        else:
            shape = (qlen, layer_past)
            if shape not in masks:
                blocked = torch.arange(layer_past + qlen, device=hidden.device)[None, :] > physical_positions[:, None]
                masks[shape] = torch.zeros((qlen, layer_past + qlen), dtype=hidden.dtype, device=hidden.device).masked_fill(blocked, torch.finfo(hidden.dtype).min)[None, None]
            causal_mask = masks[shape]
        collect_attention = prefill and idx == c.k - 1
        output = layer(
            hidden, attention_mask=causal_mask, position_ids=position_ids,
            past_key_value=cache, output_attentions=collect_attention,
            use_cache=True, cache_position=physical_positions,
            position_embeddings=rotary,
        )
        hidden = output[0]
        if collect_attention:
            rank_attention = output[1]
        if idx in {0, c.k, len(self.layers) - 1}:
            step.append({'layer': idx, 'query_tokens': qlen, 'cache_tokens': cache.get_seq_length(idx)})
    if len(c.trace) < 3:
        c.trace.append(step)
    hidden = self.norm(hidden)
    result_cache = cache.to_legacy_cache() if legacy else cache
    if not return_dict:
        return (hidden, result_cache)
    return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=result_cache)
