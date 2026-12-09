from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from dataloaders.masks import build_sequence_masks
from models.sketchformer.config import (
    PositionalEncodingConfig,
    ReconstructionHeadConfig,
    SketchformerConfig,
    TokenDictionaryConfig,
)
from models.sketchformer.model import SketchformerModel


def _checkpointed_token_model(*, base_length: int | None = None) -> SketchformerModel:
    max_length = 16 if base_length is None else base_length + 8
    return SketchformerModel(
        SketchformerConfig(
            name="sketchformer_tok_dict",
            input_mode="tok_dict",
            max_seq_len=max_length,
            token_dictionary=TokenDictionaryConfig(
                codebook_size=4,
                motion_token_offset=1,
                pad_token_id=0,
                sep_token_id=5,
                sos_token_id=6,
                eos_token_id=7,
                vocab_size=8,
            ),
            d_model=16,
            latent_dim=16,
            pool_hidden_dim=8,
            pooling_mode="tf_self_attn_v1",
            latent_expander_mode="tf_dense",
            latent_expander_base_length=base_length,
            tf_short_sequence_compatibility=base_length is not None,
            num_encoder_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            dim_feedforward=32,
            dropout=0.1,
            activation="relu",
            norm_first=False,
            use_final_norm=False,
            gradient_checkpointing=True,
            positional_encoding=PositionalEncodingConfig(
                type="sinusoidal",
                max_length=max_length,
            ),
            decoder_autoregressive=True,
            blind_decoder_mask=True,
            reconstruction=ReconstructionHeadConfig(
                enabled=True,
                target="tok_dict",
            ),
        )
    )


class SketchformerAttentionRegressionTest(unittest.TestCase):
    def test_checkpointed_training_combines_causal_and_padding_visibility(self) -> None:
        """The SDPA call must never receive both an explicit mask and is_causal."""

        torch.manual_seed(11)
        model = _checkpointed_token_model().train()
        tokens = torch.tensor(
            [
                [6, 1, 5, 7, 0, 0],
                [6, 2, 3, 5, 4, 7],
            ],
            dtype=torch.long,
        )
        masks = build_sequence_masks([4, 6], max_length=6)
        batch = {"tokens": tokens, "targets": tokens.clone(), **masks}

        real_sdpa = F.scaled_dot_product_attention
        attention_calls: list[tuple[torch.Tensor | None, bool]] = []

        def recording_sdpa(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            dropout_p: float = 0.0,
            is_causal: bool = False,
        ) -> torch.Tensor:
            attention_calls.append(
                (
                    None if attn_mask is None else attn_mask.detach().clone(),
                    bool(is_causal),
                )
            )
            return real_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
            )

        with patch.object(F, "scaled_dot_product_attention", side_effect=recording_sdpa):
            output = model(batch)
            assert output.reconstruction is not None
            assert output.loss_targets is not None
            logits = output.reconstruction.token_logits
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                output.loss_targets.reshape(-1),
                ignore_index=0,
            )
            loss.backward()

        self.assertTrue(attention_calls)
        self.assertFalse(
            any(mask is not None and is_causal for mask, is_causal in attention_calls)
        )

        decoder_valid_mask = masks["valid_mask"][:, :-1]
        causal_visibility = torch.ones((5, 5), dtype=torch.bool).tril()
        expected_decoder_mask = (
            decoder_valid_mask[:, None, None, :] & causal_visibility
        ).contiguous()
        decoder_masks = [
            mask
            for mask, _ in attention_calls
            if mask is not None and mask.shape == expected_decoder_mask.shape
        ]
        self.assertTrue(decoder_masks)
        for decoder_mask in decoder_masks:
            self.assertTrue(torch.equal(decoder_mask, expected_decoder_mask))

        decoder_grad = model.decoder.layers[0].self_attn.q_proj.weight.grad
        self.assertIsNotNone(decoder_grad)
        assert decoder_grad is not None
        self.assertTrue(torch.isfinite(decoder_grad).all())


class SketchformerTFShortCompatibilityTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(19)
        width = 200
        self.model = _checkpointed_token_model(base_length=width).eval()
        self.compact = torch.tensor([[6, 1, 5, 7]])
        self.exact = F.pad(self.compact, (0, width - self.compact.shape[1]))
        self.exact_masks = build_sequence_masks([self.compact.shape[1]], max_length=width)
        long = torch.ones((1, width + 8), dtype=torch.long)
        long[:, 0] = 6
        long[:, -1] = 7
        self.mixed = torch.cat((F.pad(self.exact, (0, 8)), long), dim=0)
        self.mixed_masks = build_sequence_masks(
            [self.compact.shape[1], long.shape[1]], max_length=long.shape[1]
        )
        with torch.no_grad():
            # Converted padding embeddings need not be zero; trained long residuals
            # must not leak into the released dense expansion on short rows.
            self.model.input_embedding.token_embedding.weight[0].normal_()
            self.model.latent_expander.long_bias.normal_()

    @torch.no_grad()
    def test_valid_logits_and_embedding_match_fixed_width_release_path(self) -> None:
        model = self.model
        encoded = model.encode(self.exact, attention_mask=self.exact_masks["sdpa_mask"])
        expected_embedding = model.pool(encoded)
        memory = model.latent_expander.expand_layer(expected_embedding.unsqueeze(2)).transpose(1, 2)
        decoded = model.decoder(
            model.target_embedding(self.exact[:, :-1]),
            memory,
            self_attention_mask=model._token_decoder_attention_mask(self.exact_masks["valid_mask"][:, :-1]),
        )
        expected_logits = model.reconstruction_head(decoded).token_logits
        valid = self.compact.shape[1] - 1

        compact = model(self.compact)
        exact = model({"tokens": self.exact, **self.exact_masks})
        mixed_batch = {"tokens": self.mixed, **self.mixed_masks}
        mixed = model(mixed_batch)
        for result, tokens in ((compact, self.compact), (exact, self.exact), (mixed, self.mixed)):
            with self.subTest(input_shape=tokens.shape):
                self.assertEqual(result.encoded.shape[:2], tokens.shape)
                self.assertEqual(result.reconstruction.token_logits.shape[:2], (len(tokens), tokens.shape[1] - 1))
                torch.testing.assert_close(result.embedding[:1], expected_embedding, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(
                    result.reconstruction.token_logits[:1, :valid], expected_logits[:, :valid], atol=1e-6, rtol=1e-5
                )

        native_model = SketchformerModel(replace(model.config, tf_short_sequence_compatibility=False)).eval()
        native_model.load_state_dict(model.state_dict(), strict=True)
        native = native_model(mixed_batch)
        torch.testing.assert_close(mixed.embedding[1:], native.embedding[1:], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            mixed.reconstruction.token_logits[1:], native.reconstruction.token_logits[1:], atol=1e-6, rtol=1e-5
        )

    @torch.no_grad()
    def test_generation_uses_fixed_width_memory_in_both_decode_modes(self) -> None:
        model = self.model
        # Exercise cache reuse at a small limit, but force early EOS when the
        # limit is large enough to give the mixed batch a long memory tail.
        logits = []
        hook = model.reconstruction_head.register_forward_hook(
            lambda _module, _inputs, output: logits.append(output.token_logits)
        )
        self.addCleanup(hook.remove)

        exact_batch = {"tokens": self.exact, **self.exact_masks}
        mixed_batch = {"tokens": self.mixed, **self.mixed_masks}
        cases = (
            (self.compact, 4, -100),
            (mixed_batch, 4, -100),
            (mixed_batch, self.mixed.shape[1], 100),
        )
        for tokens, max_length, eos_bias in cases:
            model.reconstruction_head.projection.bias[7] = eos_bias
            exact = model.generate(exact_batch, max_length=4)
            expected_logits = torch.cat(logits, dim=1)
            logits.clear()
            for use_cache in (True, False):
                with self.subTest(use_cache=use_cache, max_length=max_length, mixed=isinstance(tokens, dict)):
                    result = model.generate(tokens, max_length=max_length, use_cache=use_cache)
                    actual_logits = torch.cat(logits, dim=1)
                    logits.clear()
                    torch.testing.assert_close(result.tokens[:1], exact.tokens)
                    torch.testing.assert_close(result.lengths[:1], exact.lengths)
                    torch.testing.assert_close(result.embedding[:1], exact.embedding, atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(actual_logits[:1], expected_logits, atol=1e-6, rtol=1e-5)

    def test_checkpointed_training_keeps_short_loss_out_of_long_residual(self) -> None:
        self.model.train()
        logits = self.model({"tokens": self.mixed, **self.mixed_masks}).reconstruction.token_logits
        long_bias = self.model.latent_expander.long_bias
        valid = self.compact.shape[1] - 1
        (short_grad,) = torch.autograd.grad(logits[0, :valid].square().mean(), long_bias, retain_graph=True)
        (long_grad,) = torch.autograd.grad(logits[1].square().mean(), long_bias)

        torch.testing.assert_close(short_grad, torch.zeros_like(short_grad), rtol=0, atol=0)
        self.assertGreater(long_grad.abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
