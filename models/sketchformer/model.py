"""Native PyTorch Sketchformer-style autoencoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from models.sketchformer.config import SketchformerConfig
from models.sketchformer.decoder import LatentExpander, StrokeDecoder
from models.sketchformer.embeddings import (
    DecoderQueryEmbedding,
    Stroke3Embedding,
    TokenEmbedding,
)
from models.sketchformer.encoder import AttentionPool, StrokeEncoder
from models.sketchformer.heads import (
    ClassificationHead,
    ContinuousReconstructionHead,
    ReconstructionOutput,
    TokenReconstructionHead,
    TokenReconstructionOutput,
)


@dataclass
class SketchformerOutput:
    """Forward-pass output consumed by losses, metrics, and visualization."""

    embedding: torch.Tensor
    encoded: torch.Tensor
    decoded: torch.Tensor
    reconstruction: ReconstructionOutput | TokenReconstructionOutput | None
    class_logits: torch.Tensor | None
    loss_targets: torch.Tensor | None = None
    loss_valid_mask: torch.Tensor | None = None


@dataclass
class GenerationOutput:
    """Free-running token reconstruction returned by ``generate``."""

    tokens: torch.Tensor
    lengths: torch.Tensor
    embedding: torch.Tensor


class SketchformerModel(nn.Module):
    """Long-sequence-capable Sketchformer-style model implemented in PyTorch."""

    def __init__(self, config: SketchformerConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        if self._uses_token_input:
            self.input_embedding = TokenEmbedding(config)
            self.target_embedding = (
                TokenEmbedding(config)
                if config.decoder_autoregressive
                else DecoderQueryEmbedding(config)
            )
        else:
            self.input_embedding = Stroke3Embedding(config)
            self.target_embedding = Stroke3Embedding(config)
        self.encoder = StrokeEncoder(config)
        self.pool = AttentionPool(
            config.d_model,
            config.latent_dim,
            mode=config.pooling_mode,
            hidden_dim=config.pool_hidden_dim,
        )
        self.latent_expander = LatentExpander(
            config.pool_output_dim,
            config.d_model,
            config.max_seq_len,
            mode=config.latent_expander_mode,
            base_length=config.latent_expander_base_length,
        )
        self.decoder = StrokeDecoder(config)

        self.reconstruction_head = self._build_reconstruction_head(config)
        self.classification_head = (
            ClassificationHead(config) if config.classification.enabled else None
        )

    @property
    def _uses_token_input(self) -> bool:
        return self.config.input_mode in {"tok_dict", "token", "tokens"}

    @staticmethod
    def _build_reconstruction_head(
        config: SketchformerConfig,
    ) -> ContinuousReconstructionHead | TokenReconstructionHead | None:
        if not config.reconstruction.enabled:
            return None
        if config.reconstruction.target in {"tok_dict", "token", "tokens"}:
            return TokenReconstructionHead(config)
        return ContinuousReconstructionHead(config)

    @classmethod
    def from_mapping(cls, config: dict[str, Any]) -> "SketchformerModel":
        return cls(SketchformerConfig.from_mapping(config))

    def forward(
        self,
        strokes: torch.Tensor | dict[str, Any],
        *,
        targets: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> SketchformerOutput:
        if isinstance(strokes, dict):
            batch = strokes
            targets = batch.get("targets", targets)
            valid_mask = batch.get("valid_mask", valid_mask)
            attention_mask = batch.get("sdpa_mask", attention_mask)
            strokes = batch["tokens"] if self._uses_token_input else batch["strokes"]

        if targets is None:
            targets = strokes
        if valid_mask is None and self.config.tf_short_sequence_compatibility:
            token_valid = strokes != self.config.token_dictionary.pad_token_id
            tf_short_rows = self._tf_short_rows(token_valid, strokes.shape[1])
            if tf_short_rows is True:
                valid_mask = token_valid
            elif isinstance(tf_short_rows, torch.Tensor):
                valid_mask = token_valid | ~tf_short_rows[:, None]
        else:
            tf_short_rows = self._tf_short_rows(valid_mask, strokes.shape[1])
        if valid_mask is None:
            valid_mask = torch.ones(strokes.shape[:2], dtype=torch.bool, device=strokes.device)

        encoded, embedding = self._encode_and_pool(strokes, valid_mask, attention_mask, tf_short_rows)
        decoder_targets = targets
        decoder_valid_mask = valid_mask
        loss_targets = None
        loss_valid_mask = None
        if self._uses_token_input and self.config.decoder_autoregressive:
            if targets.shape[1] < 2:
                raise ValueError("autoregressive token reconstruction requires sequence length >= 2")
            decoder_targets = targets[:, :-1]
            decoder_valid_mask = valid_mask[:, :-1]
            loss_targets = targets[:, 1:]
            loss_valid_mask = loss_targets != self.config.token_dictionary.pad_token_id

        autoregressive_token_decode = (
            self._uses_token_input and self.config.decoder_autoregressive
        )
        decoded = self.decode(
            embedding,
            decoder_targets,
            memory_length=strokes.shape[1],
            self_attention_mask=(
                self._token_decoder_attention_mask(decoder_valid_mask)
                if autoregressive_token_decode
                else attention_mask
            ),
            valid_mask=valid_mask,
            self_attention_is_causal=False,
            tf_short_rows=tf_short_rows,
        )

        reconstruction = (
            self.reconstruction_head(decoded)
            if self.reconstruction_head is not None
            else None
        )
        class_logits = (
            self.classification_head(embedding)
            if self.classification_head is not None
            else None
        )

        return SketchformerOutput(
            embedding=embedding,
            encoded=encoded,
            decoded=decoded,
            reconstruction=reconstruction,
            class_logits=class_logits,
            loss_targets=loss_targets,
            loss_valid_mask=loss_valid_mask,
        )

    def encode(
        self,
        strokes: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded_input = self.input_embedding(strokes)
        return self.encoder(encoded_input, attention_mask=attention_mask)

    def _tf_short_rows(
        self, valid_mask: torch.Tensor | None, input_width: int
    ) -> bool | torch.Tensor:
        if not self.config.tf_short_sequence_compatibility:
            return False
        width = self.latent_expander.base_length
        if input_width <= width:
            return True
        if valid_mask is None:
            return False
        short_rows = ~valid_mask[:, width:].any(dim=1)
        count = int(short_rows.sum().item())
        if count == 0:
            return False
        if count == short_rows.numel():
            return True
        return short_rows

    def _encode_and_pool(
        self,
        strokes: torch.Tensor,
        valid_mask: torch.Tensor,
        attention_mask: torch.Tensor | None,
        tf_short_rows: bool | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tf_short_rows is False:
            encoded = self.encode(strokes, attention_mask=attention_mask)
            return encoded, self.pool(encoded, valid_mask=valid_mask)

        input_width = strokes.shape[1]
        width = self.latent_expander.base_length
        pad = width - input_width
        key_valid = valid_mask
        if pad > 0:
            # Pad token IDs before embedding, retaining the released pad row and positions.
            strokes = F.pad(strokes, (0, pad), value=self.config.token_dictionary.pad_token_id)
            key_valid = F.pad(valid_mask, (0, pad), value=False)
            if attention_mask is not None:
                key_pad = pad if attention_mask.shape[-1] != 1 else 0
                query_pad = pad if attention_mask.ndim > 1 and attention_mask.shape[-2] != 1 else 0
                padding = (0, key_pad, 0, query_pad) if query_pad else (0, key_pad)
                if key_pad or query_pad:
                    attention_mask = F.pad(
                        attention_mask, padding, value=attention_mask.dtype == torch.bool
                    )

        # Release padding is a key mask only; the padded query states enter the pool.
        if isinstance(tf_short_rows, torch.Tensor):
            key_valid = key_valid | ~tf_short_rows[:, None]
        key_visibility = key_valid[:, None, None, :]
        if attention_mask is None:
            attention_mask = key_visibility
        elif attention_mask.dtype == torch.bool:
            attention_mask = attention_mask & key_visibility
        else:
            attention_mask = attention_mask.masked_fill(~key_visibility, float("-inf"))
        encoded = self.encode(strokes, attention_mask=attention_mask)
        if tf_short_rows is True:
            embedding = self.pool(encoded[:, :width])
        else:
            base_positions = torch.arange(input_width, device=strokes.device) < width
            pool_mask = valid_mask | (tf_short_rows[:, None] & base_positions)
            embedding = self.pool(encoded, valid_mask=pool_mask)
        return encoded[:, :input_width], embedding

    def decode(
        self,
        embedding: torch.Tensor,
        targets: torch.Tensor,
        *,
        memory_length: int | None = None,
        self_attention_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        self_attention_is_causal: bool = False,
        tf_short_rows: bool | torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._uses_token_input:
            if self.config.decoder_autoregressive:
                target_input = self.target_embedding(targets)
            else:
                target_input = self.target_embedding(
                    targets.shape[0],
                    targets.shape[1],
                    device=embedding.device,
                )
        else:
            target_input = self.target_embedding(targets)
        if (
            self.config.latent_expander_mode == "tf_dense"
            and self.config.latent_expander_base_length is None
        ):
            resolved_memory_length = self.config.max_seq_len
        else:
            resolved_memory_length = int(memory_length or target_input.shape[1])
        if tf_short_rows is None:
            input_width = valid_mask.shape[1] if valid_mask is not None else resolved_memory_length
            tf_short_rows = self._tf_short_rows(valid_mask, input_width)
        memory, cross_attention_mask = self._decoder_memory(
            embedding,
            resolved_memory_length,
            tf_short_rows,
            valid_mask=None if self.config.blind_decoder_mask else valid_mask,
        )
        return self.decoder(
            target_input,
            memory,
            self_attention_mask=self_attention_mask,
            cross_attention_mask=cross_attention_mask,
            self_attention_is_causal=self_attention_is_causal,
        )

    def _decoder_memory(
        self,
        embedding: torch.Tensor,
        memory_length: int,
        tf_short_rows: bool | torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory = self.latent_expander(embedding, memory_length, tf_short_rows=tf_short_rows)
        if tf_short_rows is True:
            return memory, None
        source_mask = self._cross_attention_mask(valid_mask, memory.shape[1])
        if tf_short_rows is False:
            return memory, source_mask

        positions = torch.arange(memory.shape[1], device=memory.device)
        long_visible = positions < memory_length
        if source_mask is not None:
            long_visible = long_visible & source_mask[:, 0, 0, :]
        visible = torch.where(
            tf_short_rows[:, None], positions < self.latent_expander.base_length, long_visible
        )
        return memory, visible[:, None, None, :]

    @torch.no_grad()
    def generate(
        self,
        strokes: torch.Tensor | dict[str, Any],
        *,
        valid_mask: torch.Tensor | None = None,
        max_length: int | None = None,
        use_cache: bool = True,
    ) -> GenerationOutput:
        """Reconstruct token sketches without feeding previous target tokens."""

        if not self._uses_token_input or not self.config.decoder_autoregressive:
            raise ValueError("generate requires autoregressive tok-dict configuration")
        if isinstance(strokes, dict):
            batch = strokes
            valid_mask = batch.get("valid_mask", valid_mask)
            tokens = batch["tokens"]
            attention_mask = batch.get("sdpa_mask")
        else:
            tokens = strokes
            attention_mask = None
        if valid_mask is None:
            valid_mask = tokens != self.config.token_dictionary.pad_token_id

        tf_short_rows = self._tf_short_rows(valid_mask, tokens.shape[1])
        _, embedding = self._encode_and_pool(tokens, valid_mask, attention_mask, tf_short_rows)
        input_length = int(valid_mask.sum(dim=1).max().item())
        generation_length = int(max_length or input_length)
        generation_length = min(generation_length, self.config.max_seq_len)
        if generation_length < 2:
            raise ValueError("generation max_length must be at least 2")
        generated = self._generate_from_embedding(
            embedding,
            max_length=generation_length,
            use_cache=use_cache,
            tf_short_rows=tf_short_rows,
        )
        return GenerationOutput(
            tokens=generated,
            lengths=self._generated_lengths(generated),
            embedding=embedding,
        )

    def _generate_from_embedding(
        self,
        embedding: torch.Tensor,
        *,
        max_length: int,
        use_cache: bool,
        tf_short_rows: bool | torch.Tensor,
    ) -> torch.Tensor:
        token_config = self.config.token_dictionary
        batch_size = embedding.shape[0]
        device = embedding.device
        generated = torch.full(
            (batch_size, 1),
            token_config.sos_token_id,
            dtype=torch.long,
            device=device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        memory, cross_attention_mask = self._decoder_memory(embedding, max_length, tf_short_rows)
        caches = None

        for position in range(max_length - 1):
            if use_cache:
                decoder_input = self.target_embedding(
                    generated[:, -1:],
                    position_offset=position,
                )
                decoded, caches = self.decoder.forward_step(
                    decoder_input, memory, caches, cross_attention_mask=cross_attention_mask
                )
            else:
                decoder_input = self.target_embedding(generated)
                decoded = self.decoder(
                    decoder_input,
                    memory,
                    cross_attention_mask=cross_attention_mask,
                    self_attention_is_causal=True,
                )
                decoded = decoded[:, -1:]
            assert self.reconstruction_head is not None
            reconstruction = self.reconstruction_head(decoded)
            logits = reconstruction.token_logits[:, -1].clone()
            logits[:, token_config.pad_token_id] = torch.finfo(logits.dtype).min
            logits[:, token_config.sos_token_id] = torch.finfo(logits.dtype).min
            previous_is_sep = generated[:, -1] == token_config.sep_token_id
            if previous_is_sep.any():
                logits[previous_is_sep, token_config.sep_token_id] = torch.finfo(logits.dtype).min
            next_token = torch.argmax(logits, dim=-1)
            next_token = torch.where(
                finished,
                torch.full_like(next_token, token_config.pad_token_id),
                next_token,
            )
            generated = torch.cat((generated, next_token[:, None]), dim=1)
            finished = finished | (next_token == token_config.eos_token_id)
            if bool(finished.all()):
                break
        return generated

    def _generated_lengths(self, tokens: torch.Tensor) -> torch.Tensor:
        eos = tokens == self.config.token_dictionary.eos_token_id
        positions = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
        sentinel = torch.full_like(positions, tokens.shape[1])
        first_eos = torch.where(eos, positions, sentinel).min(dim=1).values
        return torch.where(
            first_eos < tokens.shape[1],
            first_eos + 1,
            torch.full_like(first_eos, tokens.shape[1]),
        )

    @staticmethod
    def _token_decoder_attention_mask(valid_mask: torch.Tensor) -> torch.Tensor:
        """Combine causal and key-padding visibility into one SDPA mask."""

        if valid_mask.dtype != torch.bool:
            valid_mask = valid_mask.to(dtype=torch.bool)
        if valid_mask.ndim != 2:
            raise ValueError("valid_mask must have shape (batch, sequence)")

        sequence_length = valid_mask.shape[1]
        causal_visibility = torch.ones(
            (sequence_length, sequence_length),
            dtype=torch.bool,
            device=valid_mask.device,
        ).tril()
        padding_visibility = valid_mask[:, None, None, :]
        return (padding_visibility & causal_visibility).contiguous()

    @staticmethod
    def _cross_attention_mask(
        valid_mask: torch.Tensor | None,
        source_length: int,
    ) -> torch.Tensor | None:
        if valid_mask is None:
            return None
        batch_size = valid_mask.shape[0]
        source_mask = valid_mask
        if source_mask.shape[1] < source_length:
            pad = torch.zeros(
                (batch_size, source_length - source_mask.shape[1]),
                dtype=torch.bool,
                device=source_mask.device,
            )
            source_mask = torch.cat([source_mask, pad], dim=1)
        elif source_mask.shape[1] > source_length:
            source_mask = source_mask[:, :source_length]
        return source_mask[:, None, None, :]
