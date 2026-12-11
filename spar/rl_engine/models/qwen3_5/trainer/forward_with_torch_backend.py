from dataclasses import dataclass

import torch

from verl.models.transformers.qwen3_5 import Qwen3_5CausalLMOutputForPPO
from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, ulysses_pad_and_slice_inputs


@dataclass
class HeadLogProbsOutput(Qwen3_5CausalLMOutputForPPO):
    """verl's fused-forward output with the log-probs at the head ids."""

    head_log_probs: torch.FloatTensor | None = None


def _single_pass_get_input_embeds(
    model,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    pixel_values: torch.FloatTensor | None = None,
    pixel_values_videos: torch.FloatTensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Encode image and/or video patches in EXACTLY ONE `model.visual(...)` call per micro-batch.

    Upstream `verl` invokes `model.visual` once for `pixel_values` and a second time for
    `pixel_values_videos`, which deadlocks FSDP2 whenever one DP rank receives images-only while
    another receives images+videos in the same micro-batch. Concatenating `(pixel_values,
    pixel_values_videos)` and `(image_grid_thw, video_grid_thw)` preserves exact per-frame visual
    independence while guaranteeing symmetric FSDP2 collectives across all ranks.
    """
    inputs_embeds = model.get_input_embeddings()(input_ids)

    if pixel_values is not None and pixel_values_videos is not None:
        vis_dtype = model.visual.dtype
        combined_pv = torch.cat([pixel_values.type(vis_dtype), pixel_values_videos.type(vis_dtype)], dim=0)
        combined_grid = torch.cat([image_grid_thw, video_grid_thw], dim=0)
        combined_embeds = model.visual(combined_pv, grid_thw=combined_grid).pooler_output
        merge_sq = int(model.config.vision_config.spatial_merge_size) ** 2
        n_img_feat = int(image_grid_thw.prod(dim=-1).sum().item()) // merge_sq
        image_embeds = combined_embeds[:n_img_feat]
        video_embeds = combined_embeds[n_img_feat:]
    elif pixel_values is not None:
        image_embeds = model.visual(pixel_values.type(model.visual.dtype), grid_thw=image_grid_thw).pooler_output
        video_embeds = None
    elif pixel_values_videos is not None:
        image_embeds = None
        video_embeds = model.visual(
            pixel_values_videos.type(model.visual.dtype), grid_thw=video_grid_thw
        ).pooler_output
    else:
        config = model.config.vision_config
        patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
        dummy_pv = torch.zeros((16, patch_dim), dtype=model.visual.dtype, device=inputs_embeds.device)
        dummy_grid = torch.tensor([[1, 4, 4]], dtype=torch.long, device=inputs_embeds.device)
        dummy_embeds = model.visual(dummy_pv, grid_thw=dummy_grid).pooler_output
        inputs_embeds = inputs_embeds + 0.0 * dummy_embeds.mean()
        image_embeds = None
        video_embeds = None

    if image_embeds is not None:
        mask = input_ids == model.config.image_token_id
        n_image_tokens = int(mask.sum().item())
        if n_image_tokens != image_embeds.shape[0]:
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {image_embeds.shape[0]}"
            )
        image_mask = mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds.to(inputs_embeds.device, inputs_embeds.dtype))

    if video_embeds is not None:
        mask = input_ids == model.config.video_token_id
        n_video_tokens = int(mask.sum().item())
        if n_video_tokens != video_embeds.shape[0]:
            raise ValueError(
                f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {video_embeds.shape[0]}"
            )
        video_mask = mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds.to(inputs_embeds.device, inputs_embeds.dtype))

    if attention_mask is not None:
        attention_mask = attention_mask.to(inputs_embeds.device)

    return {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}


def _single_pass_base_forward(
    self,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    pixel_values: torch.FloatTensor | None = None,
    pixel_values_videos: torch.FloatTensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    **kwargs,
):
    input_kwargs = _single_pass_get_input_embeds(
        self, input_ids, attention_mask, pixel_values, pixel_values_videos, image_grid_thw, video_grid_thw
    )
    # Mirror the upstream base forward: these are consumed here, never forwarded to the language model.
    mm_token_type_ids = kwargs.pop("mm_token_type_ids", None)
    kwargs.pop("mm_encoder_outputs", None)
    if kwargs.get("position_ids") is None:
        kwargs["position_ids"] = self.compute_3d_position_ids(
            input_ids=input_ids,
            inputs_embeds=input_kwargs["inputs_embeds"],
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            past_key_values=kwargs.get("past_key_values"),
            mm_token_type_ids=mm_token_type_ids,
        )
    kwargs.update(input_kwargs)
    return self.language_model(input_ids=None, **kwargs)


class ForwardWithTorchBackend:
    """Qwen3.5's fused forward on the torch backend: the fp32 head's log-probs and entropy, the logits never stored."""

    @classmethod
    def install(cls, model_cls: type, base_model_cls: type | None = None) -> None:
        """Replace the model class's fused torch forward (and optional single-pass visual base forward)."""
        model_cls.forward = cls.forward
        if base_model_cls is not None:
            base_model_cls.forward = _single_pass_base_forward

    @staticmethod
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        labels: torch.LongTensor | None = None,
        temperature: float = 1.0,
        shift_labels: torch.LongTensor | None = None,
        shift_loss_mask: torch.Tensor | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        head_ids: torch.LongTensor | None = None,
        **kwargs,
    ) -> HeadLogProbsOutput:
        if cu_seqlens is not None:
            kwargs["cu_seqlens"] = cu_seqlens
        if cu_seqlens_cpu is not None:
            kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu

        outputs = self.model(input_ids, **kwargs)
        hidden_states = outputs[0]

        # the labels the log-probs are taken at: the shifted ones when given, else labels or input_ids rolled by one
        if shift_labels is not None:
            rolled_labels = shift_labels
        elif labels is not None:
            rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
        elif input_ids is not None:
            rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
        else:
            raise RuntimeError("To use forward_with_torch_backend, either labels or input_ids must be provided.")

        ulysses_sequence_parallel_size = get_ulysses_sequence_parallel_world_size()
        if shift_labels is None and ulysses_sequence_parallel_size > 1:
            rolled_labels, _, _ = ulysses_pad_and_slice_inputs(
                rolled_labels, position_ids_rmpad=None, sp_size=ulysses_sequence_parallel_size
            )

        # fp32 logits, never stored whole: the labels' log-probs and those of head_ids (score centering's rollout head)
        ids = rolled_labels.unsqueeze(-1)
        if head_ids is not None:
            ids = torch.cat([ids, head_ids.to(ids.dtype)], dim=-1)
        if shift_loss_mask is not None and head_ids is None:
            active_idx = torch.nonzero(shift_loss_mask.reshape(-1).bool(), as_tuple=False).squeeze(-1)
            log_probs, entropy = self.lm_head(
                hidden_states.flatten(0, 1),
                ids=ids.flatten(0, 1),
                temperature=temperature,
                active_idx=active_idx,
                compute_entropy=False,
            )
        else:
            log_probs, entropy = self.lm_head(hidden_states.flatten(0, 1), ids=ids.flatten(0, 1), temperature=temperature)
        log_probs = log_probs.view(ids.shape)

        return HeadLogProbsOutput(
            log_probs=log_probs[..., 0].contiguous(),  # gathered over the SP group, which needs it contiguous
            entropy=entropy.view(rolled_labels.shape),
            head_log_probs=None if head_ids is None else log_probs[..., 1:],
            hidden_states=outputs.hidden_states,
        )
