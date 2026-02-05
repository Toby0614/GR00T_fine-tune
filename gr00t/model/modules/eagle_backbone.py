import os

import torch
from transformers import AutoConfig, AutoModel
from transformers.feature_extraction_utils import BatchFeature


class EagleBackbone(torch.nn.Module):
    def __init__(
        self,
        model_name: str = "nvidia/Eagle-Block2A-2B-v2",
        tune_llm: bool = False,
        tune_visual: bool = False,
        select_layer: int = -1,
        reproject_vision: bool = True,
        use_flash_attention: bool = False,
        projector_dim: int = -1,
        load_bf16: bool = False,
        use_llm_lora: int = 0,
        use_backbone_lora: int = 0,
        tune_top_llm_layers: int = 0,
        trainable_params_fp32: bool = False,
        transformers_loading_kwargs: dict = {},
    ):
        """
        EagleBackbone is to generate n_queries to represent the future action hidden states.
        Args:
            model_name: nvidia/Eagle-Block2A-2B-v2
            tune_llm: whether to tune the LLM model (default: False)
            tune_visual: whether to tune the visual model (default: False)
        """

        super().__init__()
        self.use_llm_lora = use_llm_lora
        self.use_backbone_lora = use_backbone_lora

        if model_name == "nvidia/Eagle-Block2A-2B-v2":
            # Enforce required settings for this backbone.
            use_flash_attention = True
            load_bf16 = True
            eagle_path = os.path.join(os.path.dirname(__file__), "nvidia", "Eagle-Block2A-2B-v2")
            config = AutoConfig.from_pretrained(eagle_path, trust_remote_code=True)
            config.use_llm_lora = use_llm_lora
            config.use_backbone_lora = use_backbone_lora
            self.model = AutoModel.from_config(config, trust_remote_code=True)
        else:
            raise ValueError(f"Model {model_name} not supported")

        # Add attention kwargs
        extra_kwargs = {}
        if use_flash_attention:
            extra_kwargs["attn_implementation"] = "flash_attention_2"
        if load_bf16:
            extra_kwargs["torch_dtype"] = torch.bfloat16

        # needed since we don't use these layers. Also saves compute
        llm_layers = self._get_llm_layers()
        if llm_layers is not None:
            while len(llm_layers) > select_layer:
                llm_layers.pop(-1)
        else:
            print("Warning: Unable to locate LLM layers; skipping layer trimming.")

        self.select_layer = select_layer
        self.set_trainable_parameters(tune_llm, tune_visual, tune_top_llm_layers)
        if load_bf16 and trainable_params_fp32:
            # cast trainable parameters to fp32
            for n, p in self.named_parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.float32)
                    print(f"Casting trainable parameter {n} to fp32")

    def _enable_lora_params(self, module: torch.nn.Module) -> bool:
        """Enable LoRA parameters while keeping base module frozen."""
        enabled = False
        for name, param in module.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
                enabled = True
        return enabled

    def _get_llm_layers(self):
        """Return the list-like layer container for the language model."""
        lm = self.model.language_model
        # Handle PEFT-wrapped models.
        if hasattr(lm, "base_model"):
            base = lm.base_model
            if (
                hasattr(base, "model")
                and hasattr(base.model, "model")
                and hasattr(base.model.model, "layers")
            ):
                return base.model.model.layers
            if hasattr(base, "model") and hasattr(base.model, "layers"):
                return base.model.layers
            if hasattr(base, "layers"):
                return base.layers
        if (
            hasattr(lm, "model")
            and hasattr(lm.model, "model")
            and hasattr(lm.model.model, "layers")
        ):
            return lm.model.model.layers
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
        if hasattr(lm, "layers"):
            return lm.layers
        return None

    def _restrict_lora_to_top_layers(self, llm_layers, tune_top_llm_layers: int):
        """Disable LoRA params for lower LLM layers."""
        if tune_top_llm_layers <= 0 or llm_layers is None:
            return
        if tune_top_llm_layers >= len(llm_layers):
            return
        for layer in llm_layers[:-tune_top_llm_layers]:
            for name, param in layer.named_parameters():
                if "lora_" in name:
                    param.requires_grad = False

    def set_trainable_parameters(self, tune_llm: bool, tune_visual: bool, tune_top_llm_layers: int):
        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        for p in self.parameters():
            p.requires_grad = True
        if not tune_llm:
            self.model.language_model.requires_grad_(False)
            # Re-enable LoRA params if present.
            if self._enable_lora_params(self.model.language_model):
                self.tune_llm = True
        if not tune_visual:
            self.model.vision_model.requires_grad_(False)
            self.model.mlp1.requires_grad_(False)
            # Re-enable LoRA params if present.
            if self._enable_lora_params(self.model.vision_model):
                self.tune_visual = True

        if tune_top_llm_layers > 0:
            llm_layers = self._get_llm_layers()
            if llm_layers is None:
                print("Warning: Unable to locate LLM layers; skipping top-layer tuning.")
            elif self.use_llm_lora:
                self._restrict_lora_to_top_layers(llm_layers, tune_top_llm_layers)
            else:
                for layer in llm_layers[-tune_top_llm_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True

        print(f"Tune backbone llm: {self.tune_llm}")
        print(f"Tune backbone visual: {self.tune_visual}")
        # Check if any parameters are still trainable. If not, print a warning.
        for name, p in self.named_parameters():
            if p.requires_grad:
                print(f"Backbone trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No backbone trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if self.model.language_model and not self.tune_llm:
                self.model.language_model.eval()
            if self.model.vision_model and not self.tune_visual:
                self.model.vision_model.eval()
                self.model.mlp1.eval()

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()
        # 0. Set frozen module to eval
        keys_to_use = ["input_ids", "attention_mask", "pixel_values"]
        vl_input = {k: vl_input[k] for k in keys_to_use}
        outputs = self.model(**vl_input, output_hidden_states=True)
        outputs = outputs["hidden_states"][-1]
        image_mask = vl_input["input_ids"] == self.model.config.image_token_index
        attention_mask = vl_input["attention_mask"] == 1
        return BatchFeature(
            data={
                "backbone_features": outputs,
                "backbone_attention_mask": attention_mask,
                "image_mask": image_mask,
            }
        )  # [B, T2, hidden_size]
