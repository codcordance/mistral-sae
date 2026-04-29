"""
@author Concordance / Remy SIAHAAN
"""
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from typing_extensions import Any

from mistral_sae.common import (
    Device,
    SupportedDecoderImpl,
    SupportedEncoderImpl,
    SupportedEncoderType,
    )
from mistral_sae.decoders import BagDecoder, BaseDecoderModule, SparseDecoder, SparseDecoderOutput, TorchDecoder
from mistral_sae.encoders import (
    BaseEncoderModule,
    DynamicSparseEncoder,
    SparseEncoderOutput,
    TopKSparseEncoder,
    TorchDynamicSparseEncoder,
    TorchTopKSparseEncoder,
    )


class SAE(nn.Module, PyTorchModelHubMixin):
    dimension: int
    latent_dimension: int
    encoder_type: SupportedEncoderType
    encoder_implementation: SupportedEncoderImpl
    decoder_implementation: SupportedDecoderImpl
    topk: int
    topk_aux: int
    topk_apply_relu: bool

    encoder: BaseEncoderModule
    decoder: BaseDecoderModule

    def __init__(
            self,
            dimension: int,
            latent_dimension: int,
            *,
            encoder_type: SupportedEncoderType = "dynamic",
            encoder_implementation: SupportedEncoderImpl = "gather",
            decoder_implementation: SupportedDecoderImpl = "gather",
            topk: int = 64,
            topk_aux: int = 0,
            topk_apply_relu: bool = True,
            bias: bool = True,
            tied_init: bool = True,
            device: Device = None,
            dtype: Any = None,
            ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.dimension = int(dimension)
        self.latent_dimension = int(latent_dimension)
        self.encoder_type = encoder_type
        self.encoder_implementation = encoder_implementation
        self.decoder_implementation = decoder_implementation
        self.topk = int(topk)
        self.topk_aux = int(topk_aux)
        self.topk_apply_relu = bool(topk_apply_relu)

        if self.dimension <= 0:
            raise ValueError(f"`dimension` must be > 0, got {self.dimension}.")
        if self.latent_dimension <= 0:
            raise ValueError(f"`latent_dimension` must be > 0, got {self.latent_dimension}.")
        if self.topk <= 0:
            raise ValueError(f"`topk` must be > 0, got {self.topk}.")
        if self.topk_aux < 0:
            raise ValueError(f"`topk_aux` must be >= 0, got {self.topk_aux}.")
        if encoder_type == "dynamic" and encoder_implementation == "scatter":
            raise ValueError("Dynamic encoder does not support `scatter` implementation.")

        self.encoder = self._build_encoder(
                dimension=self.dimension,
                latent_dimension=self.latent_dimension,
                encoder_type=encoder_type,
                encoder_implementation=encoder_implementation,
                topk=self.topk,
                topk_aux=self.topk_aux,
                topk_apply_relu=self.topk_apply_relu,
                bias=bias,
                **factory_kwargs
                )
        self.decoder = self._build_decoder(
                latent_dimension=self.latent_dimension,
                dimension=self.dimension,
                decoder_implementation=decoder_implementation,
                bias=bias,
                **factory_kwargs
                )

        if tied_init:
            self.reset_parameters()

    @staticmethod
    def _build_encoder(
            *,
            dimension: int,
            latent_dimension: int,
            encoder_type: SupportedEncoderType,
            encoder_implementation: SupportedEncoderImpl,
            topk: int,
            topk_aux: int,
            topk_apply_relu: bool,
            bias: bool,
            device: Device,
            dtype: Any,
            ) -> BaseEncoderModule:
        factory_kwargs = {
            "in_features" : dimension,
            "out_features": latent_dimension,
            "bias"        : bias,
            "device"      : device,
            "dtype"       : dtype
            }

        if encoder_type == "dynamic":
            if encoder_implementation == "torch":
                return TorchDynamicSparseEncoder(
                        **factory_kwargs
                        )
            return DynamicSparseEncoder(
                    kernel=encoder_implementation,
                    **factory_kwargs
                    )

        if encoder_implementation == "torch":
            return TorchTopKSparseEncoder(
                    k=topk,
                    aux_k=topk_aux,
                    apply_relu=topk_apply_relu,
                    **factory_kwargs
                    )
        return TopKSparseEncoder(
                k=topk,
                aux_k=topk_aux,
                apply_relu=topk_apply_relu,
                kernel=encoder_implementation,
                **factory_kwargs
                )

    @staticmethod
    def _build_decoder(
            *,
            latent_dimension: int,
            dimension: int,
            decoder_implementation: SupportedDecoderImpl,
            bias: bool,
            device: Device,
            dtype: Any,
            ) -> BaseDecoderModule:
        factory_kwargs = {
            "in_features" : latent_dimension,
            "out_features": dimension,
            "bias"        : bias,
            "device"      : device,
            "dtype"       : dtype
            }

        if decoder_implementation == "torch":
            return TorchDecoder(**factory_kwargs)
        if decoder_implementation == "bag":
            return BagDecoder(**factory_kwargs)
        return SparseDecoder(**factory_kwargs)

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.encoder_bias is not None:
                self.encoder_bias.zero_()

            if self.decoder_bias is not None:
                self.decoder_bias.zero_()

            enc_weight = self.encoder_weight
            dec_weight_like_enc = self.decoder_weight_as_encoder_layout
            if tuple(dec_weight_like_enc.shape) != tuple(enc_weight.shape):
                raise ValueError(
                        "Encoder/decoder tied init expects same layout shape, got "
                        f"encoder={tuple(enc_weight.shape)} decoder={tuple(dec_weight_like_enc.shape)}."
                        )

            dec_weight_like_enc.copy_(enc_weight)

    def forward(self, x_BD: torch.Tensor) -> tuple[SparseEncoderOutput, SparseDecoderOutput]:
        z = self.encoder(x_BD)
        y = self.decoder(z)
        return z, y

    @property
    def encoder_weight(self) -> torch.nn.Parameter:
        weight = getattr(self.encoder, "weight", None)
        if weight is None:
            raise AttributeError(f"{self.encoder.__class__.__name__} has no `weight` attribute.")
        return weight

    @property
    def encoder_bias(self) -> torch.nn.Parameter | None:
        return getattr(self.encoder, "bias", None)

    @property
    def decoder_weight(self) -> torch.nn.Parameter:
        weight = getattr(self.decoder, "weight", None)
        if weight is None:
            raise AttributeError(f"{self.decoder.__class__.__name__} has no `weight` attribute.")
        return weight

    @property
    def decoder_bias(self) -> torch.nn.Parameter | None:
        return getattr(self.decoder, "bias", None)

    @property
    def decoder_weight_as_encoder_layout(self) -> torch.Tensor:
        if self.decoder.stores_weight_as_transpose:
            return self.decoder_weight
        return self.decoder_weight.transpose(0, 1)
