import torch

from spar.edge_5090d.cuda_extension import CudaExtension


class RtxBlackwellNvfp4Extension(CudaExtension):
    """The decode megakernel of spar/edge_5090d/kernels/nvfp4_27b/csrc/ as torch.ops.spar_edge_5090d_nvfp4_27b, built at first
    use."""

    OP_NAMESPACE = "spar_edge_5090d_nvfp4_27b"
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces
    # no -std: torch adds the C++ standard its headers need
    CUDA_FLAGS = ("-O3", "-lineinfo", "--expt-relaxed-constexpr")
    LINK_FLAGS = ()

    @staticmethod
    def register_fakes() -> None:
        # the draft's dequantization, in the draft model vLLM compiles
        torch.library.register_fake("spar_edge_5090d_nvfp4_27b::nvfp4_dequant")(
            lambda codes, scales, gs: codes.new_empty((codes.shape[0], 2 * codes.shape[1]), dtype=torch.bfloat16)
        )
