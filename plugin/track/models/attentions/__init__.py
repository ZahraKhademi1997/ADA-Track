# Use global MODELS registry instead of local ASSO_NET
# from .association_network import ASSO_NET, EdgeAugmentedTransformerAssociationLayer
from .association_network import EdgeAugmentedTransformerAssociationLayer
from .detr3d_attention import Detr3DCrossAtten
# Flash attention disabled for better compatibility
# from .flash_attention import FlashAttention, FlashMHA
from .masked_self_attention import MaskedDetectionAndTrackSelfAttention
from .petr_attention import PETRMultiheadAttention, PETRMultiheadRegularAttention