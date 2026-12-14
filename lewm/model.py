"""Build LeWM exactly as the official release does, without its training framework.

Mirrors `config/train/model/lewm.yaml` in lucas-maes/le-wm. The encoder is what
`stable_pretraining.backbone.utils.vit_hf(size="tiny", ...)` constructs.
"""

import torch
from torch import nn
from transformers import ViTConfig, ViTModel

from lewm.upstream.jepa import JEPA
from lewm.upstream.module import ARPredictor, Embedder, MLP, SIGReg


def build_model(cfg: dict) -> JEPA:
    m, dim = cfg["model"], cfg["model"]["embed_dim"]
    encoder = ViTModel(
        ViTConfig(
            hidden_size=dim,
            num_hidden_layers=m["encoder_depth"],
            num_attention_heads=m["encoder_heads"],
            intermediate_size=dim * 4,
            image_size=cfg["img_size"],
            patch_size=m["patch_size"],
        ),
        add_pooling_layer=False,
        use_mask_token=False,
    )
    predictor = ARPredictor(
        num_frames=cfg["history_size"],
        input_dim=dim,
        hidden_dim=dim,
        output_dim=dim,
        **m["predictor"],
    )
    action_encoder = Embedder(
        input_dim=cfg["frameskip"] * cfg["action_dim"], emb_dim=dim
    )

    def projector():
        return MLP(
            input_dim=dim,
            output_dim=dim,
            hidden_dim=m["projector_hidden_dim"],
            norm_fn=nn.BatchNorm1d,
        )

    return JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector(),
        pred_proj=projector(),
    )


def build_sigreg(cfg: dict) -> SIGReg:
    return SIGReg(knots=cfg["loss"]["knots"], num_proj=cfg["loss"]["num_proj"])


def lewm_loss(model: JEPA, sigreg: SIGReg, pixels, action, cfg: dict) -> dict:
    """The official `lejepa_forward` from le-wm `train.py`, minus the logging.

    pixels: (B, T, 3, H, W) preprocessed frames; action: (B, T, frameskip * action_dim).
    """
    ctx_len, n_preds = cfg["history_size"], cfg["num_preds"]
    out = model.encode({"pixels": pixels, "action": action})
    emb, act_emb = out["emb"], out["act_emb"]
    pred_emb = model.predict(emb[:, :ctx_len], act_emb[:, :ctx_len])
    pred_loss = (pred_emb - emb[:, n_preds:]).pow(2).mean()
    sigreg_loss = sigreg(emb.transpose(0, 1))
    loss = pred_loss + cfg["loss"]["sigreg_weight"] * sigreg_loss
    return {"loss": loss, "pred_loss": pred_loss, "sigreg_loss": sigreg_loss, "emb": emb}


def load_weights(model: JEPA, path: str) -> dict:
    """Load a state dict (ours or the authors' `weights.pt`); returns any extras we saved."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return ckpt if "model" in ckpt else {}
