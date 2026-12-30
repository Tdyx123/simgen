"""Mesh-only SAM 3D Objects worker. Uses upstream neural networks, not its renderer."""

import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / ".models/code"
os.environ.update(LIDRA_SKIP_INIT="1", ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="sdpa")
sys.path[:0] = [str(ROOT / ".samdeps"), str(CODE / "sam-3d-objects-main"), str(CODE)]


def construct(cfg):
    """Keep the trusted release configuration local, including its DINO backbone."""
    from hydra.utils import instantiate

    def adapt(x):
        if isinstance(x, list):
            for a in x:
                adapt(a)
        elif isinstance(x, dict):
            name = x.get("_target_", "")
            if name and not name.startswith(
                ("sam3d_objects.", "torchvision.transforms.")
            ):
                raise ValueError(f"Unexpected SAM config class {name}")
            if name.endswith(".dino.Dino"):
                # Both official generator checkpoints include the encoder parameters.
                x.update(
                    source="local",
                    repo_or_dir=str(CODE / "dinov2-main"),
                    backbone_kwargs={"pretrained": False},
                )
            for a in x.values():
                adapt(a)

    adapt(cfg)
    return instantiate(cfg, _convert_="all")


class Pipeline:
    def __init__(self, root):
        self.path = Path(root) / "checkpoints"
        self.config = yaml.safe_load((self.path / "pipeline.yaml").read_text())
        self.timings = {}

    def load(self, name, part=None):
        print("Loading", name, part, flush=True)
        cfg = yaml.safe_load((self.path / f"{name}.yaml").read_text())
        if name == "slat_decoder_mesh":
            cfg["device"] = "cpu"
        state = torch.load(
            self.path / f"{name}.ckpt", map_location="cpu", weights_only=True, mmap=True
        )
        if part:
            cfg = cfg["module"][part]["backbone"]
            prefix = "_base_models." + part + "."
            state = {
                k[len(prefix) :]: v
                for k, v in state["state_dict"].items()
                if k.startswith(prefix)
            }
        model = construct(cfg)
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False).eval()
        if part == "condition_embedder":
            model.half()
        return model.cuda()

    def stage(self, name, work, items):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        work(items)
        torch.cuda.synchronize()
        self.timings[name] = dict(
            seconds=time.monotonic() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        print(name, self.timings[name], flush=True)

    def pointmaps(self, items):
        from moge.model.v1 import MoGeModel

        model = (
            MoGeModel.from_pretrained(str(ROOT / ".models/moge-vitl.pt")).cuda().eval()
        )
        for item in items:
            points = model.infer(item["image"].cuda(), force_projection=False)["points"]
            item["points"] = (
                (points * points.new_tensor([-1, -1, 1])).permute(2, 0, 1).cpu()
            )

    def encode(self, items, kind):
        prep = construct(self.config[kind + "_preprocessor"])
        encoder = self.load(kind + "_generator", "condition_embedder")
        for item in items:
            inp = prep._process_image_mask_pointmap_mess(
                item["image"], item["mask"], item["points"] if kind == "ss" else None
            )
            keys = ["image", "mask", "rgb_image", "rgb_image_mask"]
            if kind == "ss":
                keys += ["pointmap", "rgb_pointmap"]
            batch = {k: inp[k][None].cuda() for k in keys}
            with torch.autocast("cuda", dtype=torch.float16):
                item["tokens"] = encoder(**batch)

    def generate(self, items, kind):
        gen = self.load(kind + "_generator", "generator")
        gen.no_shortcut = True
        gen.inference_steps = 25
        gen.reverse_fn.strength = self.config.get(
            kind + "_cfg_strength", 7 if kind == "ss" else 5
        )
        gen.reverse_fn.interval = [0, 500]
        gen.rescale_t = self.config.get(kind + "_rescale_t", 3)
        if kind == "ss":
            gen.reverse_fn.strength_pm = 0.0
            modules = gen.reverse_fn.backbone.latent_mapping
            shape = {
                k: (1, v.pos_emb.shape[0], v.input_layer.in_features)
                for k, v in modules.items()
            }
        for item in items:
            torch.manual_seed(42)
            tokens = item.pop("tokens")
            with torch.autocast("cuda", dtype=torch.float16):
                if kind == "ss":
                    item["latent"] = gen(shape, tokens.device, tokens)["shape"]
                else:
                    coords = item["coords"]
                    item["latent"] = gen(
                        (1, len(coords), 8), tokens.device, tokens, coords.cpu().numpy()
                    )[0]

    def occupancy(self, items):
        import torch.nn.functional as F

        decoder = self.load("ss_decoder")
        for item in items:
            latent = item.pop("latent").permute(0, 2, 1).reshape(1, 8, 16, 16, 16)
            with torch.autocast("cuda", dtype=torch.float16):
                inside = decoder(latent) > 0
            # Keep the surface shell only, as in the upstream pipeline.
            counts = F.conv3d(
                inside.float(), torch.ones(1, 1, 3, 3, 3, device="cuda"), padding=1
            )
            coords = torch.argwhere(inside & (counts < 27))[:, [0, 2, 3, 4]].int()
            if not len(coords):
                raise ValueError("Empty sparse shape")
            while len(coords) > 16000:
                coords = torch.unique(16 + coords // 2, dim=0)
                coords[:, 0] = 0
            item["coords"] = coords
            print(item["name"], len(coords), "surface cells", flush=True)

    def mesh(self, items):
        from sam3d_objects.model.backbone.tdfy_dit.modules import sparse

        decoder = self.load("slat_decoder_mesh")
        # The 256^3 FlexiCubes field alone exceeds 7 GiB during normalization.
        # Leave the learned sparse decoder on CUDA, extract the surface on CPU.
        extractor = decoder.mesh_extractor

        def cpu_surface(cubes, training=False):
            return extractor(
                SimpleNamespace(
                    coords=cubes.coords.cpu(), feats=cubes.feats.float().cpu()
                ),
                training=False,
            )

        decoder.mesh_extractor = cpu_surface
        for item in items:
            print("Decoding", item["name"], flush=True)
            latent = item.pop("latent").float()
            latent = latent * latent.new_tensor(
                self.config["slat_std"]
            ) + latent.new_tensor(self.config["slat_mean"])
            x = sparse.SparseTensor(coords=item.pop("coords"), feats=latent)
            output = decoder(x)[0]
            if not output.success:
                raise ValueError("Empty output mesh")
            np.savez_compressed(
                item["output"],
                vertices=output.vertices.float().cpu().numpy(),
                faces=output.faces.cpu().numpy(),
                colors=output.vertex_attrs[:, :3].float().cpu().numpy(),
            )

    def run(self, manifest):
        from PIL import Image

        items = json.loads(manifest.read_text())
        for item in items:
            rgba = (
                torch.from_numpy(
                    np.array(Image.open(item["rgba"]).convert("RGBA"))
                ).permute(2, 0, 1)
                / 255.0
            )
            item.update(image=rgba[:3], mask=rgba[3:])
        for item in items:
            item["cache"] = Path(item["output"]).with_suffix(".latent.npz")
        pending = [item for item in items if not item["cache"].exists()]
        if pending:
            self.stage("moge", self.pointmaps, pending)
            for kind in ("ss", "slat"):
                self.stage(
                    kind + "_encode", lambda batch: self.encode(batch, kind), pending
                )
                self.stage(
                    kind + "_generate",
                    lambda batch: self.generate(batch, kind),
                    pending,
                )
                if kind == "ss":
                    self.stage("ss_decode", self.occupancy, pending)
            for item in pending:
                np.savez(
                    item["cache"],
                    coords=item["coords"].cpu().numpy(),
                    latent=item["latent"].float().cpu().numpy(),
                )
        for item in items:
            with np.load(item["cache"]) as cache:
                item.update(
                    coords=torch.from_numpy(cache["coords"]).cuda(),
                    latent=torch.from_numpy(cache["latent"]).cuda(),
                )
        self.stage("slat_decode", self.mesh, items)
        manifest.with_suffix(".metrics.json").write_text(
            json.dumps(self.timings, indent=2)
        )


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    torch.cuda.set_device(int(sys.argv[3]))
    with torch.no_grad():
        Pipeline(sys.argv[1]).run(Path(sys.argv[2]))
