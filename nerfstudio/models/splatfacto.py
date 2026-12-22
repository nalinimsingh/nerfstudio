# ruff: noqa: E741
# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Gaussian Splatting implementation that combines many recent advancements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple, Type, Union

import numpy as np
import torch
from gsplat.cuda_legacy._torch_impl import quat_to_rotmat

try:
    from gsplat.rendering import rasterization
except ImportError:
    print("Please install gsplat>=1.0.0")
from gsplat.cuda_legacy._wrapper import num_sh_bases
from pytorch_msssim import SSIM
from torch.nn import Parameter
from torch.nn import MSELoss

from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.utils import writer
from nerfstudio.utils.colors import get_color
from nerfstudio.utils.misc import torch_compile
from nerfstudio.utils.rich_utils import CONSOLE


def random_quat_tensor(N):
    """
    Defines a random quaternion tensor of shape (N, 4)
    """
    u = torch.rand(N)
    v = torch.rand(N)
    w = torch.rand(N)
    return torch.stack(
        [
            torch.sqrt(1 - u) * torch.sin(2 * math.pi * v),
            torch.sqrt(1 - u) * torch.cos(2 * math.pi * v),
            torch.sqrt(u) * torch.sin(2 * math.pi * w),
            torch.sqrt(u) * torch.cos(2 * math.pi * w),
        ],
        dim=-1,
    )


def RGB2SH(rgb):
    """
    Converts from RGB values [0,1] to the 0th spherical harmonic coefficient
    """
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def SH2RGB(sh):
    """
    Converts from the 0th spherical harmonic coefficient to RGB values [0,1]
    """
    C0 = 0.28209479177387814
    return sh * C0 + 0.5


def resize_image(image: torch.Tensor, d: int):
    """
    Downscale images using the same 'area' method in opencv

    :param image shape [H, W, C]
    :param d downscale factor (must be 2, 4, 8, etc.)

    return downscaled image in shape [H//d, W//d, C]
    """
    import torch.nn.functional as tf

    image = image.to(torch.float32)
    weight = (1.0 / (d * d)) * torch.ones((1, 1, d, d), dtype=torch.float32, device=image.device)
    return tf.conv2d(image.permute(2, 0, 1)[:, None, ...], weight, stride=d).squeeze(1).permute(1, 2, 0)


@torch_compile()
def get_viewmat(optimized_camera_to_world):
    """
    function that converts c2w to gsplat world2camera matrix, using compile for some speed
    """
    R = optimized_camera_to_world[:, :3, :3]  # 3 x 3
    T = optimized_camera_to_world[:, :3, 3:4]  # 3 x 1
    # flip the z and y axes to align with gsplat conventions
    R = R * torch.tensor([[[1, -1, -1]]], device=R.device, dtype=R.dtype)
    # analytic matrix inverse to get world2camera matrix
    R_inv = R.transpose(1, 2)
    T_inv = -torch.bmm(R_inv, T)
    viewmat = torch.zeros(R.shape[0], 4, 4, device=R.device, dtype=R.dtype)
    viewmat[:, 3, 3] = 1.0  # homogenous
    viewmat[:, :3, :3] = R_inv
    viewmat[:, :3, 3:4] = T_inv
    return viewmat


@dataclass
class SplatfactoModelConfig(ModelConfig):
    """Splatfacto Model Config, nerfstudio's implementation of Gaussian Splatting"""

    _target: Type = field(default_factory=lambda: SplatfactoModel)
    warmup_length: int = 500
    """period of steps where refinement is turned off"""
    refine_every: int = 1000
    """period of steps where gaussians are culled and densified"""
    resolution_schedule: int = 3000
    """training starts at 1/d resolution, every n steps this is doubled"""
    background_color: Literal["random", "black", "white"] = "black"
    """Whether to randomize the background color."""
    num_downscales: int = 0
    """at the beginning, resolution is 1/2^d, where d is this number"""
    force_isotropic: bool = True
    """whether to keep isotropic Gaussians"""
    cull_alpha_thresh: float = 1.0
    """Final opacity cull threshold at the end of the schedule (see ``cull_alpha_thresh_start``)."""
    cull_alpha_thresh_start: Optional[float] = 0.0
    """Initial opacity cull threshold at step 0 of the schedule. ``None`` keeps the threshold
    fixed at ``cull_alpha_thresh``."""
    cull_alpha_schedule_steps: int = 0
    """Total steps (including warmup) over which to ramp the cull threshold. ``0`` (default)
    ramps from step 0 until ``stop_split_at``."""
    cull_scale_thresh: float = 0.009
    """threshold of scale for culling huge gaussians"""
    continue_cull_post_densification: bool = True
    """If True, continue to cull gaussians post refinement"""
    continuous_opacity_cull: bool = True
    """If True, cull gaussians below cull_alpha_thresh after every training step once warmup
    ends. If False, opacity culling only runs at refinement steps."""
    reset_alpha_every: int = 10000
    """Every this many refinement steps, reset the alpha"""
    densify_grad_thresh: float = 1.0
    """threshold of 2D positional gradient norm for densifying gaussians
    (see ``split_requires_high_grad`` and ``duplicate_gaussians``)"""
    densify_size_thresh: float = 0.013
    """gaussians larger than this are split; smaller ones are duplicated if ``duplicate_gaussians``"""
    split_requires_high_grad: bool = False
    """If True, only split gaussians whose average 2D positional gradient exceeds ``densify_grad_thresh``."""
    n_split_samples: int = 7
    """number of samples to split gaussians into"""
    duplicate_gaussians: bool = False
    """If True, duplicate small gaussians whose average 2D positional gradient exceeds ``densify_grad_thresh``."""
    sh_degree_interval: int = 1000
    """every n intervals turn on another sh degree"""
    cull_screen_size: float = 0.15
    """if a gaussian is more than this percent of screen space, cull it"""
    split_screen_size: float = 0.05
    """if a gaussian is more than this percent of screen space, split it"""
    stop_screen_size_at: int = 4000
    """stop culling/splitting at this step WRT screen size of gaussians"""
    random_init: bool = False
    """whether to initialize the positions uniformly randomly (not SFM points)"""
    num_random: int = 100000
    """Number of gaussians to initialize if random init / non-seed locations are used"""
    random_scale: float = 1.0
    "Size of the cube to initialize random gaussians within"
    seed_locations: bool = True
    """If True and seed points are available (and ``random_init`` is False), initialize means from seed XYZ.
    If False, initialize means randomly in ``random_scale`` (same as ``random_init``)."""
    seed_scales: bool = True
    """If True, initialize scales from ``seed_scale_log``. If False, estimate scales from k-nearest neighbors."""
    seed_scale_log: float = -5.25
    """Log-scale (stored parameter) used when ``seed_scales`` is True."""
    seed_opacities: bool = True
    """If True and seed opacities are in metadata (and seed locations are used), initialize from them.
    If False, use ``opacity_init`` for all points."""
    opacity_init: float = 5.0
    """Initial opacity of gaussians when ``seed_opacities`` is False or seed opacities are unavailable"""
    cluster_gaussians: bool = True
    """If True, cluster gaussians based on their distances"""
    cluster_threshold: float = 0.015
    """Final clustering distance threshold at the end of the schedule."""
    cluster_threshold_start: Optional[float] = None
    """Initial clustering threshold at step 0 of the schedule. Ramps linearly to
    ``cluster_threshold``. ``None`` (default) keeps the threshold fixed at ``cluster_threshold``."""
    cluster_threshold_schedule_steps: int = 0
    """Total steps over which to ramp the clustering threshold. ``0`` (default)
    ramps from step 0 until ``stop_split_at``."""
    random_add_count: int = 0
    """Gaussians added at random positions inside the particle at each refinement
    before ``random_add_stop_at``. ``0`` (default) disables insertion."""
    random_add_stop_at: int = 10000
    """Stop random insertion at this step."""
    random_add_min_distance: float = 0.015
    """A random position is kept only if its nearest existing Gaussian is at least this far
    away, so insertions land in gaps rather than on existing atoms."""
    random_add_max_distance: float = 0.03
    """A random position is kept only if its nearest existing Gaussian is within this distance,
    so insertions stay inside the particle."""
    support_cull: bool = False
    """If True, at each refinement delete Gaussians whose center projects outside the particle
    support in any training view. Centers that fall outside a view's frame are not counted."""
    support_threshold_fraction: float = 0.05
    """A pixel is in a view's support if the smoothed projection exceeds this fraction of its peak."""
    support_smoothing_px: float = 2.0
    """Gaussian smoothing (pixels) applied to each projection before thresholding."""
    support_dilation_px: int = 3
    """Dilation (pixels) applied to each support mask after filling holes."""
    ssim_lambda: float = 0.0
    """weight of ssim loss"""
    stop_split_at: int = 100000
    """stop splitting at this step"""
    sh_degree: int = 3
    """maximum degree of spherical harmonics to use"""
    use_scale_regularization: bool = False
    """If enabled, a scale regularization introduced in PhysGauss (https://xpandora.github.io/PhysGaussian/) is used for reducing huge spikey gaussians."""
    max_gauss_ratio: float = 10.0
    """threshold of ratio of gaussian max to min scale before applying regularization
    loss from the PhysGaussian paper
    """
    output_depth_during_training: bool = False
    """If True, output depth during training. Otherwise, only output depth during evaluation."""
    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    """
    Classic mode of rendering will use the EWA volume splatting with a [0.3, 0.3] screen space blurring kernel. This
    approach is however not suitable to render tiny gaussians at higher or lower resolution than the captured, which
    results "aliasing-like" artifacts. The antialiased mode overcomes this limitation by calculating compensation factors
    and apply them to the opacities of gaussians to preserve the total integrated density of splats.

    However, PLY exported with antialiased rasterize mode is not compatible with classic mode. Thus many web viewers that
    were implemented for classic mode can not render antialiased mode PLY properly without modifications.
    """
    camera_optimizer: CameraOptimizerConfig = field(default_factory=lambda: CameraOptimizerConfig(mode="off"))
    """Config of the camera optimizer to use"""
    camera_optimizer_start_at: int = 0
    """Only apply and optimize camera pose refinements once ``step >=`` this value."""


class SplatfactoModel(Model):
    """Nerfstudio's implementation of Gaussian Splatting

    Args:
        config: Splatfacto configuration to instantiate model
    """

    config: SplatfactoModelConfig

    def __init__(
        self,
        *args,
        seed_points: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ):
        self.seed_points = seed_points
        super().__init__(*args, **kwargs)

    def populate_modules(self):
        use_seed_locations = (
            self.seed_points is not None
            and not self.config.random_init
            and self.config.seed_locations
        )
        if use_seed_locations:
            means = torch.nn.Parameter(self.seed_points[0])  # (Location, Color)
        else:
            means = torch.nn.Parameter((torch.rand((self.config.num_random, 3)) - 0.5) * self.config.random_scale)
        self.xys_grad_norm = None
        self.max_2Dsize = None
        if self.config.seed_scales:
            log_scale = torch.full((means.shape[0], 1), self.config.seed_scale_log)
        else:
            # average distance to the three nearest neighbors
            distances, _ = self.k_nearest_sklearn(means.data, 3)
            log_scale = torch.log(torch.from_numpy(distances).mean(dim=-1, keepdim=True))
        if self.config.force_isotropic:
            scale = torch.nn.Parameter(log_scale)
            scales = None
        else:
            scale = None
            scales = torch.nn.Parameter(log_scale.repeat(1, 3))
        num_points = means.shape[0]
        quats = torch.nn.Parameter(random_quat_tensor(num_points))
        dim_sh = num_sh_bases(self.config.sh_degree)

        if (
            use_seed_locations
            # We can have colors without points.
            and self.seed_points[1].shape[0] > 0
        ):
            shs = torch.zeros((self.seed_points[1].shape[0], dim_sh, 3)).float().cuda()
            if self.config.sh_degree > 0:
                shs[:, 0, :3] = RGB2SH(self.seed_points[1] / 255)
                shs[:, 1:, 3:] = 0.0
            else:
                CONSOLE.log("use color only optimization with sigmoid activation")
                shs[:, 0, :3] = torch.logit(self.seed_points[1] / 255, eps=1e-10)
            features_dc = torch.nn.Parameter(shs[:, 0, :])
            features_rest = torch.nn.Parameter(shs[:, 1:, :])
        else:
            features_dc = torch.tensor(torch.ones(num_points, 3))
            features_rest = torch.tensor(torch.zeros((num_points, dim_sh - 1, 3)))

        metadata = self.kwargs.get("metadata") or {}
        seed_opacity = metadata.get("points3D_opacity")
        use_seed_opacities = self.config.seed_opacities and use_seed_locations
        if use_seed_opacities and seed_opacity is None:
            CONSOLE.log(
                "seed_opacities is set but the dataset has no seed opacities (opacities_file_path); "
                f"using opacity_init={self.config.opacity_init}"
            )
            use_seed_opacities = False
        if use_seed_opacities:
            opacities = torch.nn.Parameter(
                torch.as_tensor(seed_opacity, dtype=torch.float32).reshape(num_points, 1)
            )
        else:
            opacities = torch.nn.Parameter(self.config.opacity_init * torch.ones(num_points, 1))
        gauss_param_dict = {
            "means": means,
            "quats": quats,
            "features_dc": features_dc,
            "features_rest": features_rest,
            "opacities": opacities,
        }
        if self.config.force_isotropic:
            gauss_param_dict["scale"] = scale
        else:
            gauss_param_dict["scales"] = scales
        self.gauss_params = torch.nn.ParameterDict(gauss_param_dict)

        self.camera_optimizer: CameraOptimizer = self.config.camera_optimizer.setup(
            num_cameras=self.num_train_data, device="cpu"
        )

        # metrics
        from torchmetrics.image import PeakSignalNoiseRatio
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True)
        self.l2 = MSELoss()
        self.step = 0

        self.crop_box: Optional[OrientedBox] = None
        if self.config.background_color == "random":
            self.background_color = torch.tensor(
                [0.1490, 0.1647, 0.2157]
            )  # This color is the same as the default background color in Viser. This would only affect the background color when rendering.
        else:
            self.background_color = get_color(self.config.background_color)

    @property
    def colors(self):
        if self.config.sh_degree > 0:
            return SH2RGB(self.features_dc)
        else:
            return torch.sigmoid(self.features_dc)

    @property
    def shs_0(self):
        return self.features_dc

    @property
    def shs_rest(self):
        return self.features_rest

    @property
    def num_points(self):
        return self.means.shape[0]

    @property
    def means(self):
        return self.gauss_params["means"]

    @property
    def scales(self):
        if self.config.force_isotropic:
            return self.gauss_params["scale"].repeat(1, 3)
        return self.gauss_params["scales"]

    @property
    def quats(self):
        return self.gauss_params["quats"]

    @property
    def features_dc(self):
        return self.gauss_params["features_dc"]

    @property
    def features_rest(self):
        return self.gauss_params["features_rest"]

    @property
    def opacities(self):
        return self.gauss_params["opacities"]

    def load_state_dict(self, dict, **kwargs):  # type: ignore
        # resize the parameters to match the new number of points
        self.step = 30000
        if "means" in dict:
            # For backwards compatibility, we remap the names of parameters from
            # means->gauss_params.means since old checkpoints have that format
            for p in ["means", "scales", "scale", "quats", "features_dc", "features_rest", "opacities"]:
                if p in dict:
                    dict[f"gauss_params.{p}"] = dict[p]

        # Isotropic checkpoints may store only ``scale`` (optimised param) or
        # only ``scales`` (legacy); the model stores ``scale`` and derives ``scales``.
        if self.config.force_isotropic:
            has_scale = "gauss_params.scale" in dict
            has_scales = "gauss_params.scales" in dict
            if has_scales and not has_scale:
                dict["gauss_params.scale"] = dict["gauss_params.scales"][:, :1].clone()
            if "gauss_params.scales" in dict:
                del dict["gauss_params.scales"]

        newp = dict["gauss_params.means"].shape[0]
        for name, param in self.gauss_params.items():
            old_shape = param.shape
            new_shape = (newp,) + old_shape[1:]
            self.gauss_params[name] = torch.nn.Parameter(torch.zeros(new_shape, device=self.device))
        super().load_state_dict(dict, **kwargs)

    def k_nearest_sklearn(self, x: torch.Tensor, k: int, exclude_self: bool = True):
        """
            Find k-nearest neighbors using sklearn's NearestNeighbors.
        x: The data tensor of shape [num_samples, num_features]
        k: The number of neighbors to retrieve
        """
        # Convert tensor to numpy array
        x_np = x.cpu().numpy()

        # Build the nearest neighbors model
        from sklearn.neighbors import NearestNeighbors

        nn_model = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", metric="euclidean").fit(x_np)

        # Find the k-nearest neighbors
        distances, indices = nn_model.kneighbors(x_np)

        # Exclude the point itself from the result and return
        if exclude_self:
            return distances[:, 1:].astype(np.float32), indices[:, 1:].astype(np.float32)
        else:
            return distances.astype(np.float32), indices.astype(np.float32)

    def remove_from_optim(self, optimizer, deleted_mask, new_params):
        """removes the deleted_mask from the optimizer provided"""
        assert len(new_params) == 1
        # assert isinstance(optimizer, torch.optim.Adam), "Only works with Adam"

        param = optimizer.param_groups[0]["params"][0]
        param_state = optimizer.state[param]
        del optimizer.state[param]

        # Modify the state directly without deleting and reassigning.
        if "exp_avg" in param_state:
            param_state["exp_avg"] = param_state["exp_avg"][~deleted_mask]
            param_state["exp_avg_sq"] = param_state["exp_avg_sq"][~deleted_mask]

        # Update the parameter in the optimizer's param group.
        del optimizer.param_groups[0]["params"][0]
        del optimizer.param_groups[0]["params"]
        optimizer.param_groups[0]["params"] = new_params
        optimizer.state[new_params[0]] = param_state

    def remove_from_all_optim(self, optimizers, deleted_mask):
        param_groups = self.get_gaussian_param_groups()
        for group, param in param_groups.items():
            self.remove_from_optim(optimizers.optimizers[group], deleted_mask, param)
        torch.cuda.empty_cache()

    def dup_in_optim(self, optimizer, dup_mask, new_params, n=2):
        """adds the parameters to the optimizer"""
        param = optimizer.param_groups[0]["params"][0]
        param_state = optimizer.state[param]
        if "exp_avg" in param_state:
            repeat_dims = (n,) + tuple(1 for _ in range(param_state["exp_avg"].dim() - 1))
            param_state["exp_avg"] = torch.cat(
                [
                    param_state["exp_avg"],
                    torch.zeros_like(param_state["exp_avg"][dup_mask.squeeze()]).repeat(*repeat_dims),
                ],
                dim=0,
            )
            param_state["exp_avg_sq"] = torch.cat(
                [
                    param_state["exp_avg_sq"],
                    torch.zeros_like(param_state["exp_avg_sq"][dup_mask.squeeze()]).repeat(*repeat_dims),
                ],
                dim=0,
            )
        del optimizer.state[param]
        optimizer.state[new_params[0]] = param_state
        optimizer.param_groups[0]["params"] = new_params
        del param

    def dup_in_all_optim(self, optimizers, dup_mask, n):
        param_groups = self.get_gaussian_param_groups()
        for group, param in param_groups.items():
            self.dup_in_optim(optimizers.optimizers[group], dup_mask, param, n)

    def after_train(self, step: int):
        assert step == self.step
        # to save some training time, we no longer need to update those stats post refinement
        if self.step >= self.config.stop_split_at:
            return
        with torch.no_grad():
            # keep track of a moving average of grad norms
            visible_mask = (self.radii > 0).flatten()
            grads = self.xys.absgrad[0][visible_mask].norm(dim=-1)  # type: ignore
            # print(f"grad norm min {grads.min().item()} max {grads.max().item()} mean {grads.mean().item()} size {grads.shape}")
            if self.xys_grad_norm is None:
                self.xys_grad_norm = torch.zeros(self.num_points, device=self.device, dtype=torch.float32)
                self.vis_counts = torch.ones(self.num_points, device=self.device, dtype=torch.float32)
            assert self.vis_counts is not None
            self.vis_counts[visible_mask] += 1
            self.xys_grad_norm[visible_mask] += grads
            # update the max screen size, as a ratio of number of pixels
            if self.max_2Dsize is None:
                self.max_2Dsize = torch.zeros_like(self.radii, dtype=torch.float32)
            newradii = self.radii.detach()[visible_mask]
            self.max_2Dsize[visible_mask] = torch.maximum(
                self.max_2Dsize[visible_mask],
                newradii / float(max(self.last_size[0], self.last_size[1])),
            )

    def set_crop(self, crop_box: Optional[OrientedBox]):
        self.crop_box = crop_box

    def set_background(self, background_color: torch.Tensor):
        assert background_color.shape == (3,)
        self.background_color = background_color

    def refinement_after(self, optimizers: Optimizers, step):
        assert step == self.step
        if self.step <= self.config.warmup_length:
            return
        with torch.no_grad():
            # Offset all the opacity reset logic by refine_every so that we don't
            # save checkpoints right when the opacity is reset (saves every 2k)
            # then cull
            # only split/cull if we've seen every image since opacity reset
            reset_interval = self.config.reset_alpha_every * self.config.refine_every
            do_densification = (
                self.step < self.config.stop_split_at
                and self.step % reset_interval > self.num_train_data + self.config.refine_every
            )
            num_split = 0
            num_dup = 0
            num_clustered = 0
            if do_densification:
                assert self.xys_grad_norm is not None and self.vis_counts is not None and self.max_2Dsize is not None

                def find_unique_clusters(distance_threshold):
                    """
                    Clusters nearby Gaussian points and merges each cluster into one Gaussian.

                    Args:
                        distance_threshold (float): Maximum distance between points to be considered part of the same cluster.

                    Returns:
                        Tuple containing:
                            keep (torch.Tensor): Boolean mask indicating which points to keep
                            cluster_means (torch.Tensor): Opacity × σ²-weighted mean position of each remaining cluster
                            cluster_scales (torch.Tensor): Merged scales for each remaining cluster,
                                σ = max(max(σ_i), ½ × max pairwise distance between merged means)
                            cluster_opacities (torch.Tensor): Merged opacities, set so each merged Gaussian has the
                                same total projected intensity (opacity × σ²) as its cluster members combined
                            densify_stats (tuple): Aggregated (xys_grad_norm, vis_counts,
                                max_2Dsize) for kept representatives
                    """
                    device = self.means.device
                    num_points = self.means.size(0)
                    # Too memory intensive for large number of Gaussians
                    # dist_matrix = torch.cdist(self.means, self.means).to(device)

                    # Get 20 nearest neighbors for each point using sklearn
                    k = 20
                    distances, indices = self.k_nearest_sklearn(self.means, k, exclude_self=False)
                    distances = torch.from_numpy(distances).to(self.means.device)
                    indices = torch.from_numpy(indices).to(self.means.device, dtype=torch.long)

                    keep = torch.ones(num_points, dtype=torch.bool, device=device)
                    cluster_means = torch.zeros_like(self.means)
                    cluster_scales = torch.zeros_like(self.scales)
                    cluster_opacities = torch.zeros_like(self.opacities)

                    cluster_xys_grad_norm = torch.zeros_like(self.xys_grad_norm)
                    cluster_vis_counts = torch.zeros_like(self.vis_counts)
                    cluster_max_2Dsize = torch.zeros_like(self.max_2Dsize)

                    for i in range(num_points):
                        # If the point has already been marked as redundant, skip it
                        if not keep[i]:
                            continue

                        # Find points within threshold distance of neighbor
                        # Average the means/scales/opacities of the neighbors
                        neighbors = torch.zeros(num_points, dtype=torch.bool, device=device)
                        neighbors[indices[i]] = (distances[i] < distance_threshold) & keep[indices[i]]

                        cluster_points = self.means[neighbors]
                        physical_scales = torch.exp(self.scales[neighbors])
                        sigma_i = physical_scales.amax(dim=-1)
                        max_sigma_i = sigma_i.max()
                        opacity_i = torch.clamp(
                            self.opacities[neighbors].squeeze(-1), min=0.0
                        )
                        # Approximate integrated projected contribution as
                        # opacity * sigma^2 and use it to place the merged Gaussian.
                        opacity_area_i = opacity_i * sigma_i.square()
                        total_opacity_area = opacity_area_i.sum()
                        weighted_mean = (
                            opacity_area_i[:, None] * cluster_points
                        ).sum(dim=0) / total_opacity_area.clamp_min(1e-12)
                        cluster_mean = torch.where(
                            total_opacity_area > 1e-12,
                            weighted_mean,
                            cluster_points.mean(dim=0),
                        )
                        cluster_means[i] = cluster_mean

                        if cluster_points.shape[0] > 1:
                            max_pairwise = torch.pdist(cluster_points).max()
                        else:
                            max_pairwise = torch.zeros((), device=device, dtype=physical_scales.dtype)
                        merged_sigma = max_sigma_i
                        cluster_scales[i] = torch.log(merged_sigma)

                        # Preserve opacity-weighted projected area:
                        # alpha_new * sigma_new^2 = sum(alpha_i * sigma_i^2).
                        merged_opacity = (
                            total_opacity_area
                            / merged_sigma.square().clamp_min(1e-12)
                        )
                        cluster_opacities[i] = merged_opacity

                        cluster_xys_grad_norm[i] = self.xys_grad_norm[neighbors].sum()
                        cluster_vis_counts[i] = self.vis_counts[neighbors].sum()
                        cluster_max_2Dsize[i] = self.max_2Dsize[neighbors].max()

                        # Only keep point i, mark its neighbors as redundant
                        keep[neighbors] = False
                        keep[i] = True

                    densify_stats = (cluster_xys_grad_norm[keep], cluster_vis_counts[keep], cluster_max_2Dsize[keep])

                    return keep, cluster_means[keep], cluster_scales[keep], cluster_opacities[keep], densify_stats

                if self.config.cluster_gaussians:
                    threshold = self._current_cluster_threshold()
                    num_points_before_cluster = self.num_points
                    keep, means, scales, opacities, densify_stats = find_unique_clusters(threshold)
                    num_clustered = num_points_before_cluster - int(keep.sum().item())
                    scale = scales[:,0:1]
                    print(f"Keeping {keep.sum().item()}/{num_points_before_cluster} gaussians (threshold={threshold:.4f})")
                    self.xys_grad_norm, self.vis_counts, self.max_2Dsize = densify_stats
                    for name, param in self.gauss_params.items():
                        self.gauss_params[name] = torch.nn.Parameter(param[keep])
                    self.gauss_params["means"] = torch.nn.Parameter(means)
                    self.gauss_params["opacities"] = torch.nn.Parameter(opacities)
                    if self.config.force_isotropic:
                        self.gauss_params["scale"] = torch.nn.Parameter(scale)
                    else:
                        self.gauss_params["scales"] = torch.nn.Parameter(scales)
                    self.remove_from_all_optim(optimizers, ~keep)

                # then we densify
                avg_grad_norm = (self.xys_grad_norm / self.vis_counts) * 0.5 * max(self.last_size[0], self.last_size[1])
                high_grads = (avg_grad_norm > self.config.densify_grad_thresh).squeeze()
                splits = (self.scales.exp().max(dim=-1).values > self.config.densify_size_thresh).squeeze()
                if self.step < self.config.stop_screen_size_at:
                    splits |= (self.max_2Dsize > self.config.split_screen_size).squeeze()
                if self.config.split_requires_high_grad:
                    splits &= high_grads
                nsamps = self.config.n_split_samples
                num_split = int(splits.sum().item())
                split_params = self.split_gaussians(splits, nsamps)

                if self.config.duplicate_gaussians:
                    dups = (self.scales.exp().max(dim=-1).values <= self.config.densify_size_thresh).squeeze()
                    dups &= high_grads
                    dups &= ~splits  # split parents are removed; don't duplicate them
                else:
                    dups = torch.zeros_like(splits)
                num_dup = int(dups.sum().item())
                dup_params = self.dup_gaussians(dups)
                for name, param in self.gauss_params.items():
                    self.gauss_params[name] = torch.nn.Parameter(
                        torch.cat([param.detach(), split_params[name], dup_params[name]], dim=0)
                    )
                # append zeros to the max_2Dsize tensor
                split_scale_key = "scale" if self.config.force_isotropic else "scales"
                self.max_2Dsize = torch.cat(
                    [
                        self.max_2Dsize,
                        torch.zeros_like(split_params[split_scale_key][:, 0]),
                        torch.zeros_like(dup_params[split_scale_key][:, 0]),
                    ],
                    dim=0,
                )

                split_idcs = torch.where(splits)[0]
                self.dup_in_all_optim(optimizers, split_idcs, nsamps)

                dup_idcs = torch.where(dups)[0]
                self.dup_in_all_optim(optimizers, dup_idcs, 1)

                # After a guassian is split into two new gaussians, the original one should also be pruned.
                splits_mask = torch.cat(
                    (
                        splits,
                        torch.zeros(
                            nsamps * splits.sum() + dups.sum(),
                            device=self.device,
                            dtype=torch.bool,
                        ),
                    )
                )

                deleted_mask = self.cull_gaussians(splits_mask)
            elif self.step >= self.config.stop_split_at and self.config.continue_cull_post_densification:
                deleted_mask = self.cull_gaussians()
            else:
                # if we donot allow culling post refinement, no more gaussians will be pruned.
                deleted_mask = None

            if deleted_mask is not None:
                self.remove_from_all_optim(optimizers, deleted_mask)

            num_random_added = 0
            if self.config.random_add_count > 0 and self.step < self.config.random_add_stop_at:
                num_random_added = self.add_random_gaussians(optimizers, self.config.random_add_count)

            num_support_culled = 0
            if self.config.support_cull:
                outside = self.outside_support_mask()
                num_support_culled = int(outside.sum().item())
                if num_support_culled:
                    for name, param in self.gauss_params.items():
                        self.gauss_params[name] = torch.nn.Parameter(param[~outside])
                    self.remove_from_all_optim(optimizers, outside)
                    CONSOLE.log(
                        f"Support culled {num_support_culled} gaussians ({self.num_points} remaining)"
                    )

            writer.put_scalar(name="Gaussians/Split Count", scalar=num_split, step=step)
            writer.put_scalar(name="Gaussians/Dup Count", scalar=num_dup, step=step)
            writer.put_scalar(name="Gaussians/Clustered Count", scalar=num_clustered, step=step)
            writer.put_scalar(name="Gaussians/Random Added Count", scalar=num_random_added, step=step)
            writer.put_scalar(name="Gaussians/Support Culled Count", scalar=num_support_culled, step=step)
            writer.put_scalar(name="Gaussians/Total Count", scalar=self.num_points, step=step)

            if self.step < self.config.stop_split_at and self.step % reset_interval == self.config.refine_every:
                # Reset value is set to be twice of the current scheduled cull threshold
                reset_value = self._current_cull_alpha_thresh() * 2.0
                self.opacities.data = torch.clamp(
                    self.opacities.data,
                    max=torch.tensor(reset_value, device=self.device).item(),
                )
                # reset the exp of optimizer
                optim = optimizers.optimizers["opacities"]
                param = optim.param_groups[0]["params"][0]
                param_state = optim.state[param]
                param_state["exp_avg"] = torch.zeros_like(param_state["exp_avg"])
                param_state["exp_avg_sq"] = torch.zeros_like(param_state["exp_avg_sq"])

            self.xys_grad_norm = None
            self.vis_counts = None
            self.max_2Dsize = None

    def add_random_gaussians(self, optimizers: Optimizers, count: int, max_rounds: int = 20) -> int:
        """Add up to ``count`` Gaussians at uniform random positions inside the particle.

        Positions are drawn in the bounding box of the current means and kept when the nearest
        existing Gaussian is between ``random_add_min_distance`` and ``random_add_max_distance``.
        Each new Gaussian copies the scale, rotation, and color of a random existing one and
        starts at ``opacity_init`` with zeroed optimizer state. Returns the number added.
        """
        from sklearn.neighbors import NearestNeighbors

        if self.num_points == 0:
            return 0
        means = self.means.detach()
        existing = means.cpu().numpy()
        lower, upper = existing.min(axis=0), existing.max(axis=0)
        tree = NearestNeighbors(n_neighbors=1).fit(existing)
        accepted = []
        n_accepted = 0
        for _ in range(max_rounds):
            candidates = lower + np.random.rand(4 * count, 3) * (upper - lower)
            distances = tree.kneighbors(candidates, return_distance=True)[0][:, 0]
            keep = (distances >= self.config.random_add_min_distance) & (
                distances <= self.config.random_add_max_distance
            )
            accepted.append(candidates[keep])
            n_accepted += int(keep.sum())
            if n_accepted >= count:
                break
        positions = np.concatenate(accepted, axis=0)[:count]
        if len(positions) == 0:
            return 0

        num_new = len(positions)
        source = torch.randint(0, self.num_points, (num_new,), device=self.device)
        new_params = {name: param[source].detach().clone() for name, param in self.gauss_params.items()}
        new_params["means"] = torch.as_tensor(positions, dtype=means.dtype, device=self.device)
        new_params["opacities"] = torch.full_like(new_params["opacities"], self.config.opacity_init)
        for name, param in self.gauss_params.items():
            self.gauss_params[name] = torch.nn.Parameter(torch.cat([param.detach(), new_params[name]], dim=0))
        self.dup_in_all_optim(optimizers, source, 1)
        CONSOLE.log(f"Randomly added {num_new} gaussians inside the particle ({self.num_points} total)")
        return num_new

    def build_support(self, datamanager) -> None:
        """Per-view particle support masks and the training cameras they belong to."""
        from scipy.ndimage import binary_dilation, binary_fill_holes, gaussian_filter

        masks = []
        for data in datamanager.cached_train:
            image = data["image"].float()
            image = image.mean(dim=-1) if image.dim() == 3 else image
            smoothed = gaussian_filter(image.cpu().numpy(), self.config.support_smoothing_px)
            mask = binary_fill_holes(smoothed > self.config.support_threshold_fraction * smoothed.max())
            if self.config.support_dilation_px > 0:
                mask = binary_dilation(mask, iterations=self.config.support_dilation_px)
            masks.append(torch.from_numpy(mask))
        cameras = datamanager.train_dataset.cameras
        # A plain dict, so the masks and cameras stay out of the model state dict.
        self._support = {
            "masks": torch.stack(masks).to(self.device),
            "cameras": cameras.to(self.device),
        }
        coverage = self._support["masks"].float().mean().item()
        CONSOLE.log(f"Support masks for {len(masks)} views (mean coverage {coverage:.3f})")

    def outside_support_mask(self) -> torch.Tensor:
        """Gaussians whose center projects outside the support of at least one training view."""
        support = getattr(self, "_support", None)
        if support is None:
            raise RuntimeError("support_cull is on but build_support was never called")
        masks, cameras = support["masks"], support["cameras"]
        means = self.means.detach()
        outside = torch.zeros(self.num_points, dtype=torch.bool, device=self.device)
        height, width = masks.shape[1:]
        for index in range(masks.shape[0]):
            camera = cameras[index : index + 1]
            if camera.metadata is None:
                camera.metadata = {}
            camera.metadata["cam_idx"] = index
            camera_to_world = self.camera_optimizer.apply_to_camera(camera).detach()
            viewmat = get_viewmat(camera_to_world)[0]
            K = camera.get_intrinsics_matrices()[0].to(self.device)
            camera_xyz = means @ viewmat[:3, :3].T + viewmat[:3, 3]
            u = torch.floor(K[0, 0] * camera_xyz[:, 0] + K[0, 2]).long()
            v = torch.floor(K[1, 1] * camera_xyz[:, 1] + K[1, 2]).long()
            in_frame = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            inside = torch.ones_like(in_frame)
            inside[in_frame] = masks[index][v[in_frame], u[in_frame]]
            outside |= ~inside
        return outside

    def _slice_densify_stats(self, deleted_mask: torch.Tensor):
        """Keep densification accumulators aligned when gaussians are removed mid-interval."""
        keep = ~deleted_mask
        if self.xys_grad_norm is not None:
            self.xys_grad_norm = self.xys_grad_norm[keep]
        if self.vis_counts is not None:
            self.vis_counts = self.vis_counts[keep]
        if self.max_2Dsize is not None:
            self.max_2Dsize = self.max_2Dsize[keep]

    def _current_cull_alpha_thresh(self) -> float:
        """Linear schedule for the opacity cull threshold from step 0 through the full ramp."""
        start = self.config.cull_alpha_thresh_start
        stop = self.config.cull_alpha_thresh
        if start is None:
            return stop
        if self.config.cull_alpha_schedule_steps > 0:
            duration = self.config.cull_alpha_schedule_steps
        else:
            duration = max(1, self.config.stop_split_at)
        progress = min(1.0, self.step / duration)
        return start + progress * (stop - start)

    def _current_cluster_threshold(self) -> float:
        """Linear schedule for the clustering distance threshold from step 0 through the full ramp."""
        start = self.config.cluster_threshold_start
        stop = self.config.cluster_threshold
        if start is None:
            return stop
        if self.config.cluster_threshold_schedule_steps > 0:
            duration = self.config.cluster_threshold_schedule_steps
        else:
            duration = max(1, self.config.stop_split_at)
        progress = min(1.0, self.step / duration)
        return start + progress * (stop - start)

    def continuous_opacity_cull_after(self, optimizers: Optimizers, step: int):
        """Cull low-opacity gaussians every step after warmup."""
        assert step == self.step
        if not self.config.continuous_opacity_cull:
            return
        if self.step <= self.config.warmup_length:
            return
        with torch.no_grad():
            deleted_mask = self.cull_gaussians(opacity_only=True)
            if deleted_mask is None:
                return
            self._slice_densify_stats(deleted_mask)
            self.remove_from_all_optim(optimizers, deleted_mask)

    def cull_gaussians(
        self,
        extra_cull_mask: Optional[torch.Tensor] = None,
        opacity_only: bool = False,
    ):
        """
        This function deletes gaussians with under a certain opacity threshold
        extra_cull_mask: a mask indicates extra gaussians to cull besides existing culling criterion
        opacity_only: if True, only apply the opacity threshold (for per-step culling)
        """
        n_bef = self.num_points
        alpha_thresh = self._current_cull_alpha_thresh()
        # cull transparent ones
        culls = (self.opacities < alpha_thresh).squeeze()
        below_alpha_count = torch.sum(culls).item()
        toobigs_count = 0
        if not opacity_only:
            if extra_cull_mask is not None:
                culls = culls | extra_cull_mask
            if self.step > self.config.refine_every * self.config.reset_alpha_every:
                # cull huge ones
                toobigs = (torch.exp(self.scales).max(dim=-1).values > self.config.cull_scale_thresh).squeeze()
                if self.step < self.config.stop_screen_size_at:
                    # cull big screen space
                    if self.max_2Dsize is not None:
                        toobigs = toobigs | (self.max_2Dsize > self.config.cull_screen_size).squeeze()
                culls = culls | toobigs
                toobigs_count = torch.sum(toobigs).item()
        if not culls.any():
            return None
        for name, param in self.gauss_params.items():
            self.gauss_params[name] = torch.nn.Parameter(param[~culls])

        CONSOLE.log(
            f"Culled {n_bef - self.num_points} gaussians "
            f"({below_alpha_count} below alpha thresh, {toobigs_count} too bigs, {self.num_points} remaining)"
        )

        return culls

    @staticmethod
    def _split_offset_directions(num_samples: int, device, dtype):
        """Local-frame offset unit directions: center, then ±x, ±y, ±z (repeated if num_samples > 7).

        For ``num_samples == 7``: one child at the parent center and two along each local axis.
        """
        dirs = torch.zeros(num_samples, 3, device=device, dtype=dtype)
        axis_signs = [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)]
        for k in range(1, num_samples):
            axis, sign = axis_signs[(k - 1) % 6]
            ring = (k - 1) // 6 + 1
            dirs[k, axis] = sign * ring
        return dirs

    def split_gaussians(self, split_mask, samps):
        """
        This function splits gaussians that are too large
        """
        n_splits = split_mask.sum().item()
        CONSOLE.log(f"Splitting {split_mask.sum().item()/self.num_points} gaussians: {n_splits}/{self.num_points}")
        parent_means = self.means[split_mask]
        parent_scales = torch.exp(self.scales[split_mask])
        if samps == 1:
            new_means = parent_means
        else:
            local_dirs = self._split_offset_directions(samps, self.device, parent_means.dtype)
            local_offsets = parent_scales.unsqueeze(1) * local_dirs.unsqueeze(0)
            quats = self.quats[split_mask] / self.quats[split_mask].norm(dim=-1, keepdim=True)
            rots = quat_to_rotmat(quats)
            rotated_offsets = torch.einsum("nij,nsj->nsi", rots, local_offsets)
            new_means = (parent_means.unsqueeze(1) + rotated_offsets).reshape(n_splits * samps, 3)
        # step 2, sample new colors
        new_features_dc = self.features_dc[split_mask].repeat_interleave(samps, dim=0)
        new_features_rest = self.features_rest[split_mask].repeat_interleave(samps, dim=0)
        # step 3, sample new opacities
        new_opacities = self.opacities[split_mask].repeat_interleave(samps, dim=0)
        # step 4, sample new scales (1/3 parent size so axis-aligned children tile the parent)
        size_fac = 3.0
        split_scales = self.scales[split_mask]
        new_scales = torch.log(torch.exp(split_scales) / size_fac).repeat_interleave(samps, dim=0)
        new_scale = new_scales[:, 0:1]
        if self.config.force_isotropic:
            self.gauss_params["scale"][split_mask] = torch.log(torch.exp(self.gauss_params["scale"][split_mask]) / size_fac)
        else:
            self.gauss_params["scales"][split_mask] = torch.log(torch.exp(self.gauss_params["scales"][split_mask]) / size_fac)
        # step 5, sample new quats
        new_quats = self.quats[split_mask].repeat_interleave(samps, dim=0)

        out = {
            "means": new_means,
            "features_dc": new_features_dc,
            "features_rest": new_features_rest,
            "opacities": new_opacities,
            "quats": new_quats,
        }
        if self.config.force_isotropic:
            out["scale"] = new_scale
        else:
            out["scales"] = new_scales
        for name, param in self.gauss_params.items():
            if name not in out:
                out[name] = param[split_mask].repeat_interleave(samps, dim=0)
        return out

    def dup_gaussians(self, dup_mask):
        """
        This function duplicates gaussians that are too small
        """
        n_dups = dup_mask.sum().item()
        CONSOLE.log(f"Duplicating {dup_mask.sum().item()/self.num_points} gaussians: {n_dups}/{self.num_points}")
        new_dups = {}
        for name, param in self.gauss_params.items():
            new_dups[name] = param[dup_mask]
        return new_dups

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> List[TrainingCallback]:
        cbs = []
        if self.config.support_cull:
            assert training_callback_attributes.pipeline is not None
            self.build_support(training_callback_attributes.pipeline.datamanager)
        cbs.append(TrainingCallback([TrainingCallbackLocation.BEFORE_TRAIN_ITERATION], self.step_cb))
        cbs.append(
            TrainingCallback(
                [TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                self._gate_camera_opt_schedule,
                args=[training_callback_attributes.optimizers],
            )
        )
        # The order of these matters
        cbs.append(
            TrainingCallback(
                [TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                self.after_train,
            )
        )
        cbs.append(
            TrainingCallback(
                [TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                self.refinement_after,
                update_every_num_iters=self.config.refine_every,
                args=[training_callback_attributes.optimizers],
            )
        )
        cbs.append(
            TrainingCallback(
                [TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                self.continuous_opacity_cull_after,
                update_every_num_iters=1,
                args=[training_callback_attributes.optimizers],
            )
        )
        return cbs

    def step_cb(self, step):
        self.step = step

    def _gate_camera_opt_schedule(self, optimizers: Optimizers, step: int) -> None:
        """Delay the camera_opt LR schedule until ``camera_optimizer_start_at``."""
        if optimizers is None or "camera_opt" not in optimizers.optimizers:
            return
        start_at = self.config.camera_optimizer_start_at
        optimizers.scheduler_start_at["camera_opt"] = start_at
        if step < start_at:
            # Also zero before the first scheduler_step_all (optimizer still has lr_init).
            for group in optimizers.optimizers["camera_opt"].param_groups:
                group["lr"] = 0.0
            return
        if start_at <= 0 or "camera_opt" not in optimizers.schedulers:
            return
        # Prime LR for this iteration from the delayed schedule so the first active
        # optimizer step is not a leftover zero from the hold period.
        scheduler = optimizers.schedulers["camera_opt"]
        if not hasattr(scheduler, "lr_lambdas"):
            return
        relative_step = step - start_at
        for i, group in enumerate(optimizers.optimizers["camera_opt"].param_groups):
            lr_lambda = scheduler.lr_lambdas[min(i, len(scheduler.lr_lambdas) - 1)]
            group["lr"] = scheduler.base_lrs[i] * lr_lambda(relative_step)

    def get_gaussian_param_groups(self) -> Dict[str, List[Parameter]]:
        # Here we explicitly use the means, scales as parameters so that the user can override this function and
        # specify more if they want to add more optimizable params to gaussians.
        scale_param = self.gauss_params["scale"] if self.config.force_isotropic else self.gauss_params["scales"]
        return {
            "means": [self.gauss_params["means"]],
            "scales": [scale_param],
            "quats": [self.gauss_params["quats"]],
            "opacities": [self.gauss_params["opacities"]],
        }

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        """Obtain the parameter groups for the optimizers

        Returns:
            Mapping of different parameter groups
        """
        gps = self.get_gaussian_param_groups()
        self.camera_optimizer.get_param_groups(param_groups=gps)
        return gps

    def _get_downscale_factor(self):
        if self.training:
            return 2 ** max(
                (self.config.num_downscales - self.step // self.config.resolution_schedule),
                0,
            )
        else:
            return 1

    def _downscale_if_required(self, image):
        d = self._get_downscale_factor()
        if d > 1:
            return resize_image(image, d)
        return image

    @staticmethod
    def get_empty_outputs(width: int, height: int, background: torch.Tensor) -> Dict[str, Union[torch.Tensor, List]]:
        rgb = background.repeat(height, width, 1)
        depth = background.new_ones(*rgb.shape[:2], 1) * 10
        accumulation = background.new_zeros(*rgb.shape[:2], 1)
        return {"rgb": rgb, "depth": depth, "accumulation": accumulation, "background": background}

    def _get_background_color(self):
        if self.config.background_color == "random":
            if self.training:
                background = torch.rand(3, device=self.device)
            else:
                background = self.background_color
        elif self.config.background_color == "white":
            background = torch.ones(3, device=self.device)
        elif self.config.background_color == "black":
            background = torch.zeros(3, device=self.device)
        else:
            raise ValueError(f"Unknown background color {self.config.background_color}")
        return background

    def get_outputs(self, camera: Cameras, near_plane=0.01, far_plane=1e10) -> Dict[str, Union[torch.Tensor, List]]:
        """Takes in a Ray Bundle and returns a dictionary of outputs.

        Args:
            ray_bundle: Input bundle of rays. This raybundle should have all the
            needed information to compute the outputs.

        Returns:
            Outputs of model. (ie. rendered colors)
        """
        if not isinstance(camera, Cameras):
            print("Called get_outputs with not a camera")
            return {}

        if self.training and self.step >= self.config.camera_optimizer_start_at:
            assert camera.shape[0] == 1, "Only one camera at a time"
            optimized_camera_to_world = self.camera_optimizer.apply_to_camera(camera)
        else:
            if self.training:
                assert camera.shape[0] == 1, "Only one camera at a time"
            optimized_camera_to_world = camera.camera_to_worlds

        # cropping
        if self.crop_box is not None and not self.training:
            crop_ids = self.crop_box.within(self.means).squeeze()
            if crop_ids.sum() == 0:
                return self.get_empty_outputs(
                    int(camera.width.item()), int(camera.height.item()), self.background_color
                )
        else:
            crop_ids = None

        if crop_ids is not None:
            opacities_crop = self.opacities[crop_ids]
            means_crop = self.means[crop_ids]
            features_dc_crop = self.features_dc[crop_ids]
            features_rest_crop = self.features_rest[crop_ids]
            scales_crop = self.scales[crop_ids]
            quats_crop = self.quats[crop_ids]
        else:
            opacities_crop = self.opacities
            means_crop = self.means
            features_dc_crop = self.features_dc
            features_rest_crop = self.features_rest
            scales_crop = self.scales
            quats_crop = self.quats

        colors_crop = torch.cat((features_dc_crop[:, None, :], features_rest_crop), dim=1)

        BLOCK_WIDTH = 16  # this controls the tile size of rasterization, 16 is a good default
        camera_scale_fac = self._get_downscale_factor()
        camera.rescale_output_resolution(1 / camera_scale_fac)
        viewmat = get_viewmat(optimized_camera_to_world)
        K = camera.get_intrinsics_matrices().cuda()
        W, H = int(camera.width.item()), int(camera.height.item())
        self.last_size = (H, W)
        camera.rescale_output_resolution(camera_scale_fac)  # type: ignore

        # apply the compensation of screen space blurring to gaussians
        if self.config.rasterize_mode not in ["antialiased", "classic"]:
            raise ValueError("Unknown rasterize_mode: %s", self.config.rasterize_mode)

        if self.config.output_depth_during_training or not self.training:
            render_mode = "RGB+ED"
        else:
            render_mode = "RGB"

        if self.config.sh_degree > 0:
            sh_degree_to_use = min(self.step // self.config.sh_degree_interval, self.config.sh_degree)
        else:
            colors_crop = torch.sigmoid(colors_crop)
            sh_degree_to_use = None

        render, alpha, info = rasterization(
            means=means_crop,
            quats=quats_crop / quats_crop.norm(dim=-1, keepdim=True),
            scales=torch.exp(scales_crop),
            opacities=torch.clamp(opacities_crop, 0).squeeze(-1),
            colors=colors_crop,
            viewmats=viewmat,  # [1, 4, 4]
            Ks=K,  # [1, 3, 3]
            width=W,
            height=H,
            tile_size=BLOCK_WIDTH,
            packed=False,
            near_plane=near_plane,
            far_plane=far_plane,
            render_mode=render_mode,
            sh_degree=sh_degree_to_use,
            sparse_grad=False,
            absgrad=True,
            rasterize_mode=self.config.rasterize_mode,
            ortho=True
            # set some threshold to disregrad small gaussians for faster rendering.
            # radius_clip=3.0,
        )
        if self.training and info["means2d"].requires_grad:
            info["means2d"].retain_grad()
        self.xys = info["means2d"]  # [1, N, 2]
        self.radii = info["radii"][0]  # [N]
        alpha = alpha[:, ...]

        background = self._get_background_color().cuda()
        rgb = render[:, ..., :3] + (1 - alpha) * background

        if render_mode == "RGB+ED":
            depth_im = render[:, ..., 3:4]
            depth_im = torch.where(alpha > 0, depth_im, depth_im.detach().max()).squeeze(0)
        else:
            depth_im = None

        if background.shape[0] == 3 and not self.training:
            background = background.expand(H, W, 3)

        return {
            "rgb": rgb.squeeze(0),  # type: ignore
            "depth": depth_im,  # type: ignore
            "accumulation": alpha.squeeze(0),  # type: ignore
            "background": background,  # type: ignore
            "means": info["means2d"],
        }  # type: ignore

    def get_gt_img(self, image: torch.Tensor):
        """Compute groundtruth image with iteration dependent downscale factor for evaluation purpose

        Args:
            image: tensor.Tensor in type uint8 or float32
        """
        if image.dtype == torch.uint8:
            image = image.float()
        gt_img = self._downscale_if_required(image)
        return gt_img.to(self.device)

    def composite_with_background(self, image, background) -> torch.Tensor:
        """Composite the ground truth image with a background color when it has an alpha channel.

        Args:
            image: the image to composite
            background: the background color
        """
        if image.shape[2] == 4:
            alpha = image[..., -1].unsqueeze(-1).repeat((1, 1, 3))
            return alpha * image[..., :3] + (1 - alpha) * background
        else:
            return image

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        """Compute and returns metrics.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
        """
        gt_rgb = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        metrics_dict = {}
        predicted_rgb = outputs["rgb"]
        metrics_dict["psnr"] = self.psnr(predicted_rgb, gt_rgb)

        metrics_dict["gaussian_count"] = self.num_points

        self.camera_optimizer.get_metrics_dict(metrics_dict)
        return metrics_dict

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        """Computes and returns the losses dict.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
            metrics_dict: dictionary of metrics, some of which we can use for loss
        """
        gt_img = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        pred_img = outputs["rgb"]

        # Set masked part of both ground-truth and rendered image to black.
        # This is a little bit sketchy for the SSIM loss.
        if "mask" in batch:
            # batch["mask"] : [H, W, 1]
            mask = self._downscale_if_required(batch["mask"])
            mask = mask.to(self.device)
            assert mask.shape[:2] == gt_img.shape[:2] == pred_img.shape[:2]
            gt_img = gt_img * mask
            pred_img = pred_img * mask

        Ll1 = torch.abs(gt_img - pred_img).mean()
        simloss = 1 - self.ssim(gt_img.permute(2, 0, 1)[None, ...], pred_img.permute(2, 0, 1)[None, ...])
        if self.config.use_scale_regularization and self.step % 10 == 0:
            scale_exp = torch.exp(self.scales)
            scale_reg = (
                torch.maximum(
                    scale_exp.amax(dim=-1) / scale_exp.amin(dim=-1),
                    torch.tensor(self.config.max_gauss_ratio),
                )
                - self.config.max_gauss_ratio
            )
            scale_reg = 0.1 * scale_reg.mean()
        else:
            scale_reg = torch.tensor(0.0).to(self.device)

        loss_dict = {
            "main_loss": (1 - self.config.ssim_lambda) * Ll1 + self.config.ssim_lambda * simloss,
            "scale_reg": scale_reg,
        }

        if self.training and self.step >= self.config.camera_optimizer_start_at:
            # Add loss from camera optimizer
            self.camera_optimizer.get_loss_dict(loss_dict)

        return loss_dict

    @torch.no_grad()
    def get_outputs_for_camera(self, camera: Cameras, obb_box: Optional[OrientedBox] = None, near_plane = 0.01, far_plane = 1e10) -> Dict[str, torch.Tensor]:
        """Takes in a camera, generates the raybundle, and computes the output of the model.
        Overridden for a camera-based gaussian model.

        Args:
            camera: generates raybundle
        """
        assert camera is not None, "must provide camera to gaussian model"
        self.set_crop(obb_box)
        outs = self.get_outputs(camera.to(self.device), near_plane = near_plane, far_plane = far_plane)
        return outs  # type: ignore

    def get_image_metrics_and_images(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        """Writes the test image outputs.

        Args:
            image_idx: Index of the image.
            step: Current step.
            batch: Batch of data.
            outputs: Outputs of the model.

        Returns:
            A dictionary of metrics.
        """
        gt_rgb = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        if(gt_rgb.shape[0] != outputs["rgb"].shape[0]):
            predicted_rgb = self._downscale_if_required(outputs["rgb"])
        else:
            predicted_rgb = outputs["rgb"]

        combined_rgb = torch.cat([gt_rgb, predicted_rgb], dim=1)

        # Switch images from [H, W, C] to [1, C, H, W] for metrics computations
        gt_rgb = torch.moveaxis(gt_rgb, -1, 0)[None, ...]
        predicted_rgb = torch.moveaxis(predicted_rgb, -1, 0)[None, ...]
        norm = torch.maximum(torch.max(gt_rgb), torch.max(predicted_rgb))
        psnr = self.psnr(gt_rgb/norm, predicted_rgb/norm)
        ssim = self.ssim(gt_rgb/norm, predicted_rgb/norm)
        lpips = self.lpips(gt_rgb/norm, predicted_rgb/norm)
        l2 = self.l2(gt_rgb/norm, predicted_rgb/norm)

        # all of these metrics will be logged as scalars
        metrics_dict = {"psnr": float(psnr.item()), "ssim": float(ssim)}  # type: ignore
        metrics_dict["lpips"] = float(lpips)
        metrics_dict["l2"] = float(l2)

        images_dict = {"img": combined_rgb}

        return metrics_dict, images_dict
