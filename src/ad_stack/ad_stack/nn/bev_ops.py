"""Faster replacements for two slow steps of BEVFusion, with the same results.

They use only standard PyTorch operations, so they run on every GPU without compiling anything.
"""
from concurrent.futures import ThreadPoolExecutor

import torch


def voxel_means(points, low, size, grid, max_points, max_voxels):
    """Mean of the first `max_points` points in each occupied voxel.

    points [N, C] with x, y, z first. Returns features [M, C], integer coordinates [M, 3] and the
    number of points used [M]. If more than `max_voxels` voxels are occupied, those that appear
    first in the point order are kept.
    """
    cell = torch.floor((points[:, :3] - points.new_tensor(low)) / points.new_tensor(size)).long()
    ok = ((cell >= 0) & (cell < cell.new_tensor(grid))).all(1)
    points, cell = points[ok], cell[ok]
    if not len(points):
        return points, cell.int(), cell[:, 0].int()
    key = (cell[:, 0] * grid[1] + cell[:, 1]) * grid[2] + cell[:, 2]
    key, order = torch.sort(key, stable=True)              # stable: keeps the point order
    first = torch.ones_like(key, dtype=torch.bool)
    first[1:] = key[1:] != key[:-1]
    start = first.nonzero()[:, 0]
    voxel = first.cumsum(0) - 1
    rank = torch.arange(len(key), device=key.device) - start[voxel]
    use = rank < max_points
    total = points.new_zeros(len(start), points.shape[1])
    total.index_add_(0, voxel[use], points[order[use]])
    count = torch.bincount(voxel, minlength=len(start)).clamp(max=max_points)
    mean, coords = total / count[:, None], cell[order[start]]
    if len(start) > max_voxels:
        keep = torch.topk(order[start], max_voxels, largest=False).indices
        mean, coords, count = mean[keep], coords[keep], count[keep]
    return mean, coords.int(), count.int()


def bev_pool(geometry, features, low, size, grid):
    """Sum image features that fall into the same bird's-eye-view cell.

    geometry [B, ..., 3] and features [B, ..., C]; returns [B, C * grid_z, grid_x, grid_y].
    Points outside go to one extra cell that is dropped, which avoids sorting and filtering.
    """
    B, C, (X, Y, Z) = len(features), features.shape[-1], (int(g) for g in grid)
    cell = ((geometry - low) / size).long().reshape(B, -1, 3)
    x, y, z = cell.unbind(2)
    ok = (x >= 0) & (x < X) & (y >= 0) & (y < Y) & (z >= 0) & (z < Z)
    batch = torch.arange(B, device=cell.device)[:, None]
    index = torch.where(ok, ((batch * Z + z) * X + x) * Y + y, B * Z * X * Y)
    out = features.new_zeros(B * Z * X * Y + 1, C)
    out.index_add_(0, index.view(-1), features.reshape(-1, C))
    return out[:-1].view(B, Z, X, Y, C).permute(0, 1, 4, 2, 3).reshape(B, Z * C, X, Y)


def corners_in_box(boxes, others):
    """For each pair of [N, 7] boxes (x, y, z, length, width, height, yaw): is a corner of the
    second one inside the first one, seen from above?"""
    c, s = boxes[:, 6].cos(), boxes[:, 6].sin()
    d = others[:, :2] - boxes[:, :2]
    x, y = d[:, 0] * c + d[:, 1] * s, d[:, 1] * c - d[:, 0] * s
    turn = others[:, 6] - boxes[:, 6]
    a = turn.new_tensor([0.5, 0.5, -0.5, -0.5]) * others[:, 3:4]
    b = turn.new_tensor([0.5, -0.5, -0.5, 0.5]) * others[:, 4:5]
    c, s = turn.cos()[:, None], turn.sin()[:, None]
    x, y = x[:, None] + a * c - b * s, y[:, None] + a * s + b * c
    return ((x.abs() <= boxes[:, 3:4] / 2) & (y.abs() <= boxes[:, 4:5] / 2)).any(1)


def scale_images(images, scale, final_size):
    """Scale and crop like BEVFusion's test pipeline, which uses Pillow's bicubic filter.

    images [N, 3, H, W] uint8. Returns float images 0..255 and the 4 x 4 pixel transform.
    """
    H, W = images.shape[-2:]
    h, w = int(H * scale), int(W * scale)
    top, left = h - final_size[0], int(max(0, w - final_size[1]) / 2)
    x = torch.nn.functional.interpolate(images.float(), (h, w), mode='bicubic', antialias=True,
                                        align_corners=False)
    x = x[..., top:top + final_size[0], left:left + final_size[1]].round().clamp(0, 255)
    T = torch.eye(4)
    T[0, 0] = T[1, 1] = scale
    T[0, 3], T[1, 3] = -left, -top
    return x, T.numpy()


def decode_jpegs(data, sizes, device):
    """JPEG files, one after the other in `data` -> [N, 3, H, W] uint8 RGB on the device."""
    from torchvision.io import ImageReadMode, decode_jpeg
    parts = torch.split(torch.from_numpy(data), [int(s) for s in sizes])
    try:
        return torch.stack(decode_jpeg(list(parts), mode=ImageReadMode.RGB, device=device))
    except RuntimeError as e:
        if 'nvJPEG' not in str(e):
            raise
    # The torchvision packages for ARM (Jetson Thor) cannot decode on the GPU.
    with ThreadPoolExecutor(len(parts)) as pool:
        images = list(pool.map(lambda x: decode_jpeg(x, mode=ImageReadMode.RGB), parts))
    return torch.stack(images).to(device)


def load_images(frame, device):
    """The six images of a frame, in whatever form it has them -> [6, 3, H, W] uint8 on the GPU."""
    if 'gpu_images' in frame:
        return torch.stack(frame['gpu_images'])
    if 'images' in frame:
        return torch.from_numpy(frame['images'].copy()).to(device).permute(0, 3, 1, 2)
    return decode_jpegs(frame['jpeg'], frame['jpeg_sizes'], device)
