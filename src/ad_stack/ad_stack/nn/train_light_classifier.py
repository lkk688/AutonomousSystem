"""Train the small classifier for traffic lights (light_classifier: cnn) and write it as ONNX.

  python3 -m ad_stack.nn.train_light_classifier ~/bdd100k_val lights.onnx

Takes a few minutes, also without a GPU. Shows how to train your own: only `samples` knows the dataset.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn

from ..bdd_lights import image_of, load
from ..modules.traffic_lights import STATES, crop, square


def network():
    def block(a, b):
        return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(3, 24), *block(24, 48), *block(48, 96), nn.Flatten(), nn.Dropout(0.3),
                         nn.Linear(96 * 16, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 4))


def jitter(box, rng, amount=0.15):
    """Detectors do not hit the light exactly."""
    size = np.tile(box[2:] - box[:2], 2)
    return box + rng.uniform(-amount, amount, 4) * size


def samples(frames, copies, seed=0, min_height=6):
    """Crops [N, 3, 32, 32] and states [N]; the first copy of each light is exact."""
    def one(args):
        k, f = args
        rng, out = np.random.default_rng(seed + k), []
        use = [i for i, b in enumerate(f['boxes']) if b[3] - b[1] >= min_height]
        if not use:
            return out
        image = image_of(f)
        for i in use:
            for c in range(copies):
                b = jitter(f['boxes'][i], rng) if c else f['boxes'][i]
                out.append((square(crop(image, b), 32), STATES.index(f['states'][i])))
        return out
    with ThreadPoolExecutor(8) as ex:
        pairs = [p for part in ex.map(one, enumerate(frames)) for p in part]
    x = np.stack([p[0] for p in pairs]).transpose(0, 3, 1, 2)
    return torch.from_numpy(x), torch.tensor([p[1] for p in pairs])


def augment(x):
    """Brightness, contrast and mirroring; the colour itself has to stay."""
    n = len(x)
    gain = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    tint = torch.empty(n, 3, 1, 1, device=x.device).uniform_(0.9, 1.1)
    shift = torch.empty(n, 1, 1, 1, device=x.device).uniform_(-0.1, 0.1)
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    return (x * gain * tint + shift).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data')
    ap.add_argument('out')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    frames = load(args.data, 'train')
    cut = len(frames) * 9 // 10                            # the last ones tell when something goes wrong
    x, y = samples(frames[:cut], 3, args.seed)
    vx, vy = samples(frames[cut:], 1)
    print('crops for training:', dict(zip(STATES, torch.bincount(y, minlength=4).tolist())))
    x, y, vx, vy = (v.to(device) for v in (x, y, vx, vy))
    net = network().to(device)
    count = torch.bincount(y, minlength=4).float()
    loss_of = nn.CrossEntropyLoss(weight=(count.sum() / count).sqrt().to(device), label_smoothing=0.05)
    batch, steps = 256, len(x) // 256
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=steps * args.epochs)
    for epoch in range(args.epochs):
        net.train()
        order, total = torch.randperm(len(x), device=device), 0.0
        for i in range(steps):
            k = order[i * batch:(i + 1) * batch]
            loss = loss_of(net(augment(x[k].float() / 255)), y[k])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        net.eval()
        with torch.no_grad():
            guess = torch.cat([net(v.float() / 255).argmax(1) for v in vx.split(1024)])
        right = [float((guess[vy == c] == c).float().mean()) for c in range(4)]
        print(f'epoch {epoch + 1}: loss {total / steps:.3f}, found '
              + ', '.join(f'{s} {r:.0%}' for s, r in zip(STATES, right)), flush=True)
    model = nn.Sequential(net, nn.Softmax(1)).cpu().eval()
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), args.out, input_names=['crop'],
                      output_names=['probability'], opset_version=12, dynamo=False)
    print('written:', args.out)


if __name__ == '__main__':
    main()
