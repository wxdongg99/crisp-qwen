"""Offline ResNet-34 classifier, with a fixed-shape CUDA training step."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet34

from zju_cls_data import class_order, test_batches
from zju_common import digest, read, require
from zju_protocol import CLASSES, SIZE, classification_plan, learning_rate


def check_input(root, name):
    f = root / "inputs" / name
    data = read(root / "inputs/manifest.json")
    require(
        data["protocol_sha"] == digest(root / "protocol.json") and digest(f) == data["files"][name], f
    )
    return f


def normalized(images):
    require(
        images.dtype == np.uint8 and images.shape[1:] == (SIZE, SIZE, 3), "Unexpected image dimensions"
    )
    # Match ToTensor on RGB byte images. Keep NHWC until a batch has been gathered.
    return torch.from_numpy(images).cuda().float().div_(255.0)


def pretrained(root, path=None):
    f = path or (Path(torch.hub.get_dir()) / "checkpoints/resnet34-b627a593.pth")
    plan = read(root / "protocol.json")
    require(digest(f) == plan["weights_sha256"], "Unexpected ImageNet checkpoint")
    return torch.load(f, map_location="cpu", weights_only=True)


def init_model(weights, seed):
    torch.manual_seed(seed)
    net = resnet34(weights=None)
    net.load_state_dict(weights, strict=True)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net


def model_hash(net):
    h = hashlib.sha256()
    for k, x in net.state_dict().items():
        h.update(k.encode())
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def layout(net):
    return net.to(device="cuda", memory_format=torch.channels_last)


class Classifier:
    def __init__(self, x, plan, weights, seed, use_graph=True):
        self.x = x
        if "ids_per_pattern" not in plan:
            plan = classification_plan(plan, len(x))
        self.plan = plan
        self.seed = seed
        require(len(x) == plan["input_rows"], "Training size changed")
        self.y = torch.arange(len(plan["classes"]), device="cuda").repeat_interleave(
            plan["ids_per_pattern"]
        )
        net = init_model(weights, seed)
        self.initial = model_hash(net)
        self.net = layout(net).train()
        self.lr = torch.tensor(plan["lr"], device="cuda", dtype=torch.float32)
        self.opt = torch.optim.Adam(
            self.net.parameters(),
            lr=self.lr,
            weight_decay=plan["weight_decay"],
            fused=True,
            capturable=True,
        )
        order = class_order(plan["input_rows"], plan["repeat"], plan["batch_size"], plan["epochs"])
        self.schedule_sha = hashlib.sha256(order.numpy().tobytes()).hexdigest()
        self.order = order.cuda()
        self.graph = None
        self.gpu_ids = torch.empty(plan["batch_size"], device="cuda", dtype=torch.long)
        self.warmup = 4
        self.use_graph = use_graph

    def set_epoch(self, epoch):
        value = learning_rate(self.plan, epoch)
        self.lr.fill_(value)
        require(self.opt.param_groups[0]["lr"].data_ptr() == self.lr.data_ptr(), "Unlinked learning rate")
        return value

    def update(self):
        images = self.x.index_select(0, self.gpu_ids).permute(0, 3, 1, 2)
        labels = self.y.index_select(0, self.gpu_ids)
        self.opt.zero_grad(set_to_none=True)
        logits = self.net(images)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        self.opt.step()
        return torch.stack([loss.detach(), (logits.detach().argmax(1) == labels).float().mean()])

    def step(self, ids):
        self.gpu_ids.copy_(ids)
        if self.warmup or not self.use_graph:
            self.warmup = max(0, self.warmup - 1)
            return self.update()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.static = self.update()
        self.graph.replay()
        return self.static.clone()

    def check_steps(self, count):
        require(
            all(int(s["step"]) == count for s in self.opt.state.values())
            and len(self.opt.state) == len(list(self.net.parameters())),
            "Incorrect Adam step counts",
        )
        require(
            all(
                int(b.num_batches_tracked) == count
                for b in self.net.modules()
                if isinstance(b, nn.BatchNorm2d)
            ),
            "Incorrect BatchNorm step counts",
        )

    def restore(self, state):
        self.net.load_state_dict(state["net"], strict=True)
        self.opt.load_state_dict(state["opt"])
        self.lr = self.opt.param_groups[0]["lr"].to("cuda")
        self.opt.param_groups[0]["lr"] = self.lr
        self.check_steps(state["steps"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])


@torch.no_grad()
def predict(net, images, rows):
    net.eval()
    return (
        torch.cat([net(chunk.permute(0, 3, 1, 2)) for chunk in images.split(test_batches(rows))])
        .cpu()
        .numpy()
    )
