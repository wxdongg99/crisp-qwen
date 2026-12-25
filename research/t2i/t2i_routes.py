"""Resolve one verified mask adapter per product, including legacy shared and independent exports."""

from crisp_qwen.core.io import read, require
from crisp_qwen.core.hashing import digest
from crisp_qwen.data.spec import component
from research.t2i.t2i_ema import WEIGHTS
from research.t2i.t2i_policy import DEFAULT, DECAY, MULTIPLIERS, RAW, shared_steps, product_counts


class MaskAdapters:
    def __init__(self, args, manifest, groups):
        self.weights = {}
        self.policy = None
        self.routes = {}
        self.loaded = {}
        self.shared = False
        if getattr(args, "base", False):
            return
        explicit = args.lora or args.lora_root
        self.root = explicit or manifest.parent.parent / "lora"
        index = self.root / "routes.json"
        if not index.is_file():
            require(
                args.lora and not (self.root / "training.json").exists(),
                f"No completed mask adapter at {self.root}. Pass --lora DIR or --base.",
            )
            # Legacy bare exports are available only by explicit path.
            self.shared = True
            self.weights = {"shared": digest(self.root / WEIGHTS)}
        else:
            rec = read(index)
            require(rec["manifest"] == digest(manifest), "Adapter prompt manifest mismatch")
            self.policy = rec.get("policy")
            if not explicit:
                require(
                    self.policy and self.policy["strategy"] == DEFAULT,
                    "Automatic loading requires the default EMA 50N export. Select alternatives explicitly.",
                )
            if self.policy:
                self._check_policy(rec["weights"], manifest, automatic=not explicit)
                self.shared = self.policy["scope"] == "shared"
            else:
                self.shared = set(rec["weights"]) == {"shared"}
            for key in groups:
                route = self.route(key)
                if route not in self.weights:
                    require(
                        route in rec["weights"]
                        and digest(self.folder(route) / WEIGHTS) == rec["weights"][route],
                        f"Wrong mask adapter for {key}",
                    )
                    self.weights[route] = rec["weights"][route]
        self.routes = {key: self.route(key) for key in groups}

    def _check_policy(self, weights, manifest, *, automatic):
        p = self.policy
        method = p["strategy"]
        require(
            method in (*MULTIPLIERS, RAW) and p["decay"] == (DECAY if method in MULTIPLIERS else None),
            "Invalid T2I strategy or decay",
        )
        counts = p["counts"]
        panel = read(manifest)
        if "rows" in panel:
            require(counts == product_counts(panel), "Adapter uses a different support set")
        require(
            counts and p["scope"] == ("shared" if len(counts) == 1 else "product"),
            "Invalid sharing scope",
        )
        limits = {
            ("shared" if len(counts) == 1 else k): shared_steps(method, n) for k, n in counts.items()
        }
        require(
            weights.keys() == limits.keys() == p["steps"].keys()
            and all(0 < p["steps"][k] <= n for k, n in limits.items()),
            "Invalid mask route steps",
        )
        if automatic:
            require(p["steps"] == limits, "Select intermediate EMA snapshots with --lora DIR")

    def route(self, label):
        category, defect = map(component, label.split("/"))
        if self.shared:
            if self.policy:
                require(category in self.policy["counts"], "Wrong product")
            return "shared"
        if self.policy:
            return category
        return f"{category}/{defect}"

    def folder(self, route):
        return self.root if self.shared else self.root / route

    def activate(self, pipe, group):
        if not self.routes:
            return
        route = self.routes[group]
        if route not in self.loaded:
            name = f"mask_{len(self.loaded)}"
            require(
                digest(self.folder(route) / WEIGHTS) == self.weights[route],
                "Adapter changed before loading",
            )
            pipe.load_lora_weights(
                str(self.folder(route)), weight_name=WEIGHTS, adapter_name=name, local_files_only=True
            )
            self.loaded[route] = name
        name = self.loaded[route]
        pipe.set_adapters(name)
        require(pipe.get_active_adapters() == [name], "Wrong active mask adapter")

    @property
    def weight(self):
        return self.weights["shared"] if self.shared else self.weights or None
