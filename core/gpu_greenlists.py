"""Route the official MorphMark green-list indices from CPU to GPU."""

import hashlib


def greenlist_digest(indices):
    """Fingerprint the complete ordered index tensor."""
    return hashlib.sha256(indices.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class CpuGreenlists:
    def __init__(self, official_cpu_utils):
        self.official_cpu_utils = official_cpu_utils
        self.prefix_length = official_cpu_utils.config.prefix_length
        self.audit = []

    def get_greenlist_ids(self, input_ids, is_detect=False):
        prefix = input_ids[-self.prefix_length:].detach().cpu()
        indices = self.official_cpu_utils.get_greenlist_ids(prefix, is_detect=is_detect)
        transferred = indices.to(input_ids.device)
        self.audit.append({
            "context_ids": prefix.tolist(),
            "greenlist_sha256": greenlist_digest(transferred),
        })
        return transferred
