"""In-memory image replay buffer used by CDAR."""
import random
import torch
from collections import deque, Counter

class ImageReplayBuffer:
    """
    Each sample stores:
    (img_cpu, pseudo_cpu/label_old, domain_id, level, score, comp, img_id)
    """
    def __init__(self, max_size=2000, sampling_strategy='cdar'):
        self.max_size = max_size
        self.sampling_strategy = sampling_strategy
        self.buffer = deque(maxlen=max_size)

    def reset_from_samples(self, samples):
        """Replace the buffer and truncate samples to ``max_size``."""
        self.buffer = deque(samples[:self.max_size], maxlen=self.max_size)

    def _unpack(self, s):
        # Compatibility with the original three-field replay tuple.
        if len(s) == 3:
            img, pseudo, domain_id = s
            return img, pseudo, domain_id, -1, 0.0, None, None
        if len(s) < 7:
            raise ValueError(f"Replay sample must have 3 or at least 7 fields, got {len(s)}")
        img, pseudo, domain_id, level, score, comp, img_id = s[:7]
        return img, pseudo, domain_id, level, score, comp, img_id

    def sample(self, batch_size, stratified=True):
        """
        return:
            images: [B,C,H,W] on CPU
            pseudo/label_old: [B,1,H,W] on CPU
            domain_ids: [B] on CPU
            levels: [B] on CPU
        """
        if len(self.buffer) == 0:
            return None

        n = min(batch_size, len(self.buffer))

        if not stratified: 
            # Uniform random sampling.
            # if self.sampling_strategy == "random"
            picked = random.sample(list(self.buffer), n)
        else:
            # elif self.sampling_strategy == "level_stratified":
            # Stratify by the current proportions of complexity levels.
            level2items = {}
            for s in self.buffer:
                _, _, _, lv, _, _, _ = self._unpack(s)
                level2items.setdefault(lv, []).append(s)

            # Allocate the requested batch across complexity levels.
            levels = list(level2items.keys())
            counts = torch.tensor([len(level2items[lv]) for lv in levels], dtype=torch.float)
            probs = counts / counts.sum()

            # Floor the quotas, then distribute the remainder.
            n_each = torch.floor(probs * n).to(torch.int64).tolist()
            remain = n - sum(n_each)

            # Largest-remainder allocation.
            frac = (probs * n) - torch.floor(probs * n)
            order = torch.argsort(frac, descending=True).tolist()
            for idx in order:
                if remain <= 0:
                    break
                n_each[idx] += 1
                remain -= 1

            picked = []
            for lv, k in zip(levels, n_each):
                k = min(k, len(level2items[lv]))
                if k > 0:
                    picked.extend(random.sample(level2items[lv], k))

            # Fill any shortage from the remaining global pool.
            if len(picked) < n:
                picked_ids = {id(s) for s in picked}
                rest_pool = [s for s in self.buffer if id(s) not in picked_ids]
                need = n - len(picked)
                if len(rest_pool) > 0:
                    picked.extend(random.sample(rest_pool, min(need, len(rest_pool))))

        imgs = torch.stack([self._unpack(s)[0] for s in picked])
        pseu = torch.stack([self._unpack(s)[1] for s in picked])
        doms = torch.tensor([self._unpack(s)[2] for s in picked], dtype=torch.long)
        lvls = torch.tensor([self._unpack(s)[3] for s in picked], dtype=torch.long)
        return imgs, pseu, doms, lvls

    def __len__(self):
        return len(self.buffer)

    def get_statistics(self):
        domains = [self._unpack(s)[2] for s in self.buffer]
        return dict(Counter(domains))

    def get_level_statistics(self):
        levels = [self._unpack(s)[3] for s in self.buffer]
        return dict(Counter(levels))
