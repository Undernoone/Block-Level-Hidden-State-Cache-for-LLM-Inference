from collections import OrderedDict

class Policy:
    def __init__(self):
        self.seen = OrderedDict()

    def decide(self, keys, hits, paged):
        # Only admit repeated prompts. Keep history bounded independently of GPU entries.
        admit = set()
        for i,k in enumerate(keys):
            if k is None:
                continue
            if k in self.seen:
                admit.add(i)
            self.seen[k] = None
            self.seen.move_to_end(k)
            if len(self.seen)>512:
                self.seen.popitem(last=False)
        # Include decode rows in the denominator. Conservative vLLM guard.
        n=len(keys)
        use = bool(hits) and (len(hits)==n if paged else 4*len(hits)>=3*n)
        if paged and n>8:
            use=False
        return use,admit.difference(hits)

