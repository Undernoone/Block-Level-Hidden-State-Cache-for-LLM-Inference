"""Opt-in, process-local source overlays for two pinned releases."""
import importlib.abc
import importlib.machinery as im
import os
import sys

V = 'vllm.v1.worker.gpu_model_runner'
S = 'sglang.srt.models.qwen3'
F = 'sglang.srt.model_executor.forward_batch_info'
class Overlay(im.SourceFileLoader):
    def get_code(self, name):
        src = self.get_source(name)
        if name == V:
            old = '            model_output = self._model_forward('
            new = '''            from tailcache import vforward
            model_output = vforward(self, req_ids, tokens, slot_mappings_by_group,'''
        elif name == F:
            old = '        # Init lora information'
            new = '''        if ret.forward_mode.is_extend() and batch.reqs:
            ret.tail_prompts = [r.origin_input_ids for r in batch.reqs]
''' + old
        else:
            old = '        hidden_states = self.model(\n            input_ids,\n            positions,\n            forward_batch,'
            new = '''        from tailcache import sforward
        hidden_states = sforward(self, get_embedding,
            input_ids,
            positions,
            forward_batch,'''
        if src.count(old) != 1:
            raise ImportError('Unexpected source for '+name)
        return compile(src.replace(old,new), self.path, 'exec')

class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in (V,S,F):
            spec=im.PathFinder.find_spec(fullname,path)
            spec.loader=Overlay(fullname,spec.origin)
            return spec
if os.getenv('TAIL_EXPERIMENT')=='single-tenant-qwen3':
    sys.meta_path.insert(0,Finder())
