"""Compact tables for the lazy SubGNN encoder."""

import types

import numpy as np

CHANNELS = ('N_I', 'N_B', 'S_I', 'S_B', 'P_I', 'P_B')
SPLITS = {'all': ('train', 'val', 'test'), 'train_val': ('train', 'val'),
          'train': ('train',), 'val': ('val',), 'test': ('test',)}


def _stub_init_all_embeddings(self, split='all', trainable=False):
    import torch
    if trainable:
        raise RuntimeError('stub CC tables are only valid with trainable_cc=False')
    stub = torch.zeros((1, 1, int(self._hparams['node_embed_size'])), device=self._device)
    for name in SPLITS[split]:
        if name == 'train':
            for ch in CHANNELS:
                setattr(self, f'train_{ch}_cc_embed', stub)
        else:
            self._register_channel_buffers(name, stub)


def skip_unused_cc_tables(sg):
    if sg._hparams.get('trainable_cc'):
        return False
    sg.init_all_embeddings = types.MethodType(_stub_init_all_embeddings, sg)
    return True


class CSRList:
    """Список списков узлов (subgraph_list SubGNN) в двух numpy-массивах.

    __getitem__ возвращает тот же list[int], что и исходный список. Зачем: воркеры
    DataLoader (fork) при каждом чтении трогают счётчики ссылок Python-списков и
    копируют их страницы себе; у Харбина это ~0.8 ГБ на воркер. Массивы numpy
    при чтении не копируются.
    """

    def __init__(self, lists):
        import itertools
        n = len(lists)
        lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=n)
        self.ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(lens, out=self.ptr[1:])
        self.idx = np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=int(self.ptr[-1]))

    def __len__(self):
        return len(self.ptr) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        import operator
        i = operator.index(i)
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        return self.idx[self.ptr[i]:self.ptr[i + 1]].tolist()

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
