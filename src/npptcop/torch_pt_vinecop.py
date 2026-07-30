from __future__ import annotations

import torch
from pyvinecopulib.torch._controls import FitControlsTorchVinecop
from pyvinecopulib.torch.vinecop import TorchVinecop

from npptcop.torch_pt_bicop import TorchPTBicop


class TorchPTVinecop(TorchVinecop):
    @classmethod
    def from_data(
        cls,
        u,
        structure,
        controls: FitControlsTorchVinecop | None = None,
        *,
        pt_bicop_kwargs: dict | None = None,
    ) -> TorchPTVinecop:
        if controls is None:
            controls = FitControlsTorchVinecop()
        if pt_bicop_kwargs is None:
            pt_bicop_kwargs = {}

        eff_dtype = controls.dtype if controls.dtype is not None else torch.float64
        eff_device = controls.device

        u_t = torch.as_tensor(u, dtype=eff_dtype, device=eff_device)
        if u_t.ndim != 2:
            raise ValueError(f"u must be 2-D; got shape {tuple(u_t.shape)}")

        n, d = u_t.shape
        if int(structure.dim) != d:
            raise ValueError(
                f"structure.dim={structure.dim} does not match u.shape[1]={d}"
            )

        order = [int(s) for s in structure.order]

        hfunc1 = torch.zeros(n, d, dtype=eff_dtype, device=u_t.device)
        hfunc2 = torch.empty(n, d, dtype=eff_dtype, device=u_t.device)
        for j in range(d):
            hfunc2[:, j] = u_t[:, order[j] - 1]

        pair_copulas: list[list[TorchPTBicop]] = []
        s = structure
        trunc_lvl = int(structure.trunc_lvl)

        for tree in range(trunc_lvl):
            tree_pairs: list[TorchPTBicop] = []
            for edge in range(d - tree - 1):
                m = int(s.min_array(tree, edge))
                sarr = int(s.struct_array(tree, edge, natural_order=True))

                col0 = hfunc2[:, edge]
                col1 = hfunc2[:, m - 1] if m == sarr else hfunc1[:, m - 1]
                u_e = torch.stack([col0, col1], dim=-1)

                bc = TorchPTBicop.from_data(u_e, **pt_bicop_kwargs)
                tree_pairs.append(bc)

                if s.needed_hfunc1(tree, edge):
                    hfunc1[:, edge] = bc.hfunc1(u_e)
                if s.needed_hfunc2(tree, edge):
                    hfunc2[:, edge] = bc.hfunc2(u_e)

            pair_copulas.append(tree_pairs)

        return cls(pair_copulas=pair_copulas, structure=structure)