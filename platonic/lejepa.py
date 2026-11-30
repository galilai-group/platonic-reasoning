"""stable-pretraining's ``LeJEPA``, also trainable on global views alone (``--views K 0``)."""

import torch
from stable_pretraining.methods.lejepa import LeJEPA as _LeJEPA
from stable_pretraining.methods.lejepa import LeJEPAOutput


class LeJEPA(_LeJEPA):
    """``stable_pretraining.methods.LeJEPA``; without local views, every view is pulled to the mean of all of them."""

    def forward(self, global_views=None, local_views=None, images=None):
        if not self.training or local_views:
            return super().forward(global_views, local_views, images)
        h = self.backbone(torch.cat(global_views))
        z = self.projector(h).view(len(global_views), len(global_views[0]), -1)
        loss, inv, sigreg = self._compute_loss(z, len(global_views), self.sigreg, self.lamb)
        return LeJEPAOutput(loss=loss, embedding=h.detach(), inv_loss=inv, sigreg_loss=sigreg)
