"""The promotion gate through the gateway, for backends whose weights serve as registered.

kraken and TrOCR models are servable the moment they are registered: the gateway
hands the engine the registration's ``local_path`` (the kraken engine resolves it
to the ``.mlmodel``, the TrOCR engine loads the directory with ``from_pretrained``,
serving-atr-inference#282). So both can run the real gate of
:mod:`atr_training.promote`: one held-out page through ``/ocr``, and only text that
came back flips ``enabled``. The VLM backend cannot: its adapters are served only
after ``scripts/merge_loras.py`` has baked them into a base model.

This was the kraken runner's own ``_promote`` until TrOCR needed the same one
(training-atr-models#37). It is a mixin, placed before
:class:`~atr_training.runner_base.BasePipeline` in a backend's bases, so its
``_promote`` replaces the base class's refusal.

For TrOCR the page is a whole page as for kraken, not a line crop: the gateway
segments it through kraken, crops the lines and reads them with the model under
test (``level: line``). That is the path every caller of a trained TrOCR model
takes, so it is the path the gate has to prove.
"""

from __future__ import annotations

import time
from pathlib import Path

from loguru import logger

from atr_training.contracts import TrainJob
from atr_training.promote import PromotionResult, held_out_page, http_recognizer, promote
from atr_training.registration import RegistrationError, set_enabled
from atr_training.weights_digest import WeightsUnreadable, digest_weights

__all__ = ["GatewayGate"]


class GatewayGate:
    """``_promote`` for a backend whose registered weights the gateway can serve."""

    #: How the gate waits between requests; a seam so the tests do not sleep.
    _gate_sleep = staticmethod(time.sleep)

    def _promote(self, job: TrainJob, model_path: Path) -> PromotionResult:
        """Serve one held-out page through the gateway; advertise only if it works."""
        if not self.settings.gateway_api_key:
            return PromotionResult(
                False, "no gateway_api_key configured, so the gate could not run; the "
                       "model stays registered but disabled (set ATR_TRAIN_GATEWAY_API_KEY)"
            )
        model_id = job.request.model_id
        # Checked again here, not only before registering: a gate on a curated
        # id is answered by the curated model and would pass on its weights.
        clash = self._curated_clash(model_id)
        if clash is not None:
            return PromotionResult(False, f"{clash}; the gate did not run")
        page = held_out_page(self.store.paths(job.id).data)
        # The registration was written moments ago, and the gateway has not
        # read it yet — see promote.py for why the gate asks more than once.
        verdict = promote(
            model_id, page,
            http_recognizer(self.settings.gateway_url, self.settings.gateway_api_key),
            wait_s=self.settings.gateway_registry_wait_s,
            retry_every_s=self.settings.gateway_registry_retry_s,
            sleep=self._gate_sleep,
        )
        if not verdict.promoted:
            return verdict
        # The gate just proved *these* bytes servable, and this is the last
        # moment they are in hand: the next rung overwrites them, and #200's
        # incident was two readings nobody could tell apart afterwards. So the
        # digest is measured here and written in the same rewrite as
        # ``enabled`` (#259). Unreadable weights write no digest, and the
        # promotion stands: a missing field means "not measured", and the gate
        # has already shown the gateway can serve the file.
        weights_digest = self._digest_weights(model_path)
        # The model served, but it is advertised only once its file says so. A
        # rewrite that fails is reported as "not promoted", never raised: the
        # gate never fails a run (runner_base._finish), and the record must not
        # claim a promotion the gateway cannot see.
        try:
            flipped = set_enabled(self.settings.registry_root, model_id, True,
                                  weights_digest=weights_digest)
        except RegistrationError as exc:
            return PromotionResult(
                False, f"the gate passed, but enabling the registration failed: {exc}",
                sample=verdict.sample)
        if not flipped:
            return PromotionResult(
                False, f"the gate passed, but {model_id} has no registration under "
                       f"{self.settings.registry_root} to enable any more",
                sample=verdict.sample)
        logger.info("{} promoted: {!r} (weights {})", model_id, verdict.sample,
                    weights_digest.short() if weights_digest else "not measured")
        return verdict

    def _digest_weights(self, model_path: Path):
        """The digest of what was just registered, or None with the reason logged.

        None is "not measured", and the registration then carries no field —
        never an empty digest, which would validate as a hash of nothing on
        neither side. ``host`` is this trainer's identity, not the hostname:
        the same bytes under the share must read the same from asteraix and
        from a UBELIX node.
        """
        try:
            return digest_weights(model_path, host=self.settings.host_id)
        except (WeightsUnreadable, OSError) as exc:
            logger.warning("{}: weights not digested, the registration carries none: {}",
                           model_path, exc)
            return None

