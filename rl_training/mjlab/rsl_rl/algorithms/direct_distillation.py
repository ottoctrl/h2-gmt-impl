"""Deterministic multi-expert DAgger action regression."""

from __future__ import annotations

import torch

from rsl_rl.algorithms.flow_distillation import FlowDistillation


class DirectDistillation(FlowDistillation):
    """Use the same DAgger collection and safe labels with endpoint MSE."""

    def update(self) -> dict[str, float]:
        observations = self.storage.observations.flatten(0, 1)
        targets = self.storage.privileged_actions.flatten(0, 1)
        batch_size = observations.shape[0]
        mini_batch_size = batch_size // self.num_mini_batches
        if mini_batch_size == 0:
            raise ValueError("Direct mini-batch count exceeds rollout batch size")

        total_loss = 0.0
        total_leg_loss = 0.0
        total_nonleg_loss = 0.0
        total_grad_norm = 0.0
        updates = 0
        for _ in range(self.num_learning_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for batch_index in range(self.num_mini_batches):
                start = batch_index * mini_batch_size
                stop = (
                    batch_size
                    if batch_index + 1 == self.num_mini_batches
                    else start + mini_batch_size
                )
                selected = indices[start:stop]
                predicted = self.policy.act_inference(observations[selected])
                error = predicted - targets[selected]
                leg_loss = torch.mean(
                    error[:, : self.anchored_leg_action_count] ** 2
                )
                nonleg_loss = torch.mean(
                    error[:, self.anchored_leg_action_count :] ** 2
                )
                loss = torch.mean(error**2)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.policy.actor.parameters(), self.max_grad_norm
                )
                self.optimizer.step()
                total_loss += float(loss.detach())
                total_leg_loss += float(leg_loss.detach())
                total_nonleg_loss += float(nonleg_loss.detach())
                total_grad_norm += float(grad_norm)
                updates += 1

        self.storage.clear()
        return {
            "direct_action_mse": total_loss / updates,
            "direct_leg_mse": total_leg_loss / updates,
            "direct_nonleg_mse": total_nonleg_loss / updates,
            "direct_grad_norm": total_grad_norm / updates,
        }
