import torch


def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    x = inputs.detach()
    y = targets.detach()
    ws = [w.detach().clone() for w in weights]
    bs = [b.detach().clone() for b in biases]

    batch_size = x.shape[0]
    num_layers = len(ws)

    if batch_size == 0:
        final_preds = torch.empty((0,), dtype=x.dtype, device=x.device)
        zero_loss = torch.zeros((), dtype=x.dtype, device=x.device)
        loss_history = [zero_loss.clone() for _ in range(steps)]
        return final_preds, zero_loss, ws, bs, loss_history

    loss_history: list[torch.Tensor] = []

    for _ in range(steps):
        activations = [x]
        h = x
        for w, b in zip(ws, bs):
            h = torch.tanh(h @ w.T + b)
            activations.append(h)

        preds = activations[-1].squeeze(-1)
        diff = preds - y
        loss = (diff * diff).sum()
        loss_history.append(loss)

        grad_h = (2.0 * diff).unsqueeze(-1)
        for layer_idx in range(num_layers - 1, -1, -1):
            h_out = activations[layer_idx + 1]
            h_in = activations[layer_idx]

            dz = grad_h * (1.0 - h_out * h_out)
            grad_w = dz.T @ h_in
            grad_b = dz.sum(dim=0)

            if layer_idx > 0:
                grad_h = dz @ ws[layer_idx]

            ws[layer_idx] = ws[layer_idx] - learning_rate * grad_w
            bs[layer_idx] = bs[layer_idx] - learning_rate * grad_b

    h = x
    for w, b in zip(ws, bs):
        h = torch.tanh(h @ w.T + b)

    final_preds = h.squeeze(-1)
    final_diff = final_preds - y
    final_loss = (final_diff * final_diff).sum()

    return final_preds, final_loss, ws, bs, loss_history