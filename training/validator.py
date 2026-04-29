import torch


class Validator:

    def __init__(self, model, device):
        self.model = model
        self.device = device

    def validate(self, loader):

        self.model.eval()

        total = 0

        with torch.no_grad():
            for lr_seq, hr in loader:

                lr_seq = lr_seq.to(self.device)
                hr = hr.to(self.device)

                pred = self.model(lr_seq)

                loss = torch.nn.functional.l1_loss(pred, hr)

                total += loss.item()

        return total / len(loader)