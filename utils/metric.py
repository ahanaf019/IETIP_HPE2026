from torchmetrics import Metric

class NamedMetric:
    def __init__(self, metric: Metric, name: str):
        self.metric = metric
        self.name = name

    def compute(self):
        return self.metric.compute()
    
    def reset(self):
        return self.metric.reset()
    
    def update(self, outputs, targets):
        return self.metric.update(outputs, targets)
    
    def to(self, device: str):
        self.metric.to(device)