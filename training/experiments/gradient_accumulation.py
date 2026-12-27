"""Sample-mean accumulation including a short final group; checkpoints only on boundaries."""
from dataclasses import dataclass
@dataclass(frozen=True)
class AccumulationSchedule:
    samples: int
    steps: int
    def __post_init__(self):
        if self.samples < 1 or self.steps < 1:
            raise ValueError("samples and grad accumulation steps must be positive")
    @property
    def optimizer_steps(self):
        return (self.samples+self.steps-1)//self.steps
    def group(self,i):
        if i < 0 or i >= self.samples:raise IndexError(i)
        start=i//self.steps*self.steps
        return start,min(start+self.steps,self.samples)
    def scale(self,i):
        start,end=self.group(i)
        return 1/(end-start)
    def begins(self,i):return self.group(i)[0]==i
    def ends(self,i):return self.group(i)[1]==i+1
    def checkpoint_boundary(self,consumed):
        return 0<=consumed<=self.samples and (consumed==self.samples or consumed%self.steps==0)
    def completed_updates(self,consumed):
        if not self.checkpoint_boundary(consumed):raise ValueError("unsafe mid-group checkpoint")
        return (consumed+self.steps-1)//self.steps
