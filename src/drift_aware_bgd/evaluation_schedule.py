"""One authoritative evaluator checkpoint schedule for training and artifact audits."""
from __future__ import annotations

def first_stable_reference_steps(schedule, num_domains: int):
    refs=[]
    for domain in range(num_domains):
        first=next((i for i,item in enumerate(schedule.steps)
                    if item.phase=="hold" and item.from_domain==domain),None)
        if first is None:
            refs.append(None)
            continue
        end=first
        while (end+1<len(schedule.steps) and schedule.steps[end+1].phase=="hold"
               and schedule.steps[end+1].from_domain==domain):
            end+=1
        refs.append(end+1)
    return refs

def required_evaluation_steps(schedule, *, num_domains: int, interval: int):
    """Evaluations indexed by number of completed minibatch updates."""
    if interval<1:
        raise ValueError("Evaluation interval must be positive")
    horizon=len(schedule)
    refs=first_stable_reference_steps(schedule,num_domains)
    checkpoints={0,horizon,*(r for r in refs if r is not None)}
    checkpoints.update(range(interval,horizon+1,interval))
    for e in schedule.transitions():
        start,end=int(e["start"]),int(e["end"])
        checkpoints.update((start,end))
        for f in (0.1,0.25,0.5,0.75,0.9):
            checkpoints.add(round(start+(end-start)*f))
    return refs,{i for i in checkpoints if 0<=i<=horizon}
