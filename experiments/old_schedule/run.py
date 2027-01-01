"""Reproduces the stall that Stage 1 started from: letters added on a clock, not on mastery. About 75 minutes on one core."""
import numpy as np
from hyperphantasia.detect import nets,mastery
cfg=nets.NetConfig(kind="plain"); p,l=nets.train(cfg,steps=8000,seed=0); print("FINAL",mastery.evaluate(p,cfg))
