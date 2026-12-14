
import time, torch
from benchmark_metrics import CLIPIQAEvaluator

print('Starting CLIPIQAEvaluator init...')
t0 = time.time()
evaluator = CLIPIQAEvaluator(device='cpu')
print(f'Done in {time.time()-t0:.2f}s, backend: {evaluator.backend}')

