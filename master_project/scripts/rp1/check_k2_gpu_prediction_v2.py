"""Synthetic saved-model GPU inference consistency; no real dataset execution."""
from pathlib import Path
import json,sys
import numpy as np
from predict_k2_watermark_v2_gpu import predict
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k2_watermark_s1_20261115_v2_gpu/prediction_preflight'
MODEL=ROOT/'reports/rp1_k2_deepar_20261115_v4_gpu/preflight/observed/model'
t=np.arange(256)
train=np.asarray([30+i+5*np.sin(t/12)+.01*t for i in range(3)])[:,:-8]
predict(MODEL,train,['2012-01-01 00:00:01']*3,OUT/sys.argv[1],20261114)
if sys.argv[1]=='b':
 a=np.load(OUT/'a/samples.npy');b=np.load(OUT/'b/samples.npy')
 assert np.array_equal(a,b),'Fixed-GPU-seed synthetic inference mismatch'
 (OUT/'verification.json').write_text(json.dumps({'status':'PASS','real_data_predictions':0,'synthetic_inference_calls':2,'fixed_seed_paths_bitwise_equal':True,'device':'gpu(0)'},indent=2)+'\n')
 print('GPU_PREDICTION_PREFLIGHT_PASS')
