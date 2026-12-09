"""Native numerical control with the same train-only seasonal representation."""
import common_evaluation_v6 as a
import evaluate_cpu_downstream_v6 as scoring
import numpy as np
OUT=a.ROOT/'results/rp1_gpu_completion_v7/dsovt_v7_1'
def run():
    x,weeks,dates,coords,w,idx,sels=a.task.load();g=np.load(OUT/'geometry.npz');T=a.task.TE;clim=np.load(a.task.OUT/'representation.npz')['climatology_C'];past=x[T-1]-clim[weeks[T-1]];pred=np.take_along_axis(past,g['nearest'][T-1][:,idx],axis=1)+clim[weeks[T]]
    r=scoring.metrics(np.zeros_like(pred),pred,x[T],w,sels,dict(point='Original',watermark_method='Original',task='moving_sensor_forecast',condition='300_sensors_lead_1',model='train_climate_plus_Voronoi_anomaly_persistence',fully_marked_history_weeks=361))
    a.csvwrite(OUT/'Original_anomaly_control.csv',r);a.dump(OUT/'anomaly_control_definition.json',dict(kind='Additional Original-only numerical control, no new neural fitting',definition='Previous observed anomaly copied to spherical nearest grid point + target-week train-only climatology',target_SST_access=False,CPU_native_not_neural_fallback=True,registered_after_neural_training=True,reason='Match seasonal information given to the adapted neural model for an informative Original quality comparison.'))
    print('Original anomaly persistence',r[0]['original_RMSE_C'],flush=True)
if __name__=='__main__':run()
