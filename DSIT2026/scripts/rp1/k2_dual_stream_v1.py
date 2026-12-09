"""Clean supervision with watermarked autoregressive inputs, GluonTS 0.8.0.

Network loss/loader structure adapted from Apache-2.0 GluonTS DeepAR.
Native distribution, recurrent architecture and prediction network are unchanged.
"""
from functools import partial
import numpy as np
from gluonts.model.deepar import DeepAREstimator
from gluonts.model.deepar._network import DeepARTrainingNetwork
from gluonts.mx.util import weighted_average, get_hybrid_forward_input_names
from gluonts.mx.batchify import batchify, as_in_context
from gluonts.dataset.loader import TrainDataLoader, ValidationDataLoader
from gluonts.transform import MapTransformation, SelectFields

CLEAN = 'clean_target'


def training_record(original, delivered, start, train_length):
    """Slice before conversion: held-out values never enter training records."""
    original, delivered = np.asarray(original), np.asarray(delivered)
    if original.ndim != 1 or delivered.ndim != 1:
        raise ValueError('Expected one-dimensional series')
    if not 0 < train_length <= min(len(original), len(delivered)):
        raise ValueError('Invalid training boundary')
    x = np.array(delivered[:train_length], dtype=np.float32, copy=True)
    y = np.array(original[:train_length], dtype=np.float32, copy=True)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Only finite complete training series supported')
    return {'target': x, CLEAN: y, 'start': start}


class CheckCleanTarget(MapTransformation):
    def map_transform(self, data, is_train):
        if CLEAN not in data:
            raise ValueError('Missing independent clean supervision')
        x = np.asarray(data['target'], dtype=np.float32)
        y = np.array(data[CLEAN], dtype=np.float32, copy=True)
        if x.ndim != 1 or x.shape != y.shape:
            raise ValueError('Input/label series must align exactly')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Missing/nonfinite dual-stream values are unsupported')
        data[CLEAN] = y
        return data


class DualStreamTrainingNetwork(DeepARTrainingNetwork):
    def hybrid_forward(self, F, feat_static_cat, feat_static_real,
                       past_time_feat, past_target, past_observed_values,
                       past_is_pad, future_time_feat, future_target,
                       future_observed_values, past_clean_target,
                       future_clean_target):
        # Both teacher-forcing segments use the delivered stream. Clean values
        # enter only the likelihood, never the scaler or recurrent inputs.
        distr, rnn_outputs = self.distribution(
            feat_static_cat=feat_static_cat, feat_static_real=feat_static_real,
            past_time_feat=past_time_feat, past_target=past_target,
            past_observed_values=past_observed_values, past_is_pad=past_is_pad,
            future_time_feat=future_time_feat, future_target=future_target,
            future_observed_values=future_observed_values,
            return_rnn_outputs=True)
        target = F.concat(past_clean_target.slice_axis(
            axis=1, begin=self.history_length-self.context_length, end=None),
            future_clean_target, dim=1)
        loss = distr.loss(target)
        observed = F.concat(past_observed_values.slice_axis(
            axis=1, begin=self.history_length-self.context_length,
            end=self.history_length), future_observed_values, dim=1)
        weights = observed if len(self.target_shape) == 0 else observed.min(axis=-1, keepdims=False)
        weighted = weighted_average(F=F, x=loss, weights=weights, axis=1,
                                    include_zeros_in_denominator=self.include_zeros_in_denominator)
        loss = F.where(condition=weights, x=loss, y=F.zeros_like(loss))
        if self.alpha:
            weighted = weighted + self.ar_loss(rnn_outputs)
        if self.beta:
            weighted = weighted + self.tar_loss(rnn_outputs)
        return weighted, loss


class DualStreamDeepAREstimator(DeepAREstimator):
    def create_transformation(self):
        return CheckCleanTarget() + super().create_transformation()

    def _create_instance_splitter(self, mode):
        splitter = super()._create_instance_splitter(mode)
        if mode != 'test':
            # A single sampler/splitter slices inputs AND labels, including padding.
            splitter.ts_fields = list(splitter.ts_fields) + [CLEAN]
        return splitter

    def create_training_network(self):
        names = ('num_layers num_cells cell_type history_length context_length '
                 'prediction_length distr_output dropoutcell_type dropout_rate '
                 'cardinality embedding_dimension lags_seq scaling dtype alpha beta '
                 'num_imputation_samples default_scale minimum_scale impute_missing_values').split()
        if self.impute_missing_values:
            raise ValueError('Missing value imputation is outside the dual-stream protocol')
        return DualStreamTrainingNetwork(**{k: getattr(self, k) for k in names})

    def create_training_data_loader(self, data, **kwargs):
        return TrainDataLoader(dataset=data,
            transform=self._create_instance_splitter('training') + SelectFields(
                get_hybrid_forward_input_names(DualStreamTrainingNetwork)),
            batch_size=self.batch_size,
            stack_fn=partial(batchify, ctx=self.trainer.ctx, dtype=self.dtype),
            decode_fn=partial(as_in_context, ctx=self.trainer.ctx), **kwargs)

    def create_validation_data_loader(self, data, **kwargs):
        return ValidationDataLoader(dataset=data,
            transform=self._create_instance_splitter('validation') + SelectFields(
                get_hybrid_forward_input_names(DualStreamTrainingNetwork)),
            batch_size=self.batch_size,
            stack_fn=partial(batchify, ctx=self.trainer.ctx, dtype=self.dtype))

    def create_predictor(self, transformation, trained_network):
        # Export the ORIGINAL prediction pipeline. It never requests clean labels.
        return super().create_predictor(
            DeepAREstimator.create_transformation(self), trained_network)
