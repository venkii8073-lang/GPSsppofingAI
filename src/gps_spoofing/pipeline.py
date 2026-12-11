"""End-to-end GPS spoofing detection and response pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from gps_spoofing.config import AppConfig
from gps_spoofing.data_input import LoadedAISDataset
from gps_spoofing.detector import GRUDetector, ModelInfo
from gps_spoofing.notifier import AppsScriptNotifier
from gps_spoofing.preprocessing import (
    ScalerWrapper,
    SequenceBatch,
    build_vessel_sequences,
    engineer_features,
)
from gps_spoofing.response import AlertRecord, ResponseModule
from gps_spoofing.validation import ValidationReport, validate_ais_dataframe


@dataclass
class PipelineResult:
    """Complete output of running AIS observations through detection and response."""

    data_source: str
    source_name: str
    is_synthetic: bool
    validation_report: ValidationReport
    sequence_batch: SequenceBatch
    predictions_df: pd.DataFrame
    alert_records: List[AlertRecord]
    model_info: Optional[ModelInfo]
    inference_mode: str
    warnings: List[str] = field(default_factory=list)


class DetectionPipeline:
    """Orchestrates validation, preprocessing, GRU inference, and alert response."""

    def __init__(
        self,
        *,
        config: AppConfig,
        detector: Optional[GRUDetector] = None,
        scaler: Optional[ScalerWrapper] = None,
        response_module: Optional[ResponseModule] = None,
    ) -> None:
        self.config = config
        self.detector = detector or GRUDetector(
            model_path=config.model_path,
            project_root=config.project_root,
            expected_seq_length=config.sequence_length,
            expected_num_features=config.num_features,
        )
        self.scaler = scaler or self._try_load_scaler(config)
        if response_module is not None:
            self.response_module = response_module
        else:
            notifier = AppsScriptNotifier(
                webhook_url=config.apps_script_webhook_url,
                timeout_seconds=config.request_timeout_seconds,
                max_retries=config.request_max_retries,
            )
            self.response_module = ResponseModule(
                log_file=config.alerts_csv_path,
                notifier=notifier,
                threshold=config.spoofing_threshold,
                confirmation_required=config.confirmation_required,
                cooldown_seconds=config.alert_cooldown_seconds,
            )

    @staticmethod
    def _try_load_scaler(config: AppConfig) -> Optional[ScalerWrapper]:
        if config.scaler_path.is_file():
            return ScalerWrapper.load(config.scaler_path)
        return None

    def run(
        self,
        dataset: LoadedAISDataset,
        *,
        recompute_kinematics: bool = False,
        pad_short_vessels: bool = False,
        mock_predictor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> PipelineResult:
        """Execute full detection pipeline on an AIS dataset."""
        cleaned_df, val_report = validate_ais_dataframe(dataset.dataframe)
        engineered_df = engineer_features(
            cleaned_df, recompute_kinematics=recompute_kinematics
        )

        batch = build_vessel_sequences(
            engineered_df,
            scaler=self.scaler,
            seq_length=self.config.sequence_length,
            pad_short_vessels=pad_short_vessels,
        )

        warnings = list(val_report.warnings) + list(batch.warnings)
        if batch.sequences.shape[0] == 0:
            raise ValueError(
                f"No vessel has at least {self.config.sequence_length} valid observations "
                "to form a GRU sequence. Enable padding or provide longer vessel tracks."
            )

        if mock_predictor is not None:
            probs = np.asarray(mock_predictor(batch.sequences), dtype=np.float64)
            inference_mode = "SIMULATED_MOCK_INFERENCE"
            model_info = None
            warnings.append(
                "Simulated mock inference was used — probabilities do NOT come from the trained GRU model."
            )
        else:
            model_info = self.detector.load()
            probs = self.detector.predict_probabilities(batch.sequences)
            inference_mode = "GRU_TENSORFLOW_INFERENCE"

        records: List[AlertRecord] = []
        result_rows = []
        for meta, prob in zip(batch.metadata, probs):
            alert = self.response_module.handle_prediction(
                meta.vessel_id,
                meta.lat,
                meta.lon,
                float(prob),
                data_source=dataset.data_source,
            )
            records.append(alert)
            result_rows.append(
                {
                    "Vessel_ID": meta.vessel_id,
                    "Observation_Timestamp": meta.timestamp,
                    "Latitude": meta.lat,
                    "Longitude": meta.lon,
                    "SOG": meta.sog,
                    "COG": meta.cog,
                    "Heading": meta.heading,
                    "Spoofing_Prob": float(prob),
                    "Action": alert.action,
                    "Note": alert.note,
                    "Email_Sent": alert.email_sent,
                    "Data_Source": dataset.data_source,
                    "Ground_Truth_Label": meta.label or "Unknown",
                }
            )

        return PipelineResult(
            data_source=dataset.data_source,
            source_name=dataset.source_name,
            is_synthetic=dataset.is_synthetic,
            validation_report=val_report,
            sequence_batch=batch,
            predictions_df=pd.DataFrame(result_rows),
            alert_records=records,
            model_info=model_info,
            inference_mode=inference_mode,
            warnings=warnings,
        )
