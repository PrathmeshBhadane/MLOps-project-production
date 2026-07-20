import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger

import importlib.util

MLFLOW_AVAILABLE = importlib.util.find_spec("mlflow") is not None


class ModelRegistryManager:
    """
    Production Model Registry & Lifecycle Governance Manager.
    Handles registering model versions, stage transitions (Staging -> Production -> Archived),
    manifest metadata persistence, and rollback capabilities.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.models_dir = Path(self.config.paths.models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.models_dir / "registry_manifest.json"
        self._init_manifest()

    def _init_manifest(self) -> None:
        """Initializes registry manifest JSON file if it does not exist."""
        if not self.manifest_path.exists():
            initial_manifest = {
                "model_name": self.config.serving.model_name,
                "current_production_version": None,
                "versions": [],
                "last_updated": datetime.utcnow().isoformat(),
            }
            self._save_manifest(initial_manifest)

    def _load_manifest(self) -> Dict[str, Any]:
        """Loads registry manifest JSON."""
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        """Persists registry manifest JSON."""
        manifest["last_updated"] = datetime.utcnow().isoformat()
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=4)

    def register_model_version(
        self,
        model_artifact_path: str,
        metrics: Dict[str, Any],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Registers a new model binary version into the registry in 'Staging' state.
        """
        try:
            manifest = self._load_manifest()
            new_version_num = len(manifest["versions"]) + 1
            version_str = f"v{new_version_num}"

            # Copy model artifact to versioned directory
            version_dir = self.models_dir / version_str
            version_dir.mkdir(parents=True, exist_ok=True)
            dest_artifact_path = version_dir / "model.joblib"
            shutil.copy(model_artifact_path, dest_artifact_path)

            version_meta = {
                "version": version_str,
                "stage": "Staging",
                "artifact_path": str(dest_artifact_path),
                "created_at": datetime.utcnow().isoformat(),
                "metrics": metrics,
                "params": params,
            }

            manifest["versions"].append(version_meta)
            self._save_manifest(manifest)

            logger.info(
                f"Registered model [{self.config.serving.model_name}] version [{version_str}] in stage [Staging]"
            )
            return version_meta

        except Exception as e:
            raise MLOpsException(f"Failed to register model version: {str(e)}")

    def promote_to_production(self, version_str: str) -> None:
        """
        Promotes specified model version to 'Production' and demotes previous production version to 'Archived'.
        """
        try:
            manifest = self._load_manifest()
            found = False

            for v in manifest["versions"]:
                if v["version"] == version_str:
                    v["stage"] = "Production"
                    found = True
                elif v["stage"] == "Production":
                    v["stage"] = "Archived"

            if not found:
                raise MLOpsException(f"Version [{version_str}] not found in registry manifest.")

            manifest["current_production_version"] = version_str
            self._save_manifest(manifest)

            # Copy promoted artifact to root production path
            prod_version = [v for v in manifest["versions"] if v["version"] == version_str][0]
            shutil.copy(prod_version["artifact_path"], self.models_dir / "model.joblib")

            logger.info(
                f"Successfully promoted model [{self.config.serving.model_name}] "
                f"version [{version_str}] to PRODUCTION!"
            )

        except Exception as e:
            raise MLOpsException(f"Failed to promote model version to Production: {str(e)}")
