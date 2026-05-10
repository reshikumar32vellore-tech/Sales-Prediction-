"""
ML Data Cleaning Pipeline
=========================
Reusable Python utilities for cleaning, transforming, and validating
tabular datasets before machine learning analysis.

Author: Data Engineering Toolkit
Dependencies: pandas, numpy, scikit-learn
"""

import pandas as pd
import numpy as np
import warnings
import json
import logging
from typing import Optional, Union, List, Dict, Tuple, Any
from dataclasses import dataclass, field, asdict
from enum import Enum

# Optional sklearn imports
try:
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
    from sklearn.impute import SimpleImputer, KNNImputer
    from sklearn.ensemble import IsolationForest
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    warnings.warn("scikit-learn not installed. Some features will be unavailable.")

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# ENUMS & CONFIG
# ─────────────────────────────────────────────

class ImputationStrategy(Enum):
    MEAN       = "mean"
    MEDIAN     = "median"
    MODE       = "most_frequent"
    CONSTANT   = "constant"
    KNN        = "knn"
    DROP       = "drop"

class ScalingMethod(Enum):
    STANDARD  = "standard"
    MINMAX    = "minmax"
    ROBUST    = "robust"
    NONE      = "none"

class OutlierMethod(Enum):
    IQR              = "iqr"
    ZSCORE           = "zscore"
    ISOLATION_FOREST = "isolation_forest"
    NONE             = "none"


@dataclass
class PipelineConfig:
    """Central configuration for the data cleaning pipeline."""
    # Missing values
    num_imputation:    ImputationStrategy = ImputationStrategy.MEDIAN
    cat_imputation:    ImputationStrategy = ImputationStrategy.MODE
    fill_value:        Any                = 0
    knn_neighbors:     int                = 5
    drop_threshold:    float              = 0.5   # drop column if >50 % missing

    # Outliers
    outlier_method:    OutlierMethod      = OutlierMethod.IQR
    iqr_factor:        float              = 1.5
    zscore_threshold:  float              = 3.0
    contamination:     float              = 0.05  # for IsolationForest
    outlier_action:    str                = "cap"  # "cap" | "remove" | "flag"

    # Scaling
    scaling_method:    ScalingMethod      = ScalingMethod.STANDARD

    # Encoding
    max_cardinality:   int                = 20    # one-hot up to this; label-encode above

    # Duplicates
    remove_duplicates: bool               = True

    # Feature engineering
    create_datetime_features: bool        = True
    create_interaction_features: bool     = False


@dataclass
class CleaningReport:
    """Structured report produced after each pipeline run."""
    original_shape:     Tuple[int, int]          = (0, 0)
    final_shape:        Tuple[int, int]           = (0, 0)
    columns_dropped:    List[str]                 = field(default_factory=list)
    duplicates_removed: int                       = 0
    missing_handled:    Dict[str, int]            = field(default_factory=dict)
    outliers_detected:  Dict[str, int]            = field(default_factory=dict)
    encodings_applied:  Dict[str, str]            = field(default_factory=dict)
    scaling_applied:    List[str]                 = field(default_factory=list)
    warnings:           List[str]                 = field(default_factory=list)
    steps_executed:     List[str]                 = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "   ML DATA CLEANING PIPELINE  —  REPORT",
            "=" * 60,
            f"  Original shape : {self.original_shape}",
            f"  Final shape    : {self.final_shape}",
            f"  Rows removed   : {self.original_shape[0] - self.final_shape[0]}",
            f"  Cols dropped   : {len(self.columns_dropped)} {self.columns_dropped}",
            f"  Duplicates rm  : {self.duplicates_removed}",
            f"  Missing fixed  : {sum(self.missing_handled.values())} cells",
            f"  Outliers found : {sum(self.outliers_detected.values())} cells",
            f"  Columns scaled : {len(self.scaling_applied)}",
            f"  Encodings      : {self.encodings_applied}",
            "",
            "  Steps executed:",
            *[f"    ✓ {s}" for s in self.steps_executed],
        ]
        if self.warnings:
            lines += ["", "  ⚠  Warnings:"] + [f"    - {w}" for w in self.warnings]
        lines.append("=" * 60)
        return "\n".join(lines)


# ─────────────────────────────────────────────
# VALIDATOR
# ─────────────────────────────────────────────

class DataValidator:
    """Validates dataset quality and schema."""

    @staticmethod
    def validate_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
        """Run a full quality audit on a DataFrame."""
        if df.empty:
            return {"valid": False, "error": "DataFrame is empty."}

        numeric_cols  = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols      = df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()

        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)

        report = {
            "valid":           True,
            "shape":           df.shape,
            "dtypes":          df.dtypes.astype(str).to_dict(),
            "numeric_cols":    numeric_cols,
            "categorical_cols":cat_cols,
            "datetime_cols":   datetime_cols,
            "missing_values":  missing[missing > 0].to_dict(),
            "missing_pct":     missing_pct[missing_pct > 0].to_dict(),
            "duplicates":      int(df.duplicated().sum()),
            "memory_mb":       round(df.memory_usage(deep=True).sum() / 1_048_576, 3),
            "constant_cols":   [c for c in df.columns if df[c].nunique() <= 1],
            "high_cardinality":[c for c in cat_cols if df[c].nunique() > 50],
        }

        # Numeric stats
        if numeric_cols:
            desc = df[numeric_cols].describe()
            report["numeric_stats"] = desc.to_dict()

        return report

    @staticmethod
    def check_schema(df: pd.DataFrame, schema: Dict[str, str]) -> List[str]:
        """Verify column names and expected dtypes match a given schema."""
        issues = []
        for col, expected_dtype in schema.items():
            if col not in df.columns:
                issues.append(f"Missing column: '{col}'")
            elif not df[col].dtype == np.dtype(expected_dtype):
                issues.append(
                    f"Column '{col}' — expected {expected_dtype}, got {df[col].dtype}"
                )
        return issues


# ─────────────────────────────────────────────
# INDIVIDUAL CLEANERS
# ─────────────────────────────────────────────

class MissingValueHandler:
    """Detects and imputes missing values."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def drop_high_missing_cols(
        self, df: pd.DataFrame, report: CleaningReport
    ) -> pd.DataFrame:
        threshold = self.config.drop_threshold
        missing_ratio = df.isnull().mean()
        cols_to_drop  = missing_ratio[missing_ratio > threshold].index.tolist()
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            report.columns_dropped.extend(cols_to_drop)
            logger.info(f"Dropped {len(cols_to_drop)} high-missing columns: {cols_to_drop}")
        return df

    def impute(self, df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
        numeric_cols  = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols      = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # Numeric imputation
        num_missing = {c: int(df[c].isnull().sum()) for c in numeric_cols if df[c].isnull().any()}
        if num_missing:
            strategy = self.config.num_imputation
            if strategy == ImputationStrategy.DROP:
                df = df.dropna(subset=list(num_missing.keys()))
            elif strategy == ImputationStrategy.KNN and SKLEARN_AVAILABLE:
                imputer = KNNImputer(n_neighbors=self.config.knn_neighbors)
                df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            else:
                strat = strategy.value if strategy != ImputationStrategy.KNN else "median"
                fv    = self.config.fill_value if strategy == ImputationStrategy.CONSTANT else None
                if SKLEARN_AVAILABLE:
                    imp_kwargs = {"strategy": strat}
                    if strat == "constant":
                        imp_kwargs["fill_value"] = fv
                    imputer = SimpleImputer(**imp_kwargs)
                    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
                else:
                    for col in numeric_cols:
                        if strat == "mean":
                            df[col] = df[col].fillna(df[col].mean())
                        elif strat == "median":
                            df[col] = df[col].fillna(df[col].median())
                        elif strat == "most_frequent":
                            df[col] = df[col].fillna(df[col].mode()[0])
                        else:
                            df[col] = df[col].fillna(fv)
            report.missing_handled.update(num_missing)

        # Categorical imputation
        cat_missing = {c: int(df[c].isnull().sum()) for c in cat_cols if df[c].isnull().any()}
        if cat_missing:
            strategy = self.config.cat_imputation
            if strategy == ImputationStrategy.DROP:
                df = df.dropna(subset=list(cat_missing.keys()))
            else:
                strat = strategy.value
                fv    = self.config.fill_value if strategy == ImputationStrategy.CONSTANT else None
                if SKLEARN_AVAILABLE:
                    imp_kwargs = {"strategy": strat}
                    if strat == "constant":
                        imp_kwargs["fill_value"] = str(fv)
                    imputer = SimpleImputer(**imp_kwargs)
                    df[cat_cols] = imputer.fit_transform(df[cat_cols])
                else:
                    for col in cat_cols:
                        if strat == "most_frequent":
                            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
                        else:
                            df[col] = df[col].fillna(str(fv) if fv is not None else "Unknown")
            report.missing_handled.update(cat_missing)

        report.steps_executed.append("Missing value imputation")
        return df


class OutlierHandler:
    """Detects and handles outliers in numeric columns."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _cap(self, series: pd.Series, lower: float, upper: float) -> pd.Series:
        return series.clip(lower=lower, upper=upper)

    def handle(self, df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
        method = self.config.outlier_method
        if method == OutlierMethod.NONE:
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        rows_to_remove = pd.Series([False] * len(df), index=df.index)

        if method == OutlierMethod.IQR:
            for col in numeric_cols:
                Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                IQR    = Q3 - Q1
                lower  = Q1 - self.config.iqr_factor * IQR
                upper  = Q3 + self.config.iqr_factor * IQR
                mask   = (df[col] < lower) | (df[col] > upper)
                n      = int(mask.sum())
                if n:
                    report.outliers_detected[col] = n
                    if self.config.outlier_action == "cap":
                        df[col] = self._cap(df[col], lower, upper)
                    elif self.config.outlier_action == "remove":
                        rows_to_remove |= mask
                    elif self.config.outlier_action == "flag":
                        df[f"{col}_outlier"] = mask.astype(int)

        elif method == OutlierMethod.ZSCORE:
            for col in numeric_cols:
                z     = np.abs((df[col] - df[col].mean()) / (df[col].std() + 1e-9))
                mask  = z > self.config.zscore_threshold
                n     = int(mask.sum())
                if n:
                    report.outliers_detected[col] = n
                    mean, std = df[col].mean(), df[col].std()
                    lower = mean - self.config.zscore_threshold * std
                    upper = mean + self.config.zscore_threshold * std
                    if self.config.outlier_action == "cap":
                        df[col] = self._cap(df[col], lower, upper)
                    elif self.config.outlier_action == "remove":
                        rows_to_remove |= mask
                    elif self.config.outlier_action == "flag":
                        df[f"{col}_outlier"] = mask.astype(int)

        elif method == OutlierMethod.ISOLATION_FOREST and SKLEARN_AVAILABLE:
            clf  = IsolationForest(
                contamination=self.config.contamination, random_state=42
            )
            preds = clf.fit_predict(df[numeric_cols].fillna(df[numeric_cols].median()))
            mask  = pd.Series(preds == -1, index=df.index)
            n     = int(mask.sum())
            report.outliers_detected["isolation_forest"] = n
            if self.config.outlier_action == "remove":
                rows_to_remove |= mask
            elif self.config.outlier_action == "flag":
                df["is_outlier"] = mask.astype(int)

        if self.config.outlier_action == "remove" and rows_to_remove.any():
            df = df[~rows_to_remove]

        report.steps_executed.append(f"Outlier handling ({method.value}, action={self.config.outlier_action})")
        return df


class FeatureEncoder:
    """Encodes categorical features for ML."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._label_encoders: Dict[str, Any] = {}

    def encode(self, df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        for col in cat_cols:
            n_unique = df[col].nunique()
            if n_unique <= 2:
                if SKLEARN_AVAILABLE:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    self._label_encoders[col] = le
                else:
                    unique_vals = df[col].unique()
                    mapping = {v: i for i, v in enumerate(unique_vals)}
                    df[col] = df[col].map(mapping)
                report.encodings_applied[col] = "label"

            elif n_unique <= self.config.max_cardinality:
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                report.encodings_applied[col] = f"one-hot ({n_unique} cats)"

            else:
                # High cardinality — frequency encoding
                freq = df[col].value_counts(normalize=True)
                df[col] = df[col].map(freq)
                report.encodings_applied[col] = f"frequency ({n_unique} cats)"

        report.steps_executed.append("Categorical encoding")
        return df


class FeatureScaler:
    """Scales numeric features."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._scaler = None

    def scale(self, df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
        method = self.config.scaling_method
        if method == ScalingMethod.NONE:
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return df

        if SKLEARN_AVAILABLE:
            scalers = {
                ScalingMethod.STANDARD: StandardScaler,
                ScalingMethod.MINMAX:   MinMaxScaler,
                ScalingMethod.ROBUST:   RobustScaler,
            }
            ScalerClass = scalers.get(method, StandardScaler)
            self._scaler = ScalerClass()
            df[numeric_cols] = self._scaler.fit_transform(df[numeric_cols])
        else:
            for col in numeric_cols:
                if method == ScalingMethod.MINMAX:
                    col_min, col_max = df[col].min(), df[col].max()
                    df[col] = (df[col] - col_min) / (col_max - col_min + 1e-9)
                else:  # STANDARD or ROBUST → z-score
                    df[col] = (df[col] - df[col].mean()) / (df[col].std() + 1e-9)

        report.scaling_applied = numeric_cols
        report.steps_executed.append(f"Feature scaling ({method.value})")
        return df


class FeatureEngineer:
    """Creates new features from existing ones."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def engineer(self, df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
        added = []

        if self.config.create_datetime_features:
            dt_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
            # Also try to parse object columns that look like dates
            for col in df.select_dtypes(include=['object']).columns:
                try:
                    parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors='coerce')
                    if parsed.notna().mean() > 0.8:
                        df[col] = parsed
                        dt_cols.append(col)
                except Exception:
                    pass

            for col in dt_cols:
                df[f"{col}_year"]    = df[col].dt.year
                df[f"{col}_month"]   = df[col].dt.month
                df[f"{col}_day"]     = df[col].dt.day
                df[f"{col}_weekday"] = df[col].dt.weekday
                df[f"{col}_quarter"] = df[col].dt.quarter
                df = df.drop(columns=[col])
                added.append(col)

        if self.config.create_interaction_features:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:5]
            for i, c1 in enumerate(numeric_cols):
                for c2 in numeric_cols[i + 1:]:
                    df[f"{c1}_x_{c2}"] = df[c1] * df[c2]
                    added.append(f"{c1}_x_{c2}")

        if added:
            report.steps_executed.append(f"Feature engineering ({len(added)} features)")
        return df


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

class DataCleaningPipeline:
    """
    End-to-end ML data cleaning pipeline.

    Usage
    -----
    >>> pipeline = DataCleaningPipeline(config=PipelineConfig())
    >>> cleaned_df, report = pipeline.run(raw_df)
    >>> print(report.summary())
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config   = config or PipelineConfig()
        self.report   = CleaningReport()
        self.validator = DataValidator()
        self._missing  = MissingValueHandler(self.config)
        self._outlier  = OutlierHandler(self.config)
        self._encoder  = FeatureEncoder(self.config)
        self._scaler   = FeatureScaler(self.config)
        self._engineer = FeatureEngineer(self.config)

    # ── public API ──────────────────────────

    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
        """Execute the full cleaning pipeline and return (cleaned_df, report)."""
        self.report = CleaningReport()
        self.report.original_shape = df.shape
        df = df.copy()

        logger.info(f"Pipeline started — shape: {df.shape}")

        df = self._step_remove_duplicates(df)
        df = self._step_drop_constants(df)
        df = self._missing.drop_high_missing_cols(df, self.report)
        df = self._engineer.engineer(df, self.report)
        df = self._missing.impute(df, self.report)
        df = self._outlier.handle(df, self.report)
        df = self._encoder.encode(df, self.report)
        df = self._scaler.scale(df, self.report)

        self.report.final_shape = df.shape
        logger.info(f"Pipeline finished — shape: {df.shape}")
        return df, self.report

    def validate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run data quality audit without any cleaning."""
        return self.validator.validate_dataframe(df)

    def partial_run(
        self,
        df: pd.DataFrame,
        steps: List[str]
    ) -> Tuple[pd.DataFrame, CleaningReport]:
        """
        Run only the specified steps.

        Valid steps: 'duplicates', 'constants', 'high_missing',
                     'engineer', 'impute', 'outliers', 'encode', 'scale'
        """
        self.report = CleaningReport()
        self.report.original_shape = df.shape
        df = df.copy()

        step_map = {
            "duplicates":   self._step_remove_duplicates,
            "constants":    self._step_drop_constants,
            "high_missing": lambda d: self._missing.drop_high_missing_cols(d, self.report),
            "engineer":     lambda d: self._engineer.engineer(d, self.report),
            "impute":       lambda d: self._missing.impute(d, self.report),
            "outliers":     lambda d: self._outlier.handle(d, self.report),
            "encode":       lambda d: self._encoder.encode(d, self.report),
            "scale":        lambda d: self._scaler.scale(d, self.report),
        }

        for step in steps:
            if step in step_map:
                df = step_map[step](df)
            else:
                self.report.warnings.append(f"Unknown step '{step}' skipped.")

        self.report.final_shape = df.shape
        return df, self.report

    # ── private steps ──────────────────────

    def _step_remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.config.remove_duplicates:
            return df
        n_before = len(df)
        df = df.drop_duplicates()
        n_removed = n_before - len(df)
        self.report.duplicates_removed = n_removed
        if n_removed:
            logger.info(f"Removed {n_removed} duplicate rows.")
        self.report.steps_executed.append("Duplicate removal")
        return df

    def _step_drop_constants(self, df: pd.DataFrame) -> pd.DataFrame:
        constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
        if constant_cols:
            df = df.drop(columns=constant_cols)
            self.report.columns_dropped.extend(constant_cols)
            self.report.warnings.append(
                f"Dropped constant columns: {constant_cols}"
            )
        self.report.steps_executed.append("Constant column removal")
        return df


# ─────────────────────────────────────────────
# CONVENIENCE FUNCTIONS
# ─────────────────────────────────────────────

def quick_clean(
    df: pd.DataFrame,
    scaling: str = "standard",
    outlier_method: str = "iqr",
) -> Tuple[pd.DataFrame, CleaningReport]:
    """One-liner wrapper for common defaults."""
    cfg = PipelineConfig(
        scaling_method=ScalingMethod(scaling),
        outlier_method=OutlierMethod(outlier_method),
    )
    return DataCleaningPipeline(cfg).run(df)


def generate_synthetic_dataset(
    n_rows: int = 500,
    seed: int = 42
) -> pd.DataFrame:
    """Generate a realistic messy dataset for testing."""
    rng = np.random.default_rng(seed)
    n   = n_rows

    df = pd.DataFrame({
        "age":         rng.integers(18, 80, n).astype(float),
        "income":      rng.normal(55_000, 20_000, n),
        "score":       rng.uniform(0, 100, n),
        "purchases":   rng.poisson(5, n).astype(float),
        "category":    rng.choice(["A", "B", "C", "D"], n),
        "region":      rng.choice(["North", "South", "East", "West"], n),
        "signup_date": pd.date_range("2020-01-01", periods=n, freq="12h"),
        "is_active":   rng.choice([True, False], n),
    })

    # Inject messiness
    for col in ["age", "income", "score"]:
        mask = rng.random(n) < 0.12
        df.loc[mask, col] = np.nan

    df.loc[rng.choice(n, 5, replace=False), "category"] = np.nan

    # Outliers
    df.loc[rng.choice(n, 8, replace=False), "income"] *= 10

    # Duplicates
    dup_idx = rng.choice(n, 15, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # Constant column
    df["always_one"] = 1

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating synthetic dataset …")
    raw = generate_synthetic_dataset(n_rows=600)

    print(f"\nRaw dataset — shape: {raw.shape}")
    print(raw.head(3).to_string())

    # Validate before cleaning
    pipeline = DataCleaningPipeline(
        PipelineConfig(
            num_imputation=ImputationStrategy.MEDIAN,
            outlier_method=OutlierMethod.IQR,
            outlier_action="cap",
            scaling_method=ScalingMethod.STANDARD,
            create_datetime_features=True,
        )
    )

    audit = pipeline.validate(raw)
    print(f"\nAudit — missing cols: {list(audit['missing_values'].keys())}")
    print(f"Audit — duplicates  : {audit['duplicates']}")

    # Run full pipeline
    cleaned, report = pipeline.run(raw)

    print("\n" + report.summary())
    print(f"\nCleaned sample:\n{cleaned.head(3).to_string()}")
