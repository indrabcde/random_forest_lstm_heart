export interface RocPoint {
  fpr: number;
  tpr: number;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  confusion_matrix: [[number, number], [number, number]];
  roc_curve: RocPoint[];
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
}

export interface EpochHistoryItem {
  epoch: number;
  train_loss: number;
  val_loss: number;
  train_acc: number;
  val_acc: number;
}

export interface NumericStat {
  min: number;
  max: number;
  mean_all: number;
  mean_pos: number;
  mean_neg: number;
}

export interface PatientRecord {
  id?: number;
  Age: number;
  Sex: "M" | "F";
  ChestPainType: "ASY" | "ATA" | "NAP" | "TA";
  RestingBP: number;
  Cholesterol: number;
  FastingBS: number;
  RestingECG: "Normal" | "ST" | "LVH";
  MaxHR: number;
  ExerciseAngina: "Y" | "N";
  Oldpeak: number;
  ST_Slope: "Up" | "Flat" | "Down";
  HeartDisease?: number;
}

export interface OverviewData {
  metadata: {
    dataset: string;
    n_estimators: number;
    max_depth: number;
    lstm_epochs: number;
    lstm_lr: number;
    test_size: number;
    rf_train_seconds: number;
    lstm_train_seconds: number;
    total_seconds: number;
  };
  dataset_summary: {
    total_rows: number;
    train_rows: number;
    test_rows: number;
    positive_count: number;
    negative_count: number;
    features_raw: number;
    features_encoded: number;
    numeric_stats: Record<string, NumericStat>;
    sample_rows: PatientRecord[];
  };
  feature_names: string[];
  metrics: {
    random_forest: ModelMetrics;
    lstm: ModelMetrics;
    ensemble: ModelMetrics;
  };
  feature_importance: FeatureImportanceItem[];
  lstm_history: EpochHistoryItem[];
  scripts: {
    sklearn_keras: string;
    pure_python: string;
    requirements: string;
  };
}

export interface LstmStepGate {
  step: string;
  forget_gate: number;
  input_gate: number;
  output_gate: number;
  hidden_norm: number;
}

export interface PredictionResult {
  random_forest: {
    probability: number;
    prediction: number;
    positive_trees: number;
    total_trees: number;
  };
  lstm: {
    probability: number;
    prediction: number;
    sequence_gates: LstmStepGate[];
  };
  ensemble: {
    probability: number;
    prediction: number;
    risk_category: string;
  };
}
