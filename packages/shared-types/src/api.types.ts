export interface UserDTO {
  id: string;
  email: string;
  name: string;
  createdAt: string;
}

export interface AuthResponse {
  accessToken: string;
  user: UserDTO;
}

export interface ColumnMeta {
  name: string;
  dtype: 'numeric' | 'categorical';
  unique_count: number;
  nullable: boolean;
  unique_values?: string[];
}

export interface DatasetDTO {
  id: string;
  name: string;
  fileName: string;
  rowCount: number;
  columnCount: number;
  targetColumn: string | null;
  schema: ColumnMeta[];
  createdAt: string;
}

export type JobStatus = 'PENDING' | 'RUNNING' | 'COMPLETE' | 'FAILED';

export interface ModelMetricsDTO {
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  trainingTime: number;
  modelSize: number;
}

export interface TFLiteMetricsDTO {
  tfSize: number;
  tfliteDynSize: number;
  tfliteDynAcc: number;
  tfliteF16Size: number;
  tfliteF16Acc: number;
}

export interface CVResultDTO {
  model: string;
  folds: (number | null)[];
  average: number;
}

export interface TrainingJobDTO {
  id: string;
  datasetId: string;
  status: JobStatus;
  metrics: ModelMetricsDTO[] | null;
  tinyml: TFLiteMetricsDTO | null;
  cvResults: CVResultDTO[] | null;
  errorMsg: string | null;
  startedAt: string | null;
  completedAt: string | null;
  createdAt: string;
}

export interface PredictionDTO {
  id: string;
  jobId: string;
  modelName: string;
  inputData: Record<string, any>;
  outputClass: string;
  confidence: number;
  probabilities: Record<string, number>;
  attributions?: { feature: string; contribution: number }[];
  createdAt: string;
}

// Websocket packets
export interface WSProgressPayload {
  jobId: string;
  percent: number;
  message: string;
  step?: string;
}

export interface WSEpochPayload {
  jobId: string;
  epoch: number;
  loss: number;
  accuracy: number;
  valLoss: number;
  valAccuracy: number;
}
