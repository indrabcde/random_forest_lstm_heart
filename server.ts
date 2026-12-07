import express, { Request, Response } from "express";
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import { createServer as createViteServer } from "vite";

const execFileAsync = promisify(execFile);

const ROOT_DIR = process.cwd();
const PYTHON_DIR = path.join(ROOT_DIR, "python");
const PURE_SCRIPT = path.join(PYTHON_DIR, "heart_disease_pure_python.py");
const SKLEARN_SCRIPT = path.join(PYTHON_DIR, "heart_disease_rf_lstm.py");
const REQ_FILE = path.join(PYTHON_DIR, "requirements.txt");
const ARTIFACTS_FILE = path.join(PYTHON_DIR, "model_artifacts.json");
const DATASET_FILE = path.join(
  ROOT_DIR,
  "public",
  "assets",
  "aistudio",
  "heart_dataset_bersih_16ade2e4.csv"
);

const VALID_SEX = new Set(["M", "F"]);
const VALID_CP = new Set(["ASY", "ATA", "NAP", "TA"]);
const VALID_ECG = new Set(["Normal", "ST", "LVH"]);
const VALID_ANGINA = new Set(["Y", "N"]);
const VALID_SLOPE = new Set(["Up", "Flat", "Down"]);

interface PatientInput {
  Age: number;
  Sex: string;
  ChestPainType: string;
  RestingBP: number;
  Cholesterol: number;
  FastingBS: number;
  RestingECG: string;
  MaxHR: number;
  ExerciseAngina: string;
  Oldpeak: number;
  ST_Slope: string;
}

function validatePatient(body: unknown): PatientInput {
  if (!body || typeof body !== "object") {
    throw new Error("Data pasien tidak valid.");
  }
  const b = body as Record<string, unknown>;
  const num = (k: string, min: number, max: number): number => {
    const v = Number(b[k]);
    if (!Number.isFinite(v) || v < min || v > max) {
      throw new Error(`Nilai ${k} harus berada antara ${min} dan ${max}.`);
    }
    return v;
  };
  const cat = (k: string, allowed: Set<string>): string => {
    const v = String(b[k] ?? "").trim();
    if (!allowed.has(v)) {
      throw new Error(`Nilai ${k} tidak dikenali.`);
    }
    return v;
  };

  return {
    Age: num("Age", 18, 100),
    Sex: cat("Sex", VALID_SEX),
    ChestPainType: cat("ChestPainType", VALID_CP),
    RestingBP: num("RestingBP", 60, 240),
    Cholesterol: num("Cholesterol", 50, 700),
    FastingBS: num("FastingBS", 0, 1),
    RestingECG: cat("RestingECG", VALID_ECG),
    MaxHR: num("MaxHR", 50, 230),
    ExerciseAngina: cat("ExerciseAngina", VALID_ANGINA),
    Oldpeak: num("Oldpeak", -4, 10),
    ST_Slope: cat("ST_Slope", VALID_SLOPE),
  };
}

async function ensureArtifactsExist() {
  if (!fs.existsSync(ARTIFACTS_FILE)) {
    await execFileAsync("python3", [PURE_SCRIPT, "--train"], { cwd: ROOT_DIR });
  }
}

function readOverviewPayload() {
  const raw = JSON.parse(fs.readFileSync(ARTIFACTS_FILE, "utf-8"));
  return {
    metadata: raw.metadata,
    dataset_summary: raw.dataset_summary,
    feature_names: raw.feature_names,
    metrics: raw.metrics,
    feature_importance: raw.feature_importance,
    lstm_history: raw.lstm_history,
    scripts: {
      sklearn_keras: fs.readFileSync(SKLEARN_SCRIPT, "utf-8"),
      pure_python: fs.readFileSync(PURE_SCRIPT, "utf-8"),
      requirements: fs.readFileSync(REQ_FILE, "utf-8"),
    },
  };
}

function parseCsvRows() {
  const content = fs.readFileSync(DATASET_FILE, "utf-8").trim();
  const lines = content.split(/\r?\n/);
  const headers = lines[0].split(",");
  return lines.slice(1).map((line, index) => {
    const cols = line.split(",");
    const row: Record<string, string | number> = { id: index + 1 };
    headers.forEach((h, i) => {
      const val = cols[i] ?? "";
      row[h] =
        ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak", "HeartDisease"].includes(h)
          ? Number(val)
          : val;
    });
    return row;
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "1mb" }));

  app.get("/api/overview", async (_req: Request, res: Response) => {
    try {
      await ensureArtifactsExist();
      res.json(readOverviewPayload());
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Gagal memuat hasil model Python.",
      });
    }
  });

  app.get("/api/dataset", (req: Request, res: Response) => {
    try {
      const rows = parseCsvRows();
      const q = String(req.query.q ?? "").trim().toLowerCase();
      const targetFilter = String(req.query.target ?? "all");
      const page = Math.max(1, Number(req.query.page ?? 1));
      const limit = Math.min(50, Math.max(5, Number(req.query.limit ?? 15)));

      const filtered = rows.filter((r) => {
        if (targetFilter === "0" && r.HeartDisease !== 0) return false;
        if (targetFilter === "1" && r.HeartDisease !== 1) return false;
        if (!q) return true;
        return Object.values(r).some((v) => String(v).toLowerCase().includes(q));
      });

      const start = (page - 1) * limit;
      res.json({
        total: filtered.length,
        page,
        limit,
        rows: filtered.slice(start, start + limit),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Gagal membaca dataset CSV.",
      });
    }
  });

  app.post("/api/predict", async (req: Request, res: Response) => {
    try {
      await ensureArtifactsExist();
      const patient = validatePatient(req.body);
      const { stdout } = await execFileAsync(
        "python3",
        [PURE_SCRIPT, "--predict", JSON.stringify(patient)],
        { cwd: ROOT_DIR, timeout: 15000 }
      );
      const prediction = JSON.parse(stdout);
      res.json({ patient, prediction });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : "Gagal menjalankan inferensi Python.",
      });
    }
  });

  app.post("/api/train", async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const clamp = (val: unknown, def: number, min: number, max: number) => {
        const n = Number(val);
        return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : def;
      };
      const nEstimators = Math.round(clamp(body.n_estimators, 60, 10, 120));
      const maxDepth = Math.round(clamp(body.max_depth, 8, 3, 12));
      const epochs = Math.round(clamp(body.epochs, 25, 10, 50));
      const lr = clamp(body.lr, 0.015, 0.002, 0.05);
      const testSize = clamp(body.test_size, 0.2, 0.1, 0.35);

      await execFileAsync(
        "python3",
        [
          PURE_SCRIPT,
          "--train",
          "--n-estimators",
          String(nEstimators),
          "--max-depth",
          String(maxDepth),
          "--epochs",
          String(epochs),
          "--lr",
          String(lr),
          "--test-size",
          String(testSize),
        ],
        { cwd: ROOT_DIR, timeout: 120000 }
      );

      res.json(readOverviewPayload());
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Gagal melatih ulang model Python.",
      });
    }
  });

  app.get("/api/download/:file", (req: Request, res: Response) => {
    const map: Record<string, { path: string; name: string }> = {
      "heart_disease_rf_lstm.py": { path: SKLEARN_SCRIPT, name: "heart_disease_rf_lstm.py" },
      "heart_disease_pure_python.py": { path: PURE_SCRIPT, name: "heart_disease_pure_python.py" },
      "requirements.txt": { path: REQ_FILE, name: "requirements.txt" },
      "heart_dataset_bersih_16ade2e4.csv": {
        path: DATASET_FILE,
        name: "heart_dataset_bersih_16ade2e4.csv",
      },
    };
    const item = map[req.params.file];
    if (!item || !fs.existsSync(item.path)) {
      res.status(404).json({ error: "Berkas tidak ditemukan." });
      return;
    }
    res.download(item.path, item.name);
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  const port = 3000;
  app.listen(port, "0.0.0.0", () => {
    console.log(`Server berjalan pada http://localhost:${port}`);
  });
}

startServer();
