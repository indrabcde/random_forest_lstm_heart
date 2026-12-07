import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Download,
  RefreshCw,
  Search,
} from "lucide-react";
import {
  ConfusionMatrixCard,
  FeatureImportanceChart,
  LstmEpochChart,
  RocCurveChart,
} from "./components/Charts";
import { OverviewData, PatientRecord } from "./types";

type ActiveTab = "perbandingan" | "dataset" | "kode";
type ScriptTab = "sklearn_keras" | "pure_python" | "requirements";

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("perbandingan");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Hyperparameters for retraining Python comparison
  const [nEstimators, setNEstimators] = useState(60);
  const [maxDepth, setMaxDepth] = useState(8);
  const [epochs, setEpochs] = useState(25);
  const [lr, setLr] = useState(0.015);
  const [testSize, setTestSize] = useState(0.2);
  const [training, setTraining] = useState(false);

  // Dataset table state
  const [datasetRows, setDatasetRows] = useState<PatientRecord[]>([]);
  const [datasetTotal, setDatasetTotal] = useState(0);
  const [datasetPage, setDatasetPage] = useState(1);
  const [datasetQuery, setDatasetQuery] = useState("");
  const [datasetTarget, setDatasetTarget] = useState<"all" | "1" | "0">("all");
  const [loadingDataset, setLoadingDataset] = useState(false);

  // Code viewer state
  const [scriptTab, setScriptTab] = useState<ScriptTab>("sklearn_keras");
  const [copied, setCopied] = useState(false);

  const loadOverview = useCallback(async () => {
    setLoadingOverview(true);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/overview");
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || "Gagal memuat hasil model.");
      setOverview(json);
      setNEstimators(json.metadata.n_estimators);
      setMaxDepth(json.metadata.max_depth);
      setTestSize(json.metadata.test_size);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Gagal memuat data.");
    } finally {
      setLoadingOverview(false);
    }
  }, []);

  const loadDatasetPage = useCallback(
    async (page: number, q: string, target: string) => {
      setLoadingDataset(true);
      try {
        const params = new URLSearchParams({
          page: String(page),
          limit: "15",
          q,
          target,
        });
        const res = await fetch(`/api/dataset?${params.toString()}`);
        const json = await res.json();
        if (res.ok) {
          setDatasetRows(json.rows);
          setDatasetTotal(json.total);
        }
      } finally {
        setLoadingDataset(false);
      }
    },
    []
  );

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (activeTab === "dataset") {
      loadDatasetPage(datasetPage, datasetQuery, datasetTarget);
    }
  }, [activeTab, datasetPage, datasetQuery, datasetTarget, loadDatasetPage]);

  const handleRetrain = async (e: React.FormEvent) => {
    e.preventDefault();
    setTraining(true);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n_estimators: nEstimators,
          max_depth: maxDepth,
          epochs,
          lr,
          test_size: testSize,
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || "Gagal melatih ulang model.");
      setOverview(json);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Gagal melatih ulang model.");
    } finally {
      setTraining(false);
    }
  };

  const handleCopyCode = async () => {
    if (!overview) return;
    await navigator.clipboard.writeText(overview.scripts[scriptTab]);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const rfAcc = overview ? overview.metrics.random_forest.accuracy * 100 : 0;
  const lstmAcc = overview ? overview.metrics.lstm.accuracy * 100 : 0;
  const accDelta = rfAcc - lstmAcc;
  const winnerLabel =
    Math.abs(accDelta) < 0.01
      ? "Seimbang"
      : accDelta > 0
      ? "Random Forest lebih akurat"
      : "LSTM lebih akurat";

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200">
        <div className="max-w-[1360px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          <a
            href="#perbandingan"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab("perbandingan");
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            KardioBench
          </a>

          <nav className="flex items-center gap-6 overflow-x-auto">
            {(
              [
                { id: "perbandingan", label: "Perbandingan Akurasi" },
                { id: "dataset", label: "Dataset (918 Baris)" },
                { id: "kode", label: "Kode Python" },
              ] as { id: ActiveTab; label: string }[]
            ).map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-4 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                    active
                      ? "border-blue-600 text-slate-900"
                      : "border-transparent text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0 hidden sm:block">
            <a
              href="/api/download/heart_disease_rf_lstm.py"
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Unduh Script .py
            </a>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4 pb-5 mb-6 border-b border-slate-200">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900 [text-wrap:balance]">
              Komparasi Akurasi Random Forest &amp; LSTM — Prediksi Penyakit Jantung
            </h1>
            {overview && (
              <p className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                Dataset: {overview.metadata.dataset} · {overview.dataset_summary.total_rows} rekaman · Train{" "}
                {overview.dataset_summary.train_rows} / Test {overview.dataset_summary.test_rows} · Tanpa LLM (100% ML Python)
              </p>
            )}
          </div>
          {overview && (
            <div className="flex items-center gap-3 text-xs text-slate-600 font-mono tabular-nums">
              <span>Python 3.11</span>
              <span aria-hidden="true">·</span>
              <span>{overview.metadata.n_estimators} Pohon RF</span>
              <span aria-hidden="true">·</span>
              <span>{overview.metadata.lstm_epochs} Epoch LSTM</span>
            </div>
          )}
        </div>

        {errorMsg && (
          <div className="mb-6 bg-rose-50 border border-rose-200 text-rose-800 rounded-lg px-4 py-3 text-sm flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        {loadingOverview && !overview ? (
          <div className="bg-white border border-slate-200 rounded-lg p-12 text-center text-sm text-slate-500">
            Menjalankan skrip Python untuk melatih dan membandingkan Random Forest &amp; LSTM...
          </div>
        ) : (
          <>
            {/* TAB 1: PERBANDINGAN AKURASI */}
            {activeTab === "perbandingan" && overview && (
              <div className="space-y-6">
                {/* Head-to-Head Accuracy Strip */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="bg-white border border-slate-200 rounded-lg p-5">
                    <div className="text-xs font-medium text-slate-500">
                      Akurasi Random Forest
                    </div>
                    <div className="mt-2 flex items-baseline gap-2">
                      <span className="text-3xl font-mono font-bold tabular-nums text-blue-700">
                        {rfAcc.toFixed(2)}
                      </span>
                      <span className="text-xs font-mono text-slate-400">%</span>
                    </div>
                    <div className="mt-2 text-xs font-mono tabular-nums text-slate-600">
                      ROC-AUC {overview.metrics.random_forest.roc_auc.toFixed(4)} · Waktu{" "}
                      {overview.metadata.rf_train_seconds}s
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-5">
                    <div className="text-xs font-medium text-slate-500">
                      Akurasi LSTM Neural Network
                    </div>
                    <div className="mt-2 flex items-baseline gap-2">
                      <span className="text-3xl font-mono font-bold tabular-nums text-cyan-700">
                        {lstmAcc.toFixed(2)}
                      </span>
                      <span className="text-xs font-mono text-slate-400">%</span>
                    </div>
                    <div className="mt-2 text-xs font-mono tabular-nums text-slate-600">
                      ROC-AUC {overview.metrics.lstm.roc_auc.toFixed(4)} · Waktu{" "}
                      {overview.metadata.lstm_train_seconds}s
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-5">
                    <div className="text-xs font-medium text-slate-500">
                      Selisih Akurasi (RF − LSTM)
                    </div>
                    <div className="mt-2 flex items-baseline gap-2">
                      <span className="text-3xl font-mono font-bold tabular-nums text-slate-900">
                        {accDelta >= 0 ? "+" : ""}
                        {accDelta.toFixed(2)}
                      </span>
                      <span className="text-xs font-mono text-slate-400">%</span>
                    </div>
                    <div className="mt-2 inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700">
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      <span>{winnerLabel}</span>
                    </div>
                  </div>
                </div>

                {/* Detailed Metrics Table */}
                <div className="bg-white border border-slate-200 rounded-lg p-5">
                  <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">
                        Tabel Metrik Evaluasi pada Data Uji ({overview.dataset_summary.test_rows} Pasien)
                      </h2>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Pembagian data terstratifikasi (Train {overview.dataset_summary.train_rows} · Test{" "}
                        {overview.dataset_summary.test_rows}) dari heart_dataset_bersih_16ade2e4.csv
                      </p>
                    </div>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead>
                        <tr className="border-b border-slate-200 text-xs text-slate-500 text-left">
                          <th className="py-2.5 pr-4 font-medium">Metode</th>
                          <th className="py-2.5 px-4 font-medium text-right">Accuracy</th>
                          <th className="py-2.5 px-4 font-medium text-right">Precision</th>
                          <th className="py-2.5 px-4 font-medium text-right">Recall</th>
                          <th className="py-2.5 px-4 font-medium text-right">F1-Score</th>
                          <th className="py-2.5 pl-4 font-medium text-right">ROC-AUC</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums text-xs">
                        {[
                          {
                            name: "Random Forest Classifier",
                            m: overview.metrics.random_forest,
                            color: "text-blue-700 font-semibold",
                          },
                          {
                            name: "LSTM Neural Network",
                            m: overview.metrics.lstm,
                            color: "text-cyan-700 font-semibold",
                          },
                          {
                            name: "Rata-rata Gabungan (RF + LSTM)",
                            m: overview.metrics.ensemble,
                            color: "text-slate-700 font-medium",
                          },
                        ].map((row) => (
                          <tr key={row.name}>
                            <td className={`py-3 pr-4 font-sans text-sm ${row.color}`}>
                              {row.name}
                            </td>
                            <td className="py-3 px-4 text-right font-semibold">
                              {(row.m.accuracy * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 px-4 text-right">
                              {(row.m.precision * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 px-4 text-right">
                              {(row.m.recall * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 px-4 text-right">
                              {(row.m.f1_score * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 pl-4 text-right font-semibold">
                              {row.m.roc_auc.toFixed(4)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* ROC Curve & LSTM Epoch Curve */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <RocCurveChart
                    rfMetrics={overview.metrics.random_forest}
                    lstmMetrics={overview.metrics.lstm}
                  />
                  <LstmEpochChart history={overview.lstm_history} />
                </div>

                {/* Confusion Matrices */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <ConfusionMatrixCard
                    title="Confusion Matrix — Random Forest"
                    subtitle={`${overview.metadata.n_estimators} pohon keputusan, max_depth=${overview.metadata.max_depth}`}
                    matrix={overview.metrics.random_forest.confusion_matrix}
                    accent="blue"
                  />
                  <ConfusionMatrixCard
                    title="Confusion Matrix — LSTM"
                    subtitle={`4-step sequence, ${overview.metadata.lstm_epochs} epoch, lr=${overview.metadata.lstm_lr}`}
                    matrix={overview.metrics.lstm.confusion_matrix}
                    accent="cyan"
                  />
                </div>

                {/* Feature Importance & Hyperparameter Experimentation */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
                  <div className="lg:col-span-7">
                    <FeatureImportanceChart items={overview.feature_importance} />
                  </div>

                  <form
                    onSubmit={handleRetrain}
                    className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-4"
                  >
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">
                        Uji Ulang Parameter Training Python
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Ubah jumlah pohon RF, epoch LSTM, atau rasio split lalu jalankan ulang perbandingan
                      </p>
                    </div>

                    <div className="grid grid-cols-2 gap-3 text-xs">
                      <div>
                        <label className="block font-medium text-slate-700 mb-1">
                          Jumlah Pohon RF
                        </label>
                        <input
                          type="number"
                          min={10}
                          max={120}
                          value={nEstimators}
                          onChange={(e) => setNEstimators(Number(e.target.value))}
                          className="w-full px-3 py-2 font-mono tabular-nums border border-slate-200 rounded-md"
                        />
                      </div>
                      <div>
                        <label className="block font-medium text-slate-700 mb-1">
                          Kedalaman Maks RF
                        </label>
                        <input
                          type="number"
                          min={3}
                          max={12}
                          value={maxDepth}
                          onChange={(e) => setMaxDepth(Number(e.target.value))}
                          className="w-full px-3 py-2 font-mono tabular-nums border border-slate-200 rounded-md"
                        />
                      </div>
                      <div>
                        <label className="block font-medium text-slate-700 mb-1">
                          Epoch LSTM (10–50)
                        </label>
                        <input
                          type="number"
                          min={10}
                          max={50}
                          value={epochs}
                          onChange={(e) => setEpochs(Number(e.target.value))}
                          className="w-full px-3 py-2 font-mono tabular-nums border border-slate-200 rounded-md"
                        />
                      </div>
                      <div>
                        <label className="block font-medium text-slate-700 mb-1">
                          Learning Rate LSTM
                        </label>
                        <input
                          type="number"
                          min={0.002}
                          max={0.05}
                          step={0.001}
                          value={lr}
                          onChange={(e) => setLr(Number(e.target.value))}
                          className="w-full px-3 py-2 font-mono tabular-nums border border-slate-200 rounded-md"
                        />
                      </div>
                    </div>

                    <div className="text-xs">
                      <div className="flex justify-between mb-1">
                        <label className="font-medium text-slate-700">
                          Proporsi Data Uji (Test Split)
                        </label>
                        <span className="font-mono tabular-nums">
                          {Math.round(testSize * 100)}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={0.35}
                        step={0.05}
                        value={testSize}
                        onChange={(e) => setTestSize(Number(e.target.value))}
                        className="w-full accent-blue-600"
                      />
                    </div>

                    <button
                      type="submit"
                      disabled={training}
                      className="w-full py-2.5 px-4 text-sm font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors inline-flex items-center justify-center gap-2"
                    >
                      <RefreshCw
                        className={`w-4 h-4 ${training ? "animate-spin" : ""}`}
                      />
                      {training
                        ? "Melatih Ulang Model Python..."
                        : "Jalankan Perbandingan Ulang"}
                    </button>
                  </form>
                </div>
              </div>
            )}

            {/* TAB 2: DATASET KLINIS */}
            {activeTab === "dataset" && (
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">
                      Dataset yang Diolah: heart_dataset_bersih_16ade2e4.csv
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                      Menampilkan {datasetRows.length} dari {datasetTotal} baris data pasien
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <div className="relative">
                      <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        placeholder="Cari usia, tipe nyeri, ST..."
                        value={datasetQuery}
                        onChange={(e) => {
                          setDatasetQuery(e.target.value);
                          setDatasetPage(1);
                        }}
                        className="pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-md w-56 focus:outline-none focus:border-blue-600"
                      />
                    </div>

                    <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                      {(
                        [
                          { id: "all", label: "Semua" },
                          { id: "1", label: "Positif (1)" },
                          { id: "0", label: "Negatif (0)" },
                        ] as const
                      ).map((f) => (
                        <button
                          key={f.id}
                          type="button"
                          onClick={() => {
                            setDatasetTarget(f.id);
                            setDatasetPage(1);
                          }}
                          className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                            datasetTarget === f.id
                              ? "bg-white text-slate-900 shadow-xs"
                              : "text-slate-600 hover:text-slate-900"
                          }`}
                        >
                          {f.label}
                        </button>
                      ))}
                    </div>

                    <a
                      href="/api/download/heart_dataset_bersih_16ade2e4.csv"
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-slate-200 hover:bg-slate-50 rounded-md text-slate-700 whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Unduh CSV
                    </a>
                  </div>
                </div>

                <div className="overflow-x-auto border border-slate-200 rounded-md">
                  <table className="w-full text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                      <tr className="text-left">
                        <th className="py-2.5 px-3 font-medium">#</th>
                        <th className="py-2.5 px-3 font-medium">Age</th>
                        <th className="py-2.5 px-3 font-medium">Sex</th>
                        <th className="py-2.5 px-3 font-medium">ChestPain</th>
                        <th className="py-2.5 px-3 font-medium text-right">RestBP</th>
                        <th className="py-2.5 px-3 font-medium text-right">Chol</th>
                        <th className="py-2.5 px-3 font-medium text-right">FBS</th>
                        <th className="py-2.5 px-3 font-medium">RestECG</th>
                        <th className="py-2.5 px-3 font-medium text-right">MaxHR</th>
                        <th className="py-2.5 px-3 font-medium">ExAngina</th>
                        <th className="py-2.5 px-3 font-medium text-right">Oldpeak</th>
                        <th className="py-2.5 px-3 font-medium">ST_Slope</th>
                        <th className="py-2.5 px-3 font-medium">HeartDisease</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {loadingDataset ? (
                        <tr>
                          <td colSpan={13} className="py-8 text-center font-sans text-slate-500">
                            Memuat dataset...
                          </td>
                        </tr>
                      ) : datasetRows.length === 0 ? (
                        <tr>
                          <td colSpan={13} className="py-8 text-center font-sans text-slate-500">
                            Tidak ada data yang cocok dengan pencarian.
                          </td>
                        </tr>
                      ) : (
                        datasetRows.map((r) => (
                          <tr key={r.id} className="hover:bg-slate-50">
                            <td className="py-2 px-3 text-slate-400">{r.id}</td>
                            <td className="py-2 px-3">{r.Age}</td>
                            <td className="py-2 px-3">{r.Sex}</td>
                            <td className="py-2 px-3">{r.ChestPainType}</td>
                            <td className="py-2 px-3 text-right">{r.RestingBP}</td>
                            <td className="py-2 px-3 text-right">{r.Cholesterol}</td>
                            <td className="py-2 px-3 text-right">{r.FastingBS}</td>
                            <td className="py-2 px-3">{r.RestingECG}</td>
                            <td className="py-2 px-3 text-right">{r.MaxHR}</td>
                            <td className="py-2 px-3">{r.ExerciseAngina}</td>
                            <td className="py-2 px-3 text-right">{r.Oldpeak}</td>
                            <td className="py-2 px-3">{r.ST_Slope}</td>
                            <td
                              className={`py-2 px-3 font-sans font-medium ${
                                r.HeartDisease === 1
                                  ? "text-rose-700"
                                  : "text-emerald-700"
                              }`}
                            >
                              {r.HeartDisease === 1 ? "1 (Positif)" : "0 (Negatif)"}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>

                <div className="flex items-center justify-between text-xs text-slate-600">
                  <span className="font-mono tabular-nums">
                    Halaman {datasetPage} dari {Math.max(1, Math.ceil(datasetTotal / 15))}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={datasetPage <= 1}
                      onClick={() => setDatasetPage((p) => Math.max(1, p - 1))}
                      className="px-3 py-1.5 border border-slate-200 rounded hover:bg-slate-50 disabled:opacity-40"
                    >
                      Sebelumnya
                    </button>
                    <button
                      type="button"
                      disabled={datasetPage >= Math.ceil(datasetTotal / 15)}
                      onClick={() => setDatasetPage((p) => p + 1)}
                      className="px-3 py-1.5 border border-slate-200 rounded hover:bg-slate-50 disabled:opacity-40"
                    >
                      Berikutnya
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* TAB 3: KODE PYTHON */}
            {activeTab === "kode" && overview && (
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">
                      Kode Program Python: Perbandingan Akurasi Random Forest &amp; LSTM
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Tersedia skrip scikit-learn + TensorFlow/Keras serta skrip Python 3.11 murni tanpa library eksternal
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={handleCopyCode}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-slate-200 hover:bg-slate-50 rounded-md text-slate-700"
                    >
                      {copied ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-emerald-600" />
                          Tersalin
                        </>
                      ) : (
                        <>
                          <Copy className="w-3.5 h-3.5" />
                          Salin Kode
                        </>
                      )}
                    </button>
                    <a
                      href={`/api/download/${
                        scriptTab === "sklearn_keras"
                          ? "heart_disease_rf_lstm.py"
                          : scriptTab === "pure_python"
                          ? "heart_disease_pure_python.py"
                          : "requirements.txt"
                      }`}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-md"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Unduh Berkas
                    </a>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                    {(
                      [
                        {
                          id: "sklearn_keras",
                          label: "heart_disease_rf_lstm.py (scikit-learn + Keras)",
                        },
                        {
                          id: "pure_python",
                          label: "heart_disease_pure_python.py (Pure Python 3.11)",
                        },
                        { id: "requirements", label: "requirements.txt" },
                      ] as { id: ScriptTab; label: string }[]
                    ).map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => setScriptTab(t.id)}
                        className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                          scriptTab === t.id
                            ? "bg-white text-slate-900 shadow-xs"
                            : "text-slate-600 hover:text-slate-900"
                        }`}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>

                  <div className="text-xs font-mono text-slate-600 bg-slate-100 px-3 py-1.5 rounded">
                    {scriptTab === "sklearn_keras"
                      ? "python python/heart_disease_rf_lstm.py"
                      : scriptTab === "pure_python"
                      ? "python3 python/heart_disease_pure_python.py --train"
                      : "pip install -r python/requirements.txt"}
                  </div>
                </div>

                <pre className="bg-slate-950 text-slate-100 p-4 rounded-md overflow-x-auto text-xs font-mono leading-relaxed max-h-[620px]">
                  <code>{overview.scripts[scriptTab]}</code>
                </pre>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
